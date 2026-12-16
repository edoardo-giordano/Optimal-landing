#### ------------------------------------
# Test for PINN
#### ------------------------------------

import pytest
import torch 
import torch.nn as nn
from pinn_landing.pinn import PINN, compute_outputs_and_derivatives
from pinn_landing.train import loss_function
from pinn_landing.problems.vertical_landing_1D import Vertical1DEnergy
from tests.cases import params, combinations, cases

# Test for output shape

@pytest.mark.parametrize("hidden_layers, width", combinations)
def test_output_PINN(hidden_layers, width):

    torch.manual_seed(0)                                                # set to repeat the test with same output

    tau = torch.linspace(0,1,50).reshape(-1,1)                          # input shape (N,1)
    pinn_model = PINN(hidden_layers, width)
    output_expected = (50,4)
    output_test = pinn_model(tau).shape

    assert output_test == output_expected

# Test for number of layers 

@pytest.mark.parametrize("hidden_layers, width", combinations)
def test_number_layers(hidden_layers, width):

    torch.manual_seed(0)

    pinn_model = PINN(hidden_layers, width)

    n_layers_expected = hidden_layers + 1
    n_layers_test = 0
    
    for l in pinn_model.layers:
        if isinstance(l, nn.Linear):
            n_layers_test += 1
            
    assert n_layers_test == n_layers_expected


# Test for derivability 

def test_derivability():

    torch.manual_seed(0)

    tau = torch.linspace(0,1,50).reshape(-1,1)
    pinn_model = PINN(3, 64)

    tau.requires_grad_(True)

    out = pinn_model(tau)

    grad = torch.autograd.grad(out[:, 0], tau, grad_outputs=torch.ones_like(out[:, 0]), create_graph=True)[0]

    assert out.shape == (50,4)                          # correct shape
    assert grad.abs().max() > 0

    # the graph of the derivative must reach the weights
    grad.sum().backward()
    assert any(p.grad is not None and p.grad.abs().max() > 0
            for p in pinn_model.parameters())


def test_compute_out_der_shape():

    torch.manual_seed(0)
    N = 50
    
    tau = torch.linspace(0,1,N).reshape(-1,1)      # (N,1) N = 50
    pinn_model = PINN(3, 64)

    out_dict, der_dict = compute_outputs_and_derivatives(pinn_model, tau)

    for name in out_dict.keys():
        assert out_dict[name].shape == (N, 1)

    for name in der_dict.keys():
        assert der_dict[name].shape == (N, 1)


def fake_model(tau):

    # Fake model for the next test. Output.shape = (N,4)
    return torch.cat(
        [tau**2, torch.sin(tau), tau**3, 0 * tau + 1],
        dim=1,
    )                                   # (N, 4)

def test_compute_out_der_fake_model():
    '''
    Test with a fake model to assert that the function compute_outputs_and_derivatives returns
    the analytical solution:
    Output:                     Derivatives:
        tau**2                          2*tau
        sin(tau)                        cos(tau)
        3*tau**2                        3*tau**2
        0*tau + 1                       0
        
    '''
    N = 50
    tau = torch.linspace(0, 1, N).reshape(-1, 1)

    out_dict, der_dict = compute_outputs_and_derivatives(fake_model, tau)

    # values of the outputs
    torch.testing.assert_close(out_dict["eta"], tau**2)
    torch.testing.assert_close(out_dict["etadot"], torch.sin(tau))

    # analytical derivatives
    torch.testing.assert_close(der_dict["deta"], 2 * tau)
    torch.testing.assert_close(der_dict["detadot"], torch.cos(tau))
    torch.testing.assert_close(der_dict["dlambda_eta"], 3 * tau**2)
    torch.testing.assert_close(der_dict["dlambda_etadot"], torch.zeros(N, 1))

def make_exact_model(problem):
    """
    Fake model returning the exact dimensionless solution, shape (N, 4).
    """
    v0, gh = problem.eta_dot_0, problem.g_adim
    a = 12 + 6 * v0
    c0 = -6 - 4 * v0
    b = -c0 - gh

    def model(tau):
        eta = 1 + v0 * tau + c0 * tau**2 / 2 + a * tau**3 / 6
        etadot = v0 + c0 * tau + a * tau**2 / 2
        lam_eta = a + 0 * tau          # constant, but still tied to tau for autograd
        lam_etadot = b - a * tau
        return torch.cat([eta, etadot, lam_eta, lam_etadot], dim=1)

    return model


@pytest.mark.parametrize(params, cases)
def test_loss_exact_solution(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)
    model = make_exact_model(p)
    tau = torch.linspace(0, 1, 101, dtype=torch.float64).reshape(-1, 1)

    loss, terms = loss_function(model, p, tau, bc_weight=10.0)

    assert loss.item() < 1e-20
    for name, value in terms.items():
        assert value < 1e-20, name


@pytest.mark.parametrize(params, cases)
def test_loss_sensitivity(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)
    exact = make_exact_model(p)

    def wrong_model(tau):
        out = exact(tau)
        shift = torch.tensor([0.0, 0.1, 0.0, 0.0], dtype=out.dtype)
        return out + shift             # etadot + 0.1

    tau = torch.linspace(0, 1, 101, dtype=torch.float64).reshape(-1, 1)
    loss, terms = loss_function(wrong_model, p, tau, bc_weight=10.0)

    assert terms["ode_eta"] == pytest.approx(0.01, rel=1e-6)   # eta' - (etadot + 0.1) = -0.1
    assert terms["ode_etadot"] < 1e-20                         # unaffected
    assert terms["loss_BC"] > 1e-3                             # BC on etadot broken