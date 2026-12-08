#### ------------------------------------
# Test for PINN
#### ------------------------------------

import pytest
import torch 
import torch.nn as nn
from pinn_landing.pinn import PINN

combinations = [
    (2, 16),
    (3, 64),
    (4, 32)
]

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