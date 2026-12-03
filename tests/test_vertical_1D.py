#### Test for the vertical landing 1D problem

import pytest
import numpy as np
from experiments.vertical_landing_1D import Vertical1DEnergy
from pinn_landing.analytic import calculate_solution

params = "y0, y_dot0, t_f, g"           # [m], [m/s], [s], [m/s^2]

cases = [
    (1000, -50, 40, 1.62),
    (1000.0, -30.0, 40.0, 1.62),
    (500.0, -20.0, 30.0, 1.62),
]

@pytest.mark.parametrize(params, cases)
def test_bcs(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)

    # Test for boundary conditions and parameters
    eta_0_expected = 1.0
    eta_dot_0_expected = y_dot0 * t_f / y0
    g_adim_expected = g * t_f**2 / y0

    assert p.eta_0 == pytest.approx(eta_0_expected, abs=1e-12)
    assert p.eta_dot_0 == pytest.approx(eta_dot_0_expected, abs=1e-12)
    assert p.g_adim == pytest.approx(g_adim_expected, abs=1e-12)

#### Test for a round trip: physical → dimensionless → physical

@pytest.mark.parametrize(params, cases)
def test_identity(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)

    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, y_dot0, t_f, g)

    data = {
        "t": t,
        "y": y,
        "y_dot": ydot,
        "u": u,
        "lambda_y": lambda_y,
        "lambda_ydot": lambda_ydot,
    }

    # Round trip: physical -> dimensionless -> physical
    data_back = p.to_dimensional(p.to_dimensionless(data))

    for key in data:
        np.testing.assert_allclose(data_back[key], data[key], rtol=1e-12, atol=1e-12)


#### Test for dimensionless relations

@pytest.mark.parametrize(params, cases)
def test_dimensionless_relations(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, y_dot0, t_f, g    )

    d = p.to_dimensionless(
        {"t": t, "y": y, "y_dot": ydot, "u": u, "lambda_y": lambda_y, "lambda_ydot": lambda_ydot}
    )
    tau = d["t"]

    # Optimality condition: u = -lambda_ydot
    np.testing.assert_allclose(d["u"], -d["lambda_ydot"], atol=1e-12)

    # Costate equation: d(lambda_ydot)/dtau = -lambda_y
    dl_dtau = np.gradient(d["lambda_ydot"], tau, edge_order=2)
    np.testing.assert_allclose(dl_dtau, -d["lambda_y"], atol=1e-6)

    # Boundary conditions
    assert d["y"][0] == pytest.approx(p.eta_0)
    assert d["y_dot"][0] == pytest.approx(p.eta_dot_0)


#### Test on ODE residuals

@pytest.mark.parametrize(params, cases)
def test_ODE_residuals(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, y_dot0, t_f, g)

    d_adim = p.to_dimensionless(
    {"t": t, "y": y, "y_dot": ydot, "u": u, "lambda_y": lambda_y, "lambda_ydot": lambda_ydot}
    )

    deta = np.gradient(d_adim["y"], d_adim["t"], edge_order=2)
    detadot = np.gradient(d_adim["y_dot"], d_adim["t"], edge_order=2)
    dlambda_eta = np.gradient(d_adim["lambda_y"], d_adim["t"], edge_order=2)
    dlambda_etadot = np.gradient(d_adim["lambda_ydot"], d_adim["t"], edge_order=2)

    d_residuals = p.ODE_residuals(
        d_adim["y"], d_adim["y_dot"], d_adim["lambda_y"], d_adim["lambda_ydot"],
        deta, detadot, dlambda_eta, dlambda_etadot
    )

    for key in d_residuals:
        np.testing.assert_allclose(d_residuals[key], 0, atol=1e-6)

#### Testfor boundary conditions

@pytest.mark.parametrize(params, cases)
def test_BC_residuals(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, y_dot0, t_f, g)

    d_adim = p.to_dimensionless(
    {"t": t, "y": y, "y_dot": ydot, "u": u, "lambda_y": lambda_y, "lambda_ydot": lambda_ydot}
    )

    residuals = p.BC_residuals(d_adim["y"][0], d_adim["y_dot"][0],
                               d_adim["y"][-1], d_adim["y_dot"][-1])

    for key in residuals:
        np.testing.assert_allclose(residuals[key], 0, atol=1e-9)

#### Test for sensitivity

@pytest.mark.parametrize(params, cases)
def test_ODE_residuals_sensitivity(y0, y_dot0, t_f, g):

    p = Vertical1DEnergy(y0, y_dot0, t_f, g)
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, y_dot0, t_f, g)

    d = p.to_dimensionless(
        {"t": t, "y": y, "y_dot": ydot, "lambda_y": lambda_y, "lambda_ydot": lambda_ydot}
    )
    tau = d["t"]
    derivs = [np.gradient(d[k], tau, edge_order=2)
              for k in ("y", "y_dot", "lambda_y", "lambda_ydot")]

    # variable to perturb -> residual that must break
    expected_break = {
        "y_dot": "res_eta",
        "lambda_ydot": "res_etadot",
        "lambda_y": "res_lambda_etadot",
    }

    for var, broken in expected_break.items():
        state = {k: d[k].copy() for k in ("y", "y_dot", "lambda_y", "lambda_ydot")}
        state[var] = state[var] + 0.1          # additive perturbation

        res = p.ODE_residuals(
            state["y"], state["y_dot"], state["lambda_y"], state["lambda_ydot"], *derivs
        )
        assert np.max(np.abs(res[broken])) > 1e-2, f"{broken} insensitive to {var}"