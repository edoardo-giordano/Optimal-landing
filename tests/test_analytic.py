## -----------------------------------
#  Tests for the analytic.py module
## -----------------------------------

import pytest
import numpy as np
from scipy.integrate import quad

from pinn_landing.analytic import (
    calculate_c1c2_1D,
    calculate_cost_J,
    calculate_solution,
    u_optimal_fnc,
)

#### Cases for multiple tests (@pytest.mark.parametrize)
cases = [
    (1000.0, -50.0, 40.0, 1.62),  # constant thrust case
    (1000.0, -30.0, 40.0, 1.62),
    (500.0, -20.0, 30.0, 1.62),
]

#### Test for c1 and c2 on a specific case

def test_coefficients_knowncase():

    y0 = 1000               # [m]
    y_dot0 = -50            # [m/s]
    t_f = 40                # [s]
    g = 1.62                # [m/s^2]

    c1_expected = 0
    c2_expected = -2.87

    c1, c2 = calculate_c1c2_1D(y0, y_dot0, t_f, g)

    assert c1 == pytest.approx(c1_expected, abs=1e-12)
    assert c2 == pytest.approx(c2_expected, rel=1e-9)

#### Test for the boundary conditions

@pytest.mark.parametrize("y0, ydot0, t_f, g", cases)
def test_boundary_conditions(y0, ydot0, t_f, g):
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, ydot0, t_f, g)
    np.testing.assert_allclose([y[0], ydot[0]], [y0, ydot0], rtol=1e-12)
    np.testing.assert_allclose([y[-1], ydot[-1]], [0.0, 0.0], atol=1e-9)

#### Test for ODE residuals
# derivatives of y and y_dot are computed via np.gradient (finite differences) 
# and must be close to the real ODE

@pytest.mark.parametrize("y0, ydot0, t_f, g", cases)
def test_ode_residuals(y0, ydot0, t_f, g):
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, ydot0, t_f, g)
    dy_dt = np.gradient(y, t, edge_order=2)
    dydot_dt = np.gradient(ydot, t, edge_order=2)
    dlambda_ydot_dt = np.gradient(lambda_ydot, t, edge_order=2)

    np.testing.assert_allclose(dy_dt, ydot, atol=1e-4)
    np.testing.assert_allclose(dydot_dt, u - g, atol=1e-4)
    np.testing.assert_allclose(dlambda_ydot_dt, -lambda_y, atol=1e-4)

#### Test for constants
# H and lambda_y must be constants during the trajectory, given the problem

@pytest.mark.parametrize("y0, ydot0, t_f, g", cases)
def test_constants(y0, ydot0, t_f, g):
    c1, c2, t, y, ydot, lambda_y, lambda_ydot, u, H, feasible = calculate_solution(y0, ydot0, t_f, g)
    np.testing.assert_allclose(H, H[0], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(lambda_y, lambda_y[0], rtol=1e-10, atol=1e-10)

#### Test for J
# J (analytical) must match the quadrature

@pytest.mark.parametrize("y0, ydot0, t_f, g", cases)
def test_cost_matches_quadrature(y0, ydot0, t_f, g):
    c1, c2 = calculate_c1c2_1D(y0, ydot0, t_f, g)
    J_closed = calculate_cost_J(c1, c2, t_f)
    J_quad = 0.5 * quad(lambda t: u_optimal_fnc(t, c1, c2) ** 2, 0, t_f)[0]
    assert J_closed == pytest.approx(J_quad, rel=1e-10)