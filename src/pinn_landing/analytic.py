## Code for the 1D problem analytic solution

import numpy as np
from scipy.integrate import quad

def calculate_c1c2_1D(y0, y_dot0, t_f, g=1.62): 
    '''
    This function calculates the analytical coefficients for the 1D optimal linear problem: 
    state: y, y_dot
    final time: locked
    control: u (acceleration due to thrust T)

    INPUT: y(t0) [m], y_dot(t0) [m/s], t_f [s], g [m/s^2] (gravitational acceleration)
    OUTPUT: c1, c2 for the optimal problem
    '''

    c1 = 12*y0/(t_f**3) + 6*y_dot0/(t_f**2)

    c2 = 6*y0/(t_f**2) + 4*y_dot0/t_f - g
    
    return c1, c2

def calculate_solution(y0, y_dot0, t_f, g=1.62):
    '''
    This function calculates the state and co-states for the optimal solution over time.

    INPUT: 
    y(t0): float - initial position [m]
    y_dot(t0): float - initial velocity [m/s] 
    t_f: float - final time [s] 
    g: float - (gravitational acceleration) [m/s^2]

    OUTPUT: 
    y(t), y_dot(t), u(t), lambda_y(t), lambda_y_dot(t), u(t), H(t): np.array
    ''' 
    n_grid = 2001                                                                               # trajectory grid (len of the vectors)

    c1, c2 = calculate_c1c2_1D(y0, y_dot0, t_f, g)

    t_vect = np.array(np.linspace(0, t_f, n_grid))                                              # [s]

    y_vect = y0 + y_dot0*t_vect - 0.5*g*t_vect**2 - 0.5*c2*t_vect**2 + 1/6 * c1*t_vect**3       # [m]

    y_dot_vect = y_dot0 - g*t_vect - c2*t_vect + 0.5*c1*t_vect**2                               # [m/s]

    lambda_y_vect = c1 * np.array(np.ones(len(t_vect)))                                         # [ ]
    
    lambda_ydot_vect = -c1*t_vect + c2                                                          # [ ]

    u_vect = u_optimal_fnc(t_vect, c1, c2)                                                      # [N]

    H_vect = calculate_H(u_vect, y_dot_vect, lambda_y_vect, lambda_ydot_vect, g)                # [ ]

    feasible = is_feasible(y_vect, u_vect)

    return c1, c2, t_vect, y_vect, y_dot_vect, lambda_y_vect, lambda_ydot_vect, u_vect, H_vect, feasible


def calculate_cost_J(c1, c2, t_f):
    '''
    Energy cost  J = 1/2 * integral_0^t_f(u**2)dt in closed form.
    
    INPUT: 
    c1, c2: float, coefficients of the optimal control
    t_f: float, final time [s]

    OUTPUT: 
    J: float - cost [m^2/s^3]
    '''

    J = 0.5 * (c1**2 * t_f**3 / 3 - c1 * c2 * t_f**2 + c2**2 * t_f)

    return J


def u_optimal_fnc(t, c1, c2):
    """
    Optimal control u(t) = c1*t - c2  [m/s^2]
    """
    return c1*t - c2


def calculate_H(u, y_dot, lambda_y, lambda_ydot, g=1.62):
    '''
    System's Hamiltonian H
    
    INPUT:
    u: np.array, control [m/s^2]
    y_dot: np.array, velocity state [m/s]
    lambda_y, lmbda_ydot: np.array, co-states [ ]
    
    OUTPUT:
    H: np.array, Hamiltionian(t)
    '''

    H = 0.5 * u**2 + lambda_y * y_dot + lambda_ydot*(u-g)
    H = np.array(H)

    return H

def is_feasible(y, u, tol=1e-9):
    '''
    Check if the trajectory is physically feasible.
    A trajectory is feasible if altitude and thrust are non-negative
    at every time step (up to a small numerical tolerance).
    
    INPUT:
    y: np.array - vertical position [m] 
    u: np.array - control [m/s^2]
    tol: float - tolerance
    
    OUTPUT: 
    ammissible: boolean - True if y >=0 and u>=0 everywhere
    '''

    mask_y = y >= -tol              # y is okay
    mask_u = u >= -tol              # u is okay

    feasible = bool(np.all(mask_y) and np.all(mask_u))

    return feasible