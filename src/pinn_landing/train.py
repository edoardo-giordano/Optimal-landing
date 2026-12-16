#### ---------------------------
# Train
#### ---------------------------

import torch
from pinn_landing.pinn import PINN, compute_outputs_and_derivatives
from pinn_landing.problems.vertical_landing_1D import Vertical1DEnergy

# Loss function

def loss_function(model, problem:Vertical1DEnergy, tau, bc_weight):
    '''
    Loss function for the input model and problem

    INPUT:
    model: torch model
    problem: one of the defined problem (e.g. Vertical1DEnergy)
    tau: torch tensor of the collocation points (N,1)
    bc_weight: scalar, weights the bc residuals in the loss computation

    OUTPUT: 
    loss: scalar
    terms: dict, contains every loss term
    '''

    out_dict, der_dict = compute_outputs_and_derivatives(model, tau)

    #### ODE loss

    ODE_res = problem.ODE_residuals(**out_dict, **der_dict)             # dict with 4 residuals (N,1)

    terms = {}                                                          # dict for every term
    loss_ODE = 0
    for name, res in ODE_res.items():
        term = res.pow(2).mean()                                        # tensor scalar
        terms["ode_" + name.removeprefix("res_")] = term.item()         # scalar
        loss_ODE = loss_ODE + term                                      # loss is still linked to the neural graph

    #### BC loss
    tau0 = torch.zeros(1, 1, dtype=tau.dtype)
    tau1 = torch.ones(1, 1, dtype=tau.dtype)

    out0 = model(tau0)                                                  # (1, 4): eta, etadot, lambda_eta, lambda_etadot at tau = 0
    out1 = model(tau1)                                                  # (1, 4) at tau = 1

    BC_res = problem.BC_residuals(
        out0[0, 0], out0[0, 1],                                         # eta(0), etadot(0)
        out1[0, 0], out1[0, 1],                                         # eta(1), etadot(1)
    )

    loss_BC = 0
    for name, res in BC_res.items():
        term = res.pow(2)                                               # no .mean(), already scalar
        terms["bc_"+ name.removeprefix("res_")] = term.item()
        loss_BC = loss_BC + term

    total_loss = loss_ODE + bc_weight * loss_BC

    terms["loss_ODE"] = loss_ODE.item()
    terms["loss_BC"] = loss_BC.item()
    terms["loss_total"] = total_loss.item()

    return total_loss, terms


def train_adam(model, problem, tau, n_steps, lr, bc_weight):
    '''
    Pipeline for ADAM optimiser
    '''

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []

    for step in range(n_steps):
        optimizer.zero_grad()
        loss, terms = loss_function(model, problem, tau, bc_weight)
        loss.backward()
        optimizer.step()
        history.append(terms)

    return history


def train_lbfgs(model, problem, tau, n_steps, bc_weight, history_size=50):
    '''
    Pipeline for L-GBFS optimiser
    '''
    
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=20,                   # internal iterations per .step()
        history_size=history_size,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-12,
        tolerance_change=1e-14,
    )
    
    history = []
    last = {}

    # For L-GBFS optimiser a closure is needed
    def closure():
        optimizer.zero_grad()
        loss, terms = loss_function(model, problem, tau, bc_weight)
        loss.backward()
        last["terms"] = terms          # keep the terms of the last evaluation
        return loss

    for _ in range(n_steps):
        optimizer.step(closure)
        history.append(last["terms"])

    return history