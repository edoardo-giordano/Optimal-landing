#### -----------------------
#   PINN 
#### -----------------------

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

class PINN(nn.Module):
    """
    PINN for the optimal control
    """
    def __init__(self, hidden_layers=3, width=64):
        """
        Initializes the layers of the neural network.
        """       
        super().__init__()
        
        layers = [nn.Linear(1, width), nn.Tanh()]                       # first layer, always present
        
        for _ in range(hidden_layers - 1):                              # hidden layers
            layers = layers + [nn.Linear(width, width), nn.Tanh()]      
        layers.append(nn.Linear(width, 4))                              # output layer
        
        self.layers = nn.Sequential(*layers)                            # compose layers in sequence

        for m in self.layers:                                           # Xavier initialisation
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)
        

    def forward(self, x):
        """
        Defines the forward pass of the model.

        INPUT:
        x: The input tensor.

        OUTPUT:
        The output tensor after passing through the network layers.
        """
        x = self.layers(x)
        return x    

def compute_outputs_and_derivatives(model, tau:torch.Tensor):
    '''
    This function computes the outputs and derivatives of the model.
    The function is outside the PINN class to be reusable.

    INPUT:
    model: a neural network model
    tau: (N,1) tensor input

    OUTPUT:
    outputs: eta, etadot, lambda_eta, lambda_etadot → (N,1)
    derivatives: outputs derivatives wrt tau → (N,1)
    '''

    tau = tau.detach().requires_grad_(True)                     # make a copy
    out = model(tau)                                            # (N,4) output  

    names = ["eta", "etadot", "lambda_eta", "lambda_etadot"]

    out_dict = {}
    for i, name in enumerate(names):
        out_dict[name] = out[:, i:i+1]
    
    deriv_dict = {}

    # Compute the derivatives N of out(i) wrt tau.
    for i, name in enumerate(names):
        der = torch.autograd.grad(out[:, i],                                # function to be derived                 
                                tau,                                        # independent variable
                                grad_outputs=torch.ones_like(out[:, i]),    # dimension (N,)
                                create_graph=True                           # creates a computational graph 
                                )[0]                                        # autograd.grad returns a tuple, only the first element is needed
        deriv_dict[f"d{name}"] = der

    return out_dict, deriv_dict