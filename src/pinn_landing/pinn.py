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