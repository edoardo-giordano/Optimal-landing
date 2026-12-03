## Script for the 1D vertical landing problem

import numpy as np

class Vertical1DEnergy():

    def __init__(self, y0, y_dot0, t_f, g=1.62):

        # Scales for adimensionalisation
        self.L_scale = y0
        self.T_scale = t_f
        self.V_scale = y0/t_f
        self.A_scale = y0/t_f**2

        # Scale of each variable, keyed by name
        self.scales = {
            "t": self.T_scale,
            "y": self.L_scale,
            "y_dot": self.V_scale,
            "u": self.A_scale,
            "lambda_ydot": self.A_scale,         
            "lambda_y": y0 / t_f**3,             
            "J": y0**2 / t_f**3,
        }

        # Adimensional boundary conditions
        self.eta_0 = y0/self.L_scale
        self.eta_dot_0 = y_dot0/self.V_scale
        self.eta_f = 0
        self.eta_dot_f = 0

        self.tau_0 = 0
        self.tau_f = t_f/self.T_scale

        # Adimentional parameters
        self.g_adim = g/self.A_scale

    def to_dimensionless(self, data):
        '''
        This function converts a dict of physical quantities to dimensionless ones.
        
        INPUT:
        data: dict
            Keys must be in self.scales (e.g. "t", "y", "y_dot", "u").
            Values: floats, np.ndarray or torch.Tensor.
        
        OUTPUT:
        dict: same keys, dimensionless
        '''
        result = {}

        for key, value in data.items():
            scale = self.scales[key] 
            result[key] = value / scale

        return result

    def to_dimensional(self, data):
        """
        Inverse of to_dimensionless.
        """
        result = {}
        for key, value in data.items():
            scale = self.scales[key]
            result[key] = value * scale
        return result

    def ODE_residuals(self, eta, etadot, lambda_eta, lambda_etadot, 
                        deta, detadot, dlambda_eta, dlambda_etadot):
        '''
        Compares the gradients with the ODE and returns the residual
        '''

        u_opt = - lambda_etadot

        # Residuals (4 ODEs → 4 residuals)
        res_1 = deta - etadot
        res_2 = detadot - (u_opt - self.g_adim)
        res_3 = dlambda_eta
        res_4 = dlambda_etadot - (-lambda_eta)

        residuals = {
            "res_eta": res_1,
            "res_etadot": res_2,
            "res_lambda_eta": res_3,
            "res_lambda_etadot": res_4
        }

        return residuals

    def BC_residuals(self, eta0, eta_dot0, etaf, eta_dotf):
        '''
        Calculates the residual of the boundary conditions
        '''

        # Residuals
        res_1 = eta0 - self.eta_0
        res_2 = eta_dot0 - self.eta_dot_0
        res_3 = etaf - self.eta_f
        res_4 = eta_dotf - self.eta_dot_f  

        residuals = {
            "res_eta_0": res_1,
            "res_etadot_0": res_2,
            "res_eta_f": res_3,
            "res_etadot_f": res_4
        }

        return residuals