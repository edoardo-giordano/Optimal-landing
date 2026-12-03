## Script for the 1D vertical landing problem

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