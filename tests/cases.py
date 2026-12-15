# Cases for tests

#### Parameters for tests
params = "y0, y_dot0, t_f, g"           # [m], [m/s], [s], [m/s^2]

#### Cases for multiple tests (@pytest.mark.parametrize)
cases = [
    (1000, -50, 40, 1.62),              # constant thrust case
    (1000.0, -30.0, 40.0, 1.62),
    (500.0, -20.0, 30.0, 1.62),
]

#### Combinations for output shape test
combinations = [
    (2, 16),
    (3, 64),
    (4, 32)
]