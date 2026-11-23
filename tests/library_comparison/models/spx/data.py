"""S&P 500 stochastic volatility with leverage (pypomp.models.spx, Breto 2014).

One process step per observation. The step into observation n reads y_prev[n], the previous
return (0 for the first step), and a N(0, 1) draw dZ:
    dWs = (y_prev - mu + V/2) / sqrt(V)
    dWv = rho dWs + sqrt(1 - rho^2) dZ
    S  <- S + S (mu + sqrt(max(V, V_floor)) dWs)
    V  <- max(V + kappa (theta - V) + xi sqrt(V) dWv, V_floor)
y_n ~ N(mu - V/2, sqrt(V)); x0 = (V_0, S0), deterministic.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATES = ["V", "S"]


class Data:
    def __init__(self, T=None, panel=False):
        with np.load(os.path.join(HERE, "inputs.npz")) as z:
            self.raw = {k: z[k] for k in z.files}
        T = T or len(self.raw["ys"])
        self.T, self.U = T, 1
        self.ys = self.raw["ys"][None, :T].astype(np.float64)
        self.y_prev = self.raw["y_prev"][:T].astype(np.float64)
        self.thetas = self.raw["thetas"][:, None, :].astype(np.float64)
        self.param_names = [str(n) for n in self.raw["param_names"]]
        self.S0 = float(self.raw["S0"])
        self.V_floor = float(self.raw["V_floor"])
