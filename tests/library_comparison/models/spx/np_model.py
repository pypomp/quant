import math

import numpy as np

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


class Model:
    def __init__(self, data, theta, u):
        p = dict(zip(data.param_names, theta))
        self.mu, self.kappa, self.theta = p["mu"], p["kappa"], p["theta"]
        self.xi, self.rho, self.V_0 = p["xi"], p["rho"], p["V_0"]
        self.S0, self.VF = data.S0, data.V_floor
        self.y, self.y_prev = data.ys[u], data.y_prev

    def rinit(self, rng, J):
        x = np.empty((J, 2))
        x[:, 0], x[:, 1] = self.V_0, self.S0
        return x

    def rprocess(self, rng, x, i):
        V, S = x[:, 0], x[:, 1]
        dZ = rng.standard_normal(V.shape)
        dWs = (self.y_prev[i] - self.mu + 0.5 * V) / np.sqrt(V)
        dWv = self.rho * dWs + math.sqrt(1 - self.rho**2) * dZ
        out = np.empty_like(x)
        out[:, 1] = S + S * (self.mu + np.sqrt(np.maximum(V, self.VF)) * dWs)
        out[:, 0] = np.maximum(
            V + self.kappa * (self.theta - V) + self.xi * np.sqrt(V) * dWv, self.VF
        )
        return out

    def dmeasure(self, x, i):
        V = x[:, 0]
        d = self.y[i] - (self.mu - 0.5 * V)
        return -0.5 * (d * d / V + np.log(V)) - HALF_LOG_2PI
