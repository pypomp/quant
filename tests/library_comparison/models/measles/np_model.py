import math

import numpy as np
from scipy.special import log_ndtr

from data import MU, TOL

LOG_TOL = math.log(TOL)
LOG_HALF = math.log(0.5)


def _log1mexp(x):
    near_zero = x > LOG_HALF
    a = np.log(-np.expm1(np.where(near_zero, x, -1.0)))
    b = np.log1p(-np.exp(np.where(near_zero, -1.0, x)))
    return np.where(near_zero, a, b)


def log_ndtr_diff(z_hi, z_lo):
    """log(Phi(z_hi) - Phi(z_lo)) without cancellation, as pypomp 1.4.0's measles dmeasure."""
    flip = (z_hi + z_lo) > 0.0
    hi = np.where(flip, -z_lo, z_hi)
    lo = np.where(flip, -z_hi, z_lo)
    log_hi = log_ndtr(hi)
    d = log_ndtr(lo) - log_hi
    ok = d < 0.0
    return np.where(ok, log_hi + _log1mexp(np.where(ok, d, -1.0)), -np.inf)


class Model:
    """x (J, 6) = (S, E, I, R, W, C), float64, numpy's exact samplers."""

    def __init__(self, data, theta, u):
        self.th = dict(zip(data.param_names, theta))
        self.d, self.u, self.y = data, u, data.ys[u]

    def rinit(self, rng, J):
        th = self.th
        m = self.d.pop[self.u, 0] / (th["S_0"] + th["E_0"] + th["I_0"] + th["R_0"])
        x = np.zeros((J, 6))
        for j, k in enumerate(("S_0", "E_0", "I_0", "R_0")):
            x[:, j] = np.round(m * th[k])
        return x

    def rprocess(self, rng, x, i):
        th, d, u = self.th, self.d, self.u
        S, E, I = x[:, 0], x[:, 1], x[:, 2]
        J = S.shape[0]
        W, C = np.zeros(J), np.zeros(J)
        s2 = th["sigmaSE"] ** 2
        for k in range(d.step0[i], d.step0[i] + d.nstep[i]):
            dt, pop, b, coh = d.dt[k], d.pop[u, k], d.birthrate[u, k], th["cohort"]
            br = coh * b / dt + (1 - coh) * b if d.cohort_step[k] else (1 - coh) * b
            seas = (
                1.0 + th["amplitude"] * 0.2411 / 0.7589
                if d.term[k]
                else 1.0 - th["amplitude"]
            )
            beta = th["R0"] * seas * (1.0 - np.exp(-(th["gamma"] + MU) * dt)) / dt
            foi = beta * (I + th["iota"]) / pop
            dw = rng.standard_gamma(dt / s2, J) * s2
            births = rng.poisson(br * dt, J)
            r0 = np.empty((3, J))
            r0[0], r0[1], r0[2] = foi * dw / dt, th["sigma"], th["gamma"]
            rs = r0 + MU
            scale = (1.0 - np.exp(-rs * dt)) / rs
            p0, p1 = r0 * scale, MU * scale
            n = np.stack([S, E, I]).astype(np.int64)
            x0 = rng.binomial(n, np.clip(p0, 0.0, 1.0))
            prem = 1.0 - p0
            x1 = rng.binomial(
                n - x0, np.clip(p1 / np.where(prem > 0.0, prem, 1.0), 0.0, 1.0)
            )
            S = S + births - x0[0] - x1[0]
            E = E + x0[0] - x0[1] - x1[1]
            I = I + x0[1] - x0[2] - x1[2]
            W = W + (dw - dt) / th["sigmaSE"]
            C = C + x0[2]
        R = pop - S - E - I
        return np.stack([S, E, I, R, W, C], axis=1)

    def dmeasure(self, x, i):
        y, C = self.y[i], x[:, 5]
        if np.isnan(y):
            return np.zeros(len(C))
        m = self.th["rho"] * C
        v = m * (1.0 - self.th["rho"] + self.th["psi"] ** 2 * m)
        sd = np.sqrt(v) + TOL
        z_hi, z_lo = (y + 0.5 - m) / sd, (y - 0.5 - m) / sd
        ll = log_ndtr_diff(z_hi, z_lo) if y > TOL else log_ndtr(z_hi)
        return np.where(C < 0, -np.inf, np.logaddexp(ll, LOG_TOL))
