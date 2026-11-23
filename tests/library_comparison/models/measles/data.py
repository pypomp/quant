"""He10 measles (pypomp's model 001b, He et al. 2010 without alpha/mu): London, or the
4-town panel (London, Halesworth, Hastings, Cardiff), one filter per unit.

Per Euler step k of size dt[k], with covariates pop[k], birthrate[k]:
  br   = cohort*birthrate/dt + (1-cohort)*birthrate on the cohort step, else (1-cohort)*birthrate
  seas = 1 + amplitude*0.2411/0.7589 in term time, else 1 - amplitude
  beta = R0 * seas * (1 - exp(-(gamma+mu) dt)) / dt,   mu = 0.02
  foi  = beta (I + iota) / pop
  dW   ~ Gamma(shape dt/sigmaSE^2, scale sigmaSE^2)
  births ~ Poisson(br dt)
  S, E, I each lose Euler-multinomial exits with rates (foi dW/dt, mu), (sigma, mu), (gamma, mu)
  W += (dW - dt)/sigmaSE;  C += I->R transitions;  R = pop - S - E - I
W and C restart at 0 in each observation interval. The term-time and cohort indicators come
from inputs.npz, evaluated with pypomp's own float32 time arithmetic (export_inputs.py).
y ~ Normal(rho C, rho C (1 - rho + psi^2 rho C)) discretised to integers, with tol 1e-18.
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATES = ["S", "E", "I", "R", "W", "C"]
PARAMS = [
    "R0",
    "sigma",
    "gamma",
    "iota",
    "rho",
    "sigmaSE",
    "psi",
    "cohort",
    "amplitude",
    "S_0",
    "E_0",
    "I_0",
    "R_0",
]
MU = 0.02
TOL = 1.0e-18


class Data:
    """ys (U, T); dt, term, cohort_step (K,); pop, birthrate (U, K+1): index k is the covariate
    Euler step k uses (index 0 also feeds rinit); nstep, step0 (T,) per interval."""

    def __init__(self, T=None, panel=False):
        self.path = os.path.join(HERE, "inputs_panel.npz" if panel else "inputs.npz")
        with np.load(self.path) as z:
            d = {k: z[k] for k in z.files}
        names = [str(n) for n in d["param_names"]]
        self.thetas = d["theta"].astype(np.float64)[
            ..., [names.index(n) for n in PARAMS]
        ]
        self.param_names = PARAMS
        self.units = [str(u) for u in d["unit_names"]]
        self.U = len(self.units)
        T = T or len(d["nstep"])
        self.nstep = d["nstep"][:T].astype(np.int64)
        self.step0 = np.concatenate([[0], np.cumsum(self.nstep)[:-1]])
        K = int(self.nstep.sum())
        self.T, self.K = T, K
        self.ys = d["ys"][:, :T].astype(np.float64)
        self.dt = d["dt"][:K].astype(np.float64)
        self.pop = d["pop"][:, : K + 1].astype(np.float64)
        self.birthrate = d["birthrate"][:, : K + 1].astype(np.float64)
        self.term = d["term"][:K].astype(bool)
        self.cohort_step = d["cohort_step"][:K].astype(bool)

    def padded(self):
        """Per-interval float32 arrays (T, M), M = max nstep, padded where an interval is shorter."""
        M = int(self.nstep.max())
        mask = np.arange(M)[None, :] < self.nstep[:, None]
        idx = np.where(mask, self.step0[:, None] + np.arange(M)[None, :], 0)
        f = np.float32
        return {
            "dt": np.where(mask, self.dt[idx], 1.0).astype(f),
            "term": np.where(mask, self.term[idx], False),
            "coh": np.where(mask, self.cohort_step[idx], False),
            "pop": np.where(mask[None], self.pop[:, idx], 1.0).astype(f),  # (U, T, M)
            "br": np.where(mask[None], self.birthrate[:, idx], 0.0).astype(f),
        }
