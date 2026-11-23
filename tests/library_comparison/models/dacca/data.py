"""Dhaka cholera (pypomp's dacca, King et al. 2008).

Per Euler step of size dt, with covariates (trend, dpopdt, pop, seas1..6) at the start of the
step and eps ~ N(0, 1):
  beta  = exp(beta_trend * trend + seas . bs)       omega = exp(seas . omegas)
  dw    = eps * sqrt(dt)                            effI  = (I / pop) ** alpha
  inf   = (omega + (beta + sigma * dw / dt) * effI) * S
  S  += (dpopdt + delta*pop - inf - delta*S + 3*epsilon*R3 + rho*Y) dt
  I  += (c*inf - m*I - delta*I - gamma*I) dt
  Y  += ((1-c)*inf - delta*Y - rho*Y) dt
  R1 += (gamma*I - 3*epsilon*R1 - delta*R1) dt   (R2, R3 likewise, fed by R1, R2)
  Mn += m*I dt
  count += any of (S, I, Y, Mn, R1, R2, R3) < 0; then every compartment is clipped at 0.
Mn restarts at 0 in each observation interval; count never does.
rinit: (S, I, Y, R1, R2, R3) = pop(t0) * (S_0, I_0, Y_0, R1_0, R2_0, R3_0) / sum, Mn = count = 0.
dmeasure: v = tau * Mn; log(1e-18) if v is not finite or count > 0, else
logaddexp(log N(y; Mn, v + 1e-18), log(1e-18)).
"""

import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STATES = ["S", "I", "Y", "Mn", "R1", "R2", "R3", "count"]
TOL = 1.0e-18
LTOL = float(np.log(TOL))


class Data:
    """cov (T, K, 9) and dt (T, K): row k of interval i is its Euler step k."""

    def __init__(self, T=None, panel=False):
        with np.load(os.path.join(HERE, "inputs.npz")) as z:
            raw = {k: z[k] for k in z.files}
        T = T or len(raw["ys"])
        K = int(raw["nstep"][0])
        assert (raw["nstep"] == K).all()
        self.T, self.K, self.U = T, K, 1
        self.ys = raw["ys"][None, :T].astype(np.float64)
        self.thetas = raw["thetas"][:, None, :].astype(np.float64)
        self.param_names = [str(n) for n in raw["paramnames"]]
        assert [str(s) for s in raw["statenames"]] == STATES
        self.covars = raw["covars"][: T * K + 1]
        self.dt_flat = raw["dt"][: T * K]
        self.cov = self.covars[: T * K].reshape(T, K, -1).astype(np.float64)
        self.dt = self.dt_flat.reshape(T, K).astype(np.float64)
        self.pop0 = float(raw["covars"][0, 2])
