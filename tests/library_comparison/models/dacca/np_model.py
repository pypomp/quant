import numpy as np

from data import LTOL, TOL

LOG_SQRT_2PI = 0.5 * np.log(2.0 * np.pi)


class Model:
    """x (J, 8) = (S, I, Y, Mn, R1, R2, R3, count)."""

    def __init__(self, data, theta, u):
        th = dict(zip(data.param_names, theta))
        self.th, self.y, self.pop0 = th, data.ys[u], data.pop0
        self.cov, self.dt = data.cov, data.dt
        bs = np.array([th[f"bs{i}"] for i in range(1, 7)])
        om = np.array([th[f"omegas{i}"] for i in range(1, 7)])
        self.beta = np.exp(
            th["beta_trend"] * self.cov[..., 0] + self.cov[..., 3:9] @ bs
        )  # (T, K)
        self.omega = np.exp(self.cov[..., 3:9] @ om)

    def rinit(self, rng, J):
        th = self.th
        ivp = np.array([th[k] for k in ("S_0", "I_0", "Y_0", "R1_0", "R2_0", "R3_0")])
        S, I, Y, R1, R2, R3 = self.pop0 * ivp / ivp.sum()
        return np.tile([S, I, Y, 0.0, R1, R2, R3, 0.0], (J, 1))

    def rprocess(self, rng, x, i):
        th = self.th
        gamma, m, rho, c = th["gamma"], th["m"], th["rho"], th["c"]
        sigma, alpha, delta, neps = (
            th["sigma"],
            th["alpha"],
            th["delta"],
            3.0 * th["epsilon"],
        )
        S, I, Y, _, R1, R2, R3, cnt = x.T
        Mn = np.zeros_like(S)
        for k in range(self.dt.shape[1]):
            dt, dpopdt, pop = self.dt[i, k], self.cov[i, k, 1], self.cov[i, k, 2]
            dw = rng.standard_normal(S.shape) * np.sqrt(dt)
            effI = (I / pop) ** alpha
            inf = (self.omega[i, k] + (self.beta[i, k] + sigma * dw / dt) * effI) * S
            pass0, pass1, pass2, pass3 = gamma * I, neps * R1, neps * R2, neps * R3
            disease = m * I
            new = (
                S + (dpopdt + delta * pop - inf - delta * S + pass3 + rho * Y) * dt,
                I + (c * inf - disease - delta * I - pass0) * dt,
                Y + ((1 - c) * inf - delta * Y - rho * Y) * dt,
                Mn + disease * dt,
                R1 + (pass0 - pass1 - delta * R1) * dt,
                R2 + (pass1 - pass2 - delta * R2) * dt,
                R3 + (pass2 - pass3 - delta * R3) * dt,
            )
            cnt = cnt + np.any(np.stack(new) < 0, axis=0)
            S, I, Y, Mn, R1, R2, R3 = (np.maximum(v, 0.0) for v in new)
        return np.stack([S, I, Y, Mn, R1, R2, R3, cnt], axis=1)

    def dmeasure(self, x, i):
        Mn, cnt = x[:, 3], x[:, 7]
        v = self.th["tau"] * Mn
        sc = v + TOL
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            z = (self.y[i] - Mn) / sc
            ll = np.logaddexp(-0.5 * z * z - np.log(sc) - LOG_SQRT_2PI, LTOL)
        return np.where(np.isfinite(v) & (cnt <= 0), ll, LTOL)
