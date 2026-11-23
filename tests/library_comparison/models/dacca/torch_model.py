import math

import numpy as np
import torch

from data import LTOL, TOL

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def _step(
    S,
    I,
    Y,
    R1,
    R2,
    R3,
    Mn,
    cnt,
    dw,
    om,
    be,
    gamma,
    m,
    rho,
    c,
    sigma,
    alpha,
    delta,
    neps,
    dt,
    dpopdt,
    pop,
):
    effI = (I / pop) ** alpha
    inf = (om + (be + sigma * dw / dt) * effI) * S
    pass0, pass1, pass2, pass3 = gamma * I, neps * R1, neps * R2, neps * R3
    disease = m * I
    S_n = S + (dpopdt + delta * pop - inf - delta * S + pass3 + rho * Y) * dt
    I_n = I + (c * inf - disease - delta * I - pass0) * dt
    Y_n = Y + ((1 - c) * inf - delta * Y - rho * Y) * dt
    R1_n = R1 + (pass0 - pass1 - delta * R1) * dt
    R2_n = R2 + (pass1 - pass2 - delta * R2) * dt
    R3_n = R3 + (pass2 - pass3 - delta * R3) * dt
    Mn_n = Mn + disease * dt
    neg = (
        (S_n < 0)
        | (I_n < 0)
        | (Y_n < 0)
        | (Mn_n < 0)
        | (R1_n < 0)
        | (R2_n < 0)
        | (R3_n < 0)
    )
    return (
        S_n.clamp_min(0),
        I_n.clamp_min(0),
        Y_n.clamp_min(0),
        R1_n.clamp_min(0),
        R2_n.clamp_min(0),
        R3_n.clamp_min(0),
        Mn_n.clamp_min(0),
        cnt + neg,
    )


def _dmeasure(Mn, cnt, y, tau):
    v = tau * Mn
    sc = v + TOL
    z = (y - Mn) / sc
    ll = torch.logaddexp(
        -0.5 * z * z - torch.log(sc) - LOG_SQRT_2PI, torch.full_like(z, LTOL)
    )
    return torch.where(torch.isfinite(v) & (cnt <= 0), ll, torch.full_like(ll, LTOL))


class Model:
    """x (B, J, 8) = (S, I, Y, Mn, R1, R2, R3, count); one row of th (B, P) per filter."""

    def __init__(self, data, thetas, units, dev, gen):
        f32 = {"dtype": torch.float32, "device": dev}
        self.gen, self.dev = gen, dev
        P = {k: i for i, k in enumerate(data.param_names)}
        self.P = P
        self.th = torch.tensor(thetas, **f32)
        self.ys = torch.tensor(data.ys[units].T, **f32)[:, :, None].contiguous()
        self.cov = torch.tensor(data.cov, **f32)
        # Per-step scalars as 0-d tensors (Python floats would recompile the step for every value);
        # sqrt(dt) as Python floats, so drawing dw never syncs the device.
        self.dt, self.dpopdt, self.pop = (
            torch.tensor(a, **f32)
            for a in (data.dt, data.cov[..., 1], data.cov[..., 2])
        )
        self.sqrt_dt = np.sqrt(data.dt).tolist()
        self.pop0 = data.pop0
        self.step = torch.compile(_step)
        self.dens = torch.compile(_dmeasure)

    def g(self, k):
        return self.th[:, self.P[k]].unsqueeze(1)

    def rinit(self, J):
        ivp = self.th[
            :, [self.P[k] for k in ("S_0", "I_0", "Y_0", "R1_0", "R2_0", "R3_0")]
        ]
        S, I, Y, R1, R2, R3 = (self.pop0 * ivp / ivp.sum(dim=1, keepdim=True)).unbind(
            -1
        )
        z = torch.zeros_like(S)
        x0 = torch.stack([S, I, Y, z, R1, R2, R3, z], dim=-1)
        return x0.unsqueeze(1).expand(-1, J, 8)

    def rprocess(self, x, t):
        g = self.g
        pars = (
            g("gamma"),
            g("m"),
            g("rho"),
            g("c"),
            g("sigma"),
            g("alpha"),
            g("delta"),
            3.0 * g("epsilon"),
        )
        cov = self.cov[t]
        bs = self.th[:, [self.P[f"bs{i}"] for i in range(1, 7)]]
        om = self.th[:, [self.P[f"omegas{i}"] for i in range(1, 7)]]
        beta = torch.exp(g("beta_trend") * cov[:, 0] + bs @ cov[:, 3:9].T)  # (B, K)
        omega = torch.exp(om @ cov[:, 3:9].T)
        S, I, Y, _, R1, R2, R3, cnt = x.unbind(-1)
        Mn = torch.zeros_like(S)
        for k in range(cov.shape[0]):
            dw = (
                torch.randn(S.shape, device=self.dev, generator=self.gen)
                * self.sqrt_dt[t][k]
            )
            S, I, Y, R1, R2, R3, Mn, cnt = self.step(
                S,
                I,
                Y,
                R1,
                R2,
                R3,
                Mn,
                cnt,
                dw,
                omega[:, k : k + 1],
                beta[:, k : k + 1],
                *pars,
                self.dt[t, k],
                self.dpopdt[t, k],
                self.pop[t, k],
            )
        return torch.stack([S, I, Y, Mn, R1, R2, R3, cnt], dim=-1)

    def dmeasure(self, x, y):
        return self.dens(x[..., 3], x[..., 7], y, self.g("tau"))
