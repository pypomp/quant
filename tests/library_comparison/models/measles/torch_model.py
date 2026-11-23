import math

import torch

from data import MU, TOL

LOG_TOL = math.log(TOL)
LOG_HALF = math.log(0.5)


def _log1mexp(x):
    near_zero = x > LOG_HALF
    a = torch.log(-torch.expm1(torch.where(near_zero, x, -1.0)))
    b = torch.log1p(-torch.exp(torch.where(near_zero, -1.0, x)))
    return torch.where(near_zero, a, b)


def _log_ndtr_diff(z_hi, z_lo):
    flip = (z_hi + z_lo) > 0.0
    hi = torch.where(flip, -z_lo, z_hi)
    lo = torch.where(flip, -z_hi, z_lo)
    log_hi = torch.special.log_ndtr(hi)
    d = torch.special.log_ndtr(lo) - log_hi
    ok = d < 0.0
    return torch.where(ok, log_hi + _log1mexp(torch.where(ok, d, -1.0)), float("-inf"))


def _make_step(gen):
    def step(
        S, E, Ii, W, C, dt, bop, br_dt, alpha_g, s2, inv_s, iota, pE0, qE1, pI0, qI1
    ):
        return _step(
            gen,
            S,
            E,
            Ii,
            W,
            C,
            dt,
            bop,
            br_dt,
            alpha_g,
            s2,
            inv_s,
            iota,
            pE0,
            qE1,
            pI0,
            qI1,
        )

    return step


def _step(
    gen, S, E, Ii, W, C, dt, bop, br_dt, alpha_g, s2, inv_s, iota, pE0, qE1, pI0, qI1
):
    shape = S.shape
    dw = torch._standard_gamma(alpha_g.expand(shape).contiguous(), generator=gen) * s2
    births = torch.poisson(br_dt.expand(shape).contiguous(), generator=gen)
    rS0 = bop * (Ii + iota) * (dw / dt)
    rsS = rS0 + MU
    scS = (1.0 - torch.exp(-rsS * dt)) / rsS
    pS0 = (rS0 * scS).clamp(0.0, 1.0)
    premS = 1.0 - pS0
    qS1 = (MU * scS / torch.where(premS > 0.0, premS, 1.0)).clamp(0.0, 1.0)
    xS0 = torch.binomial(S, pS0, generator=gen)
    xS1 = torch.binomial(S - xS0, qS1, generator=gen)
    xE0 = torch.binomial(E, pE0.expand(shape).contiguous(), generator=gen)
    xE1 = torch.binomial(E - xE0, qE1.expand(shape).contiguous(), generator=gen)
    xI0 = torch.binomial(Ii, pI0.expand(shape).contiguous(), generator=gen)
    xI1 = torch.binomial(Ii - xI0, qI1.expand(shape).contiguous(), generator=gen)
    return (
        S + births - xS0 - xS1,
        E + xS0 - xE0 - xE1,
        Ii + xE0 - xI0 - xI1,
        W + (dw - dt) * inv_s,
        C + xI0,
    )


def _dmeasure(C, y, rho, psi):
    m = rho * C
    sd = torch.sqrt(m * (1.0 - rho + psi**2 * m)) + TOL
    z_hi, z_lo = (y + 0.5 - m) / sd, (y - 0.5 - m) / sd
    ll = torch.where(y > TOL, _log_ndtr_diff(z_hi, z_lo), torch.special.log_ndtr(z_hi))
    ll = torch.where(
        C < 0, float("-inf"), torch.logaddexp(ll, torch.full_like(ll, LOG_TOL))
    )
    return torch.where(torch.isnan(y), 0.0, ll)


def _exit_probs(r, dt):
    """Euler-multinomial probabilities of the first exit and, given no first exit, the second."""
    rs = r + MU
    sc = (1.0 - torch.exp(-rs * dt)) / rs
    p0 = (r * sc).clamp(0.0, 1.0)
    prem = 1.0 - p0
    return p0, (MU * sc / torch.where(prem > 0.0, prem, 1.0)).clamp(0.0, 1.0)


class Model:
    """x (B, J, 6) = (S, E, I, R, W, C); torch's exact samplers. Everything that depends only on
    the parameters and the Euler grid is computed once per filter, as (B, K) schedules."""

    def __init__(self, data, thetas, units, dev, gen):
        f32 = {"dtype": torch.float32, "device": dev}
        self.d, self.gen = data, gen
        th = {
            k: torch.tensor(thetas[:, j], **f32)[:, None]
            for j, k in enumerate(data.param_names)
        }
        self.th = th
        self.ys = torch.tensor(data.ys[units].T, **f32)[
            :, :, None
        ].contiguous()  # (T, B, 1)
        K = data.K
        self.pop = torch.tensor(data.pop[units], **f32)  # (B, K+1)
        dt = torch.tensor(data.dt, **f32)[None, :]
        term = torch.tensor(data.term, device=dev)[None, :]
        coh = torch.tensor(data.cohort_step, device=dev)[None, :]
        b = torch.tensor(data.birthrate[units, :K], **f32)
        c = th["cohort"]
        br = torch.where(coh, c * b / dt + (1.0 - c) * b, (1.0 - c) * b)
        seas = torch.where(
            term, 1.0 + th["amplitude"] * (0.2411 / 0.7589), 1.0 - th["amplitude"]
        )
        beta = th["R0"] * seas * (1.0 - torch.exp(-(th["gamma"] + MU) * dt)) / dt
        s2 = th["sigmaSE"] ** 2
        self.dt = dt.contiguous()
        self.bop = (beta / self.pop[:, :K]).contiguous()
        self.br_dt = (br * dt).contiguous()
        self.alpha_g = (dt / s2).contiguous()
        self.s2, self.inv_s, self.iota = s2, 1.0 / th["sigmaSE"], th["iota"]
        self.pE0, self.qE1 = _exit_probs(th["sigma"], dt)
        self.pI0, self.qI1 = _exit_probs(th["gamma"], dt)
        self.step = torch.compile(_make_step(gen))
        self.dens = torch.compile(_dmeasure)

    def rinit(self, J):
        th = self.th
        m = self.pop[:, 0:1] / (th["S_0"] + th["E_0"] + th["I_0"] + th["R_0"])
        cols = [
            torch.round(m * th[k]).expand(-1, J) for k in ("S_0", "E_0", "I_0", "R_0")
        ]
        z = torch.zeros_like(cols[0])
        return torch.stack([*cols, z, z], dim=-1)

    def rprocess(self, x, t):
        S, E, Ii = x[..., 0], x[..., 1], x[..., 2]
        W, C = torch.zeros_like(S), torch.zeros_like(S)
        k0, k1 = int(self.d.step0[t]), int(self.d.step0[t] + self.d.nstep[t])
        for k in range(k0, k1):
            s = slice(k, k + 1)
            S, E, Ii, W, C = self.step(
                S,
                E,
                Ii,
                W,
                C,
                self.dt[:, s],
                self.bop[:, s],
                self.br_dt[:, s],
                self.alpha_g[:, s],
                self.s2,
                self.inv_s,
                self.iota,
                self.pE0[:, s],
                self.qE1[:, s],
                self.pI0[:, s],
                self.qI1[:, s],
            )
        R = self.pop[:, k1 - 1 : k1] - S - E - Ii
        return torch.stack([S, E, Ii, R, W, C], dim=-1)

    def dmeasure(self, x, y):
        return self.dens(x[..., 5], y, self.th["rho"], self.th["psi"])
