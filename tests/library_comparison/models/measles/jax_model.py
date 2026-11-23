import math

import jax
import jax.numpy as jnp
import numpy as np

from data import MU, TOL

LOG_TOL = math.log(TOL)
LOG_HALF = math.log(0.5)


def euler_probs(r0, dt):
    rs = r0 + MU
    scale = (1.0 - jnp.exp(-rs * dt)) / rs
    return r0 * scale, MU * scale


def _log1mexp(x):
    near_zero = x > LOG_HALF
    a = jnp.log(-jnp.expm1(jnp.where(near_zero, x, -1.0)))
    b = jnp.log1p(-jnp.exp(jnp.where(near_zero, -1.0, x)))
    return jnp.where(near_zero, a, b)


def log_ndtr_diff(z_hi, z_lo):
    flip = (z_hi + z_lo) > 0.0
    hi = jnp.where(flip, -z_lo, z_hi)
    lo = jnp.where(flip, -z_hi, z_lo)
    log_hi = jax.scipy.special.log_ndtr(hi)
    d = jax.scipy.special.log_ndtr(lo) - log_hi
    ok = d < 0.0
    return jnp.where(ok, log_hi + _log1mexp(jnp.where(ok, d, -1.0)), -jnp.inf)


class Model:
    """x (6,) = (S, E, I, R, W, C); theta in data.PARAMS order. Each interval's inputs carry its
    Euler grid and covariates, so the time-inhomogeneous process needs no time index."""

    def __init__(self, data, args):
        self.I = {k: i for i, k in enumerate(data.param_names)}
        pad = data.padded()
        self.max_steps = pad["dt"].shape[1]
        self.nstep_fixed = (
            int(data.nstep[0]) if (data.nstep == data.nstep[0]).all() else None
        )
        self.Y = jnp.asarray(data.ys, dtype=jnp.float32)
        self.POP, self.BR = jnp.asarray(pad["pop"]), jnp.asarray(pad["br"])
        self.shared = {
            "dt": jnp.asarray(pad["dt"]),
            "term": jnp.asarray(pad["term"]),
            "coh": jnp.asarray(pad["coh"]),
            "nstep": jnp.asarray(data.nstep, dtype=jnp.int32),
        }
        self.fast = args.samplers == "pypomp"
        if self.fast:
            from pypomp.models.measles import _samplers

            self.smp = _samplers
            self.n_uniforms = _samplers.N_GAMMA_UNIFORMS + 7
        self.meta = {
            "samplers": "pypomp.random inverse-CDF"
            if self.fast
            else "jax.random exact",
        }
        assert np.all(data.nstep > 0)

    def inputs(self, u):
        return {"y": self.Y[u], "pop": self.POP[u], "br": self.BR[u], **self.shared}

    def rinit(self, theta, mi0):
        I = self.I
        m = mi0["pop"][0] / (
            theta[I["S_0"]] + theta[I["E_0"]] + theta[I["I_0"]] + theta[I["R_0"]]
        )
        S, E, Ii, R = (jnp.round(m * theta[I[k]]) for k in ("S_0", "E_0", "I_0", "R_0"))
        return jnp.stack([S, E, Ii, R, 0.0 * S, 0.0 * S])

    def _rates(self, th, dt, b, term, coh):
        I = self.I
        cohort, amp = th[I["cohort"]], th[I["amplitude"]]
        br = jnp.where(coh, cohort * b / dt + (1 - cohort) * b, (1 - cohort) * b)
        seas = jnp.where(term, 1.0 + amp * 0.2411 / 0.7589, 1 - amp)
        beta = th[I["R0"]] * seas * (1.0 - jnp.exp(-(th[I["gamma"]] + MU) * dt)) / dt
        return br, beta

    def _step(self, r, x, th, dt, pop, b, term, coh):
        """One Euler step; r is a PRNG key (jax samplers) or pre-drawn uniforms (pypomp samplers)."""
        I = self.I
        br, beta = self._rates(th, dt, b, term, coh)
        S, E, Ii, R, W, C = x
        s2 = th[I["sigmaSE"]] ** 2
        if self.fast:
            smp = self.smp
            Sv, Ev, Iv = x[0:1], x[1:2], x[2:3]  # smp helpers expect a particle axis
            foi = beta * (Iv + th[I["iota"]]) / pop
            u_gamma, u = r[: smp.N_GAMMA_UNIFORMS], r[smp.N_GAMMA_UNIFORMS :]
            dw = smp.gamma(u_gamma, dt / s2)[0] * s2
            births = smp.poisson(u[0], br * dt)[0]
            tS0, tS1 = smp.euler_exits(u[1], u[2], Sv, foi * dw / dt, MU, dt)
            tE0, tE1 = smp.euler_exits(u[3], u[4], Ev, th[I["sigma"]], MU, dt)
            tI0, tI1 = smp.euler_exits(u[5], u[6], Iv, th[I["gamma"]], MU, dt)
            x0 = jnp.stack([tS0[0], tE0[0], tI0[0]])
            x1 = jnp.stack([tS1[0], tE1[0], tI1[0]])
        else:
            foi = beta * (Ii + th[I["iota"]]) / pop
            kg, kp, kb0, kb1 = jax.random.split(r, 4)
            dw = jax.random.gamma(kg, dt / s2) * s2
            births = jax.random.poisson(kp, br * dt).astype(jnp.float32)
            p0, p1 = euler_probs(
                jnp.stack([foi * dw / dt, th[I["sigma"]], th[I["gamma"]]]), dt
            )
            n = jnp.stack([S, E, Ii])
            x0 = jax.random.binomial(kb0, n, jnp.clip(p0, 0.0, 1.0))
            prem = 1.0 - p0
            x1 = jax.random.binomial(
                kb1, n - x0, jnp.clip(p1 / jnp.where(prem > 0.0, prem, 1.0), 0.0, 1.0)
            )
        S = S + births - x0[0] - x1[0]
        E = E + x0[0] - x0[1] - x1[1]
        Ii = Ii + x0[1] - x0[2] - x1[2]
        R = pop - S - E - Ii
        W = W + (dw - dt) / th[I["sigmaSE"]]
        C = C + x0[2]
        return jnp.stack([S, E, Ii, R, W, C])

    def rprocess(self, key, x, mi, theta):
        x = x.at[4].set(0.0).at[5].set(0.0)
        n = self.nstep_fixed if self.nstep_fixed is not None else mi["nstep"]

        def body(j, carry):
            x, key = carry
            key, sub = jax.random.split(key)
            r = jax.random.uniform(sub, (self.n_uniforms, 1)) if self.fast else sub
            x = self._step(
                r,
                x,
                theta,
                mi["dt"][j],
                mi["pop"][j],
                mi["br"][j],
                mi["term"][j],
                mi["coh"][j],
            )
            return x, key

        return jax.lax.fori_loop(0, n, body, (x, key))[0]

    def dmeasure(self, x, mi, theta):
        I = self.I
        y, C = mi["y"], x[5]
        rho, psi = theta[I["rho"]], theta[I["psi"]]
        m = rho * C
        sd = jnp.sqrt(m * (1.0 - rho + psi**2 * m)) + TOL
        z_hi, z_lo = (y + 0.5 - m) / sd, (y - 0.5 - m) / sd
        ll = jnp.where(
            y > TOL, log_ndtr_diff(z_hi, z_lo), jax.scipy.special.log_ndtr(z_hi)
        )
        ll = jnp.where(C < 0, -jnp.inf, jnp.logaddexp(ll, LOG_TOL))
        return jnp.where(jnp.isnan(y), 0.0, ll)
