import jax
import jax.numpy as jnp

from data import LTOL, TOL


class Model:
    """x (8,) = (S, I, Y, Mn, R1, R2, R3, count); inputs carry each interval's covariates and dt."""

    def __init__(self, data, args):
        self.meta = {}
        self.P = {k: i for i, k in enumerate(data.param_names)}
        self.ys = jnp.asarray(data.ys, dtype=jnp.float32)
        self.cov = jnp.asarray(data.cov, dtype=jnp.float32)
        self.dt = jnp.asarray(data.dt, dtype=jnp.float32)
        self.pop0 = data.pop0

    def inputs(self, u):
        return {"y": self.ys[u], "cov": self.cov, "dt": self.dt}

    def rinit(self, theta, mi0):
        ivp = jnp.stack(
            [theta[self.P[k]] for k in ("S_0", "I_0", "Y_0", "R1_0", "R2_0", "R3_0")]
        )
        S, I, Y, R1, R2, R3 = self.pop0 * ivp / jnp.sum(ivp)
        z = jnp.zeros_like(S)
        return jnp.stack([S, I, Y, z, R1, R2, R3, z])

    def rprocess(self, key, x, mi, theta):
        th = {k: theta[i] for k, i in self.P.items()}
        bs = jnp.stack([th[f"bs{i}"] for i in range(1, 7)])
        om = jnp.stack([th[f"omegas{i}"] for i in range(1, 7)])
        neps = 3.0 * th["epsilon"]
        d = th["delta"]
        eps = jax.random.normal(key, mi["dt"].shape)

        def euler(carry, step):
            S, I, Y, Mn, R1, R2, R3, cnt = carry
            c, dt, e = step
            dpopdt, pop, seas = c[1], c[2], c[3:9]
            beta = jnp.exp(th["beta_trend"] * c[0] + jnp.dot(seas, bs))
            omega = jnp.exp(jnp.dot(seas, om))
            dw = e * jnp.sqrt(dt)
            effI = (I / pop) ** th["alpha"]
            inf = (omega + (beta + th["sigma"] * dw / dt) * effI) * S
            pass0, pass1, pass2, pass3 = (
                th["gamma"] * I,
                neps * R1,
                neps * R2,
                neps * R3,
            )
            disease = th["m"] * I
            new = (
                S + (dpopdt + d * pop - inf - d * S + pass3 + th["rho"] * Y) * dt,
                I + (th["c"] * inf - disease - d * I - pass0) * dt,
                Y + ((1 - th["c"]) * inf - d * Y - th["rho"] * Y) * dt,
                Mn + disease * dt,
                R1 + (pass0 - pass1 - d * R1) * dt,
                R2 + (pass1 - pass2 - d * R2) * dt,
                R3 + (pass2 - pass3 - d * R3) * dt,
            )
            # An OR of comparisons: jnp.any(jnp.stack(new) < 0) made XLA's step kernel 5x slower.
            neg = new[0] < 0
            for v in new[1:]:
                neg = neg | (v < 0)
            return (
                *(jnp.maximum(v, 0.0) for v in new),
                cnt + neg.astype(cnt.dtype),
            ), None

        S, I, Y, _, R1, R2, R3, cnt = x
        out, _ = jax.lax.scan(
            euler,
            (S, I, Y, jnp.zeros_like(S), R1, R2, R3, cnt),
            (mi["cov"], mi["dt"], eps),
        )
        return jnp.stack(out)

    def dmeasure(self, x, mi, theta):
        Mn, cnt = x[3], x[7]
        v = theta[self.P["tau"]] * Mn
        ll = jnp.logaddexp(jax.scipy.stats.norm.logpdf(mi["y"], Mn, v + TOL), LTOL)
        return jnp.where(jnp.isfinite(v) & (cnt <= 0), ll, LTOL)
