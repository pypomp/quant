import jax
import jax.numpy as jnp


class Model:
    """theta = (mu, kappa, theta, xi, rho, V_0); x = (V, S)."""

    def __init__(self, data, args):
        self.meta = {}
        self.ys = jnp.asarray(data.ys, dtype=jnp.float32)
        self.y_prev = jnp.asarray(data.y_prev, dtype=jnp.float32)
        self.S0, self.VF = data.S0, data.V_floor

    def inputs(self, u):
        return {"y": self.ys[u], "y_prev": self.y_prev}

    def rinit(self, theta, mi0):
        return jnp.stack([theta[5], jnp.asarray(self.S0, theta.dtype)])

    def rprocess(self, key, x, mi, theta):
        mu, kappa, th, xi, rho = theta[0], theta[1], theta[2], theta[3], theta[4]
        V, S = x[0], x[1]
        dZ = jax.random.normal(key)
        dWs = (mi["y_prev"] - mu + 0.5 * V) / jnp.sqrt(V)
        dWv = rho * dWs + jnp.sqrt(1 - rho**2) * dZ
        S = S + S * (mu + jnp.sqrt(jnp.maximum(V, self.VF)) * dWs)
        V = V + kappa * (th - V) + xi * jnp.sqrt(V) * dWv
        return jnp.stack([jnp.maximum(V, self.VF), S])

    def dmeasure(self, x, mi, theta):
        V = x[0]
        return jax.scipy.stats.norm.logpdf(mi["y"], theta[0] - 0.5 * V, jnp.sqrt(V))
