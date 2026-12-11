"""
He10 model 001b using JAX's approximate Poisson and Gamma samplers
(``method="approximate"``) with pypomp's fast binomial exits (``euler_exits``).

Identical to ``pypomp.models.measles.model_001b`` except that ``dw`` and
``births`` use ``jax.random.gamma(..., method="approximate")`` and
``jax.random.poisson(..., method="approximate")``. Works on both XLA and the
CuTe backend, and in both 32-bit and 64-bit precision.
"""

import jax
import jax.numpy as jnp
from pypomp.core.model_mechanics import vectorized
from pypomp.models.measles import _samplers as smp
from pypomp.models.measles.model_001b import (
    accumvars,
    dmeas,
    from_est,
    param_names,
    rinit,
    rmeas,
    statenames,
    to_est,
)
from pypomp.types import (
    CovarDict,
    ParamDict,
    RNGKey,
    StateDict,
    StepSizeFloat,
    TimeFloat,
)

__all__ = [
    "accumvars",
    "dmeas",
    "from_est",
    "param_names",
    "rinit",
    "rmeas",
    "rproc",
    "statenames",
    "to_est",
]


@vectorized
def rproc(
    X_: StateDict,
    theta_: ParamDict,
    key: RNGKey,
    covars: CovarDict,
    t: TimeFloat,
    dt: StepSizeFloat,
):
    S, E, I, W, C = X_["S"], X_["E"], X_["I"], X_["W"], X_["C"]
    S_arr = jnp.asarray(S)
    J = S_arr.shape[0]
    R0 = theta_["R0"]
    sigma = theta_["sigma"]
    gamma = theta_["gamma"]
    iota = theta_["iota"]
    sigmaSE = theta_["sigmaSE"]
    cohort = theta_["cohort"]
    amplitude = theta_["amplitude"]
    pop = covars["pop"]
    birthrate = covars["birthrate"]
    mu = 0.02

    t_mod = t - jnp.floor(t)
    is_cohort_time = jnp.abs(t_mod - 251.0 / 365.0) < 0.5 * dt
    br = jnp.where(
        is_cohort_time,
        cohort * birthrate / dt + (1 - cohort) * birthrate,
        (1 - cohort) * birthrate,
    )

    # term-time seasonality
    t_days = t_mod * 365.25
    in_term_time = (
        ((t_days >= 7) & (t_days <= 100))
        | ((t_days >= 115) & (t_days <= 199))
        | ((t_days >= 252) & (t_days <= 300))
        | ((t_days >= 308) & (t_days <= 356))
    )
    seas = jnp.where(in_term_time, 1.0 + amplitude * 0.2411 / 0.7589, 1 - amplitude)

    # transmission rate
    beta = R0 * seas * (1.0 - jnp.exp(-(gamma + mu) * dt)) / dt

    # expected force of infection
    foi = beta * (I + iota) / pop

    k_gamma, k_poisson, k_binom = jax.random.split(key, 3)

    # white noise (extrademographic stochasticity) via JAX approximate gamma
    dw = (
        jax.random.gamma(k_gamma, dt / sigmaSE**2, shape=(J,), method="approximate")
        * sigmaSE**2
    )

    # Poisson births via JAX approximate poisson
    births = jax.random.poisson(
        k_poisson, br * dt, shape=(J,), method="approximate"
    ).astype(S_arr.dtype)

    # transitions between classes via pypomp's fast binomial exits
    u = jax.random.uniform(k_binom, (6, J))
    trans_S0, trans_S1 = smp.euler_exits(u[0], u[1], S, foi * dw / dt, mu, dt)
    trans_E0, trans_E1 = smp.euler_exits(u[2], u[3], E, sigma, mu, dt)
    trans_I0, trans_I1 = smp.euler_exits(u[4], u[5], I, gamma, mu, dt)

    S = S + births - trans_S0 - trans_S1
    E = E + trans_S0 - trans_E0 - trans_E1
    I = I + trans_E0 - trans_I0 - trans_I1
    R = pop - S - E - I
    W = W + (dw - dt) / sigmaSE
    C = C + trans_I0
    return {"S": S, "E": E, "I": I, "R": R, "W": W, "C": C}
