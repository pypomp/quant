"""cuthbert: He10 measles as cuthbert.smc.particle_filter functions, run by cuthbert.filter under jit(vmap) over filters.

cuthbert's model is three per-particle functions (cuthbert vmaps them over particles with one
PRNG key each): init_sample(key), propagate_sample(key, x_prev, model_inputs) and
log_potential(x_prev, x, model_inputs). They get no time and no theta, so theta and the unit's
initial population are closed over (the filter is built inside the per-filter function, as
cuthbert's examples do), and each observation's model_inputs carry the case count plus the
Euler grid and covariates of the interval that ends at it (dt, pop, birthrate, term-time and
cohort indicators, nstep), as in the pfjax adapter. cuthbert draws x(t0) with pypomp's rinit and
no weight, and weights only after each propagation, so the filter targets p(y_1..y_T) as pypomp
does.

Samplers (--samplers): jax = exact jax.random.gamma / poisson / binomial, as a JAX user writes the
model (and as the pfjax adapter's default does); pypomp = pypomp.random's inverse-CDF samplers on
per-particle uniforms, as pfjax's --samplers pypomp (needs pypomp in .venv-ssm).
Resampling: cuthbertlib's systematic resampling at every observation (no ESS decorator).
The loglik is the last log_normalizing_constant of the states cuthbert.filter returns.
float32. All nthetas*nreps(*units) filters are one jax.vmap; --chunk C runs them as lax.map over
vmapped chunks of C to bound memory. Runs from .venv-ssm (cuthbert is not installed in .venv-jax).

    python bench_cuthbert.py --J 1000 --nthetas 3 --nreps 10 --device cpu [--panel]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he10 as H


def add_args(p):
    p.add_argument(
        "--chunk",
        type=int,
        default=0,
        help="filters per vmapped chunk (0 = auto ~3M particles on GPU, all at once on CPU; -1 = all at once)",
    )
    p.add_argument("--samplers", choices=["jax", "pypomp"], default="jax")
    p.add_argument(
        "--rng",
        choices=["interval", "step"],
        default="step",
        help="interval = draw a whole interval's randomness at once; step = split the key every Euler step",
    )


args = H.parse_args("cuthbert", add_args)

import math

import cuthbert
import jax
import jax.numpy as jnp
import numpy as np
from cuthbert.smc import particle_filter
from cuthbertlib.resampling import systematic

H.check_device(args, jax.default_backend())

if args.samplers == "pypomp":
    from pypomp.models.measles import _samplers as smp

I = H.P  # parameter index in the kernel order
MU = H.MU
TOL = H.TOL
LOG_TOL = math.log(TOL)
LOG_HALF = math.log(0.5)
PARTICLES_PER_BATCH = 3 * 2**20  # same GPU batch target as pypomp 1.4.0


def _even_batch(size, batch):
    """Largest chunk <= batch (and >= batch/2) with minimal padding, matching pypomp 1.4.0."""
    return min(range((batch + 1) // 2, batch + 1), key=lambda b: (-size % b, -b))


def euler_probs(r0, dt):
    rs = r0 + MU
    scale = (1.0 - jnp.exp(-rs * dt)) / rs
    return r0 * scale, MU * scale


def step_common(th, dt, b, term, coh):
    cohort, amp = th[I["cohort"]], th[I["amplitude"]]
    br = jnp.where(coh, cohort * b / dt + (1 - cohort) * b, (1 - cohort) * b)
    seas = jnp.where(term, 1.0 + amp * 0.2411 / 0.7589, 1 - amp)
    beta = th[I["R0"]] * seas * (1.0 - jnp.exp(-(th[I["gamma"]] + MU) * dt)) / dt
    return br, beta


def finish(x, th, pop, dt, dw, births, x0, x1):
    S, E, Ii, R, W, C = x
    S = S + births - x0[0] - x1[0]
    E = E + x0[0] - x0[1] - x1[1]
    Ii = Ii + x0[1] - x0[2] - x1[2]
    R = pop - S - E - Ii
    W = W + (dw - dt) / th[I["sigmaSE"]]
    C = C + x0[2]
    return jnp.stack([S, E, Ii, R, W, C])


def step_jax(key, x, th, dt, pop, b, term, coh):
    """One Euler step for one particle with exact jax.random samplers."""
    br, beta = step_common(th, dt, b, term, coh)
    S, E, Ii = x[0], x[1], x[2]
    foi = beta * (Ii + th[I["iota"]]) / pop
    s2 = th[I["sigmaSE"]] ** 2
    kg, kp, kb0, kb1 = jax.random.split(key, 4)
    dw = jax.random.gamma(kg, dt / s2) * s2
    births = jax.random.poisson(kp, br * dt).astype(jnp.float32)
    r0 = jnp.stack([foi * dw / dt, th[I["sigma"]], th[I["gamma"]]])
    p0, p1 = euler_probs(r0, dt)
    n = jnp.stack([S, E, Ii])
    x0 = jax.random.binomial(kb0, n, jnp.clip(p0, 0.0, 1.0))
    prem = 1.0 - p0
    x1 = jax.random.binomial(
        kb1, n - x0, jnp.clip(p1 / jnp.where(prem > 0.0, prem, 1.0), 0.0, 1.0)
    )
    return finish(x, th, pop, dt, dw, births, x0, x1)


def step_pypomp(u, x, th, dt, pop, b, term, coh):
    """One Euler step for one particle with pypomp.random's inverse-CDF samplers on pre-drawn uniforms."""
    br, beta = step_common(th, dt, b, term, coh)
    S, E, Ii = x[0:1], x[1:2], x[2:3]  # shape (1,): smp helpers expect a particle axis
    foi = beta * (Ii + th[I["iota"]]) / pop
    s2 = th[I["sigmaSE"]] ** 2
    u_gamma, u = u[: smp.N_GAMMA_UNIFORMS], u[smp.N_GAMMA_UNIFORMS :]
    dw = smp.gamma(u_gamma, dt / s2) * s2
    births = smp.poisson(u[0], br * dt)
    tS0, tS1 = smp.euler_exits(u[1], u[2], S, foi * dw / dt, MU, dt)
    tE0, tE1 = smp.euler_exits(u[3], u[4], E, th[I["sigma"]], MU, dt)
    tI0, tI1 = smp.euler_exits(u[5], u[6], Ii, th[I["gamma"]], MU, dt)
    x0 = jnp.stack([tS0[0], tE0[0], tI0[0]])
    x1 = jnp.stack([tS1[0], tE1[0], tI1[0]])
    return finish(x, th, pop, dt, dw[0], births[0], x0, x1)


step = step_jax if args.samplers == "jax" else step_pypomp
USE_PYPOMP_SAMPLERS = args.samplers == "pypomp"


def rinit(theta, pop0):
    m = pop0 / (theta[I["S_0"]] + theta[I["E_0"]] + theta[I["I_0"]] + theta[I["R_0"]])
    S, E, Ii, R = (jnp.round(m * theta[I[k]]) for k in ("S_0", "E_0", "I_0", "R_0"))
    return jnp.stack([S, E, Ii, R, 0.0 * S, 0.0 * S])


def interval(key, x, mi, theta, max_steps, nstep_fixed):
    """Euler steps over the interval ending at the observation in mi (W, C reset first)."""
    x = x.at[4].set(0.0).at[5].set(0.0)
    n = nstep_fixed if nstep_fixed is not None else mi["nstep"]

    def step_j(r, j, x):
        return step(
            r,
            x,
            theta,
            mi["dt"][j],
            mi["pop"][j],
            mi["br"][j],
            mi["term"][j],
            mi["coh"][j],
        )

    if args.rng == "step":

        def body(j, carry):
            x, key = carry
            key, sub = jax.random.split(key)
            r = (
                jax.random.uniform(sub, (smp.N_GAMMA_UNIFORMS + 7, 1))
                if USE_PYPOMP_SAMPLERS
                else sub
            )
            return step_j(r, j, x), key

        return jax.lax.fori_loop(0, n, body, (x, key))[0]

    if USE_PYPOMP_SAMPLERS:
        rands = jax.random.uniform(key, (max_steps, smp.N_GAMMA_UNIFORMS + 7, 1))
    else:
        rands = jax.random.split(key, max_steps)
    return jax.lax.fori_loop(0, n, lambda j, x: step_j(rands[j], j, x), x)


def _log1mexp(x):
    near_zero = x > LOG_HALF
    a = jnp.log(-jnp.expm1(jnp.where(near_zero, x, -1.0)))
    b = jnp.log1p(-jnp.exp(jnp.where(near_zero, -1.0, x)))
    return jnp.where(near_zero, a, b)


def _log_ndtr_diff(z_hi, z_lo):
    flip = (z_hi + z_lo) > 0.0
    hi = jnp.where(flip, -z_lo, z_hi)
    lo = jnp.where(flip, -z_hi, z_lo)
    log_hi = jax.scipy.special.log_ndtr(hi)
    d = jax.scipy.special.log_ndtr(lo) - log_hi
    ok = d < 0.0
    return jnp.where(ok, log_hi + _log1mexp(jnp.where(ok, d, -1.0)), -jnp.inf)


def dmeas(y, C, th):
    """He10 measurement log-density in log space, matching pypomp 1.4.0's log_ndtr_diff."""
    rho, psi = th[I["rho"]], th[I["psi"]]
    m = rho * C
    v = m * (1.0 - rho + psi**2 * m)
    sd = jnp.sqrt(v) + TOL
    z_hi = (y + 0.5 - m) / sd
    z_lo = (y - 0.5 - m) / sd
    log_lik = jnp.where(
        y > TOL, _log_ndtr_diff(z_hi, z_lo), jax.scipy.special.log_ndtr(z_hi)
    )
    log_lik = jnp.logaddexp(log_lik, LOG_TOL)
    log_lik = jnp.where(C < 0, -jnp.inf, log_lik)
    return jnp.where(jnp.isnan(y), 0.0, log_lik)


inp = H.Inputs(args.panel, args.T)
pad = inp.padded(np.float32)
n, R, U, J = args.nthetas, args.nreps, inp.U, args.J
Y = jnp.asarray(inp.ys, dtype=jnp.float32)  # (U, T)
POP, BR = jnp.asarray(pad["pop"]), jnp.asarray(pad["br"])  # (U, T, M)
shared = {
    "dt": jnp.asarray(pad["dt"]),
    "term": jnp.asarray(pad["term"]),
    "coh": jnp.asarray(pad["coh"]),
    "nstep": jnp.asarray(inp.nstep, dtype=jnp.int32),
}
MAX_STEPS = int(pad["dt"].shape[1])
NSTEP_FIXED = int(inp.nstep[0]) if np.all(inp.nstep == inp.nstep[0]) else None


def pf1(key, theta, u):
    model_inputs = dict(y=Y[u], pop=POP[u], br=BR[u], **shared)
    pop0 = POP[u, 0, 0]  # covariate at Euler step 0, which also feeds rinit
    pf_obj = particle_filter.build_filter(
        init_sample=lambda k: rinit(theta, pop0),
        propagate_sample=lambda k, x, mi: interval(
            k, x, mi, theta, MAX_STEPS, NSTEP_FIXED
        ),
        log_potential=lambda x_prev, x, mi: dmeas(mi["y"], x[5], theta),
        n_filter_particles=J,
        resampling_fn=systematic.resampling,
    )
    init_key, filter_key = jax.random.split(key)
    states = cuthbert.filter(
        pf_obj, model_inputs, pf_obj.init_prepare(key=init_key), key=filter_key
    )
    return states.log_normalizing_constant[-1]


tasks = H.task_list(n, R, U)
N = len(tasks)
thetas = jnp.asarray(
    np.stack([inp.thetas(n)[i, u] for i, r, u in tasks]), dtype=jnp.float32
)
units = jnp.asarray([u for i, r, u in tasks], dtype=jnp.int32)
keys = jax.random.split(jax.random.key(args.seed), N)
if args.chunk > 0:
    C = min(args.chunk, N)
elif args.chunk == 0 and args.device == "gpu":
    target = min(N, max(1, -(-PARTICLES_PER_BATCH // J)))
    C = _even_batch(N, target) if target < N else N
else:
    C = N
nb = -(-N // C)
padn = nb * C - N
if padn:
    thetas = jnp.concatenate([thetas, jnp.repeat(thetas[-1:], padn, 0)])
    units = jnp.concatenate([units, jnp.repeat(units[-1:], padn, 0)])
    keys = jnp.concatenate([keys, jnp.repeat(keys[-1:], padn, 0)])
vpf = jax.vmap(pf1)


@jax.jit
def run_all(keys, thetas, units):
    if nb == 1:
        return vpf(keys, thetas, units)
    xs = (keys.reshape(nb, C), thetas.reshape(nb, C, -1), units.reshape(nb, C))
    return jax.lax.map(lambda a: vpf(*a), xs).reshape(-1)


def run():
    out = np.asarray(jax.block_until_ready(run_all(keys, thetas, units)))[:N]
    return out.reshape(n, R, U)


ll, tm = H.timed_calls(run, args.calls)
cold, warm = tm.pop("cold_s"), tm.pop("warm_s", None)

H.record(
    args,
    "cuthbert" if args.samplers == "jax" else "cuthbert+pypomp_samplers",
    inp,
    ll,
    cold,
    warm,
    **tm,
    samplers=(
        "jax.random.gamma/poisson/binomial (exact)"
        if args.samplers == "jax"
        else "pypomp.random inverse-CDF (binominv/poissoninv/gammainv) on per-particle uniforms"
    ),
    dtype="float32",
    versions=dict(
        H.versions("cuthbert", "cuthbertlib", "jax", "jaxlib"),
        jax_backend=jax.default_backend(),
    ),
    resampling="systematic every observation (cuthbertlib.resampling.systematic)",
    chunk=C,
    rng=args.rng,
    jax_device=str(jax.devices()[0]),
)
