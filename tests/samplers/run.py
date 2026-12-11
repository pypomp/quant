"""Speed and accuracy of pypomp.random's samplers, for each sampler method,
against jax.random (method='exact' and method='approximate') and scipy.

PART=speed times each sampler over a range of draw counts N with XLA (the gpu
and cpu jobs); PART=speed_cute times the loop-free samplers inside a CuTe rproc
kernel. PART=accuracy computes the exact inverse-CDF W1 and TVD of every
approximate method, and density / quantile panels at a few parameter values.
Each job writes its own JSON into results/, so the jobs can run concurrently.
"""

# --- SLURM CONFIG ---
# importance: high
# description: "Speed and accuracy of pypomp.random sampler methods vs jax.random / scipy.stats"
# tags: [samplers, performance, accuracy, gpu, cpu]
# jobs:
#   gpu:
#     sbatch_args:
#       job-name: "pypomp sampler speed (gpu)"
#       partition: gpu-rtx6000
#       gpus: "rtx_pro_6000_blackwell:1"
#       cpus-per-gpu: 1
#       mem: 32GB
#       time: "00:40:00"
#       output: "results/logs/slurm-gpu-%j.out"
#     env:
#       PART: "speed"
#   gpu_cute:
#     sbatch_args:
#       job-name: "pypomp sampler speed (gpu, cute)"
#       partition: gpu-rtx6000
#       gpus: "rtx_pro_6000_blackwell:1"
#       cpus-per-gpu: 1
#       mem: 32GB
#       time: "00:40:00"
#       output: "results/logs/slurm-gpu-cute-%j.out"
#     env:
#       PART: "speed_cute"
#       BACKEND: "cute"
#       CUTE_RNG: "philox"
#   cpu:
#     sbatch_args:
#       job-name: "pypomp sampler speed (cpu)"
#       partition: standard
#       cpus-per-task: 1
#       mem: 16GB
#       time: "00:15:00"
#       output: "results/logs/slurm-cpu-%j.out"
#     env:
#       PART: "speed"
#       USE_CPU: "true"
#   accuracy:
#     sbatch_args:
#       job-name: "pypomp sampler accuracy"
#       partition: standard
#       cpus-per-task: 1
#       mem: 16GB
#       time: "00:20:00"
#       output: "results/logs/slurm-accuracy-%j.out"
#     env:
#       PART: "accuracy"
#       USE_CPU: "true"
#
# run_levels:
#   1:
#     sbatch_args: { time: "00:10:00" }
#   4:
#     sbatch_args: { time: "01:30:00" }
# --- END SLURM CONFIG ---

import functools
import json
import os
import sys
import time

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

USE_CPU = os.environ.get("USE_CPU", "false").lower() == "true"
if USE_CPU:
    os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax._src.random as _jax_random
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pypomp as pp
import pypomp.random as ppr
from pypomp.random.gamma import (
    _log_lambda_rational,
    _log_rational_quantile,
    _temme_eta,
)
from scipy import special, stats
from utils import run_metadata

RUN_LEVEL = int(os.environ.get("RUN_LEVEL", "1"))
PART = os.environ.get("PART", "speed")
PLATFORM = "cpu" if USE_CPU else "gpu"
CUTE_RNG = os.environ.get("CUTE_RNG", "philox").lower()
CUTE_STEPS = 20
L = RUN_LEVEL - 1

N_GRID = {
    "gpu": (
        [10**3, 10**4],
        [10**k for k in range(3, 7)],
        [10**k for k in range(3, 8)],
        [10**k for k in range(3, 9)],
    )[L],
    "cpu": (
        [10**3, 10**4],
        [10**k for k in range(3, 6)],
        [10**k for k in range(3, 6)],
        [10**k for k in range(3, 7)],
    )[L],
}[PLATFORM]
WORK = (10**5, 10**6, 10**7, 10**7)[L]
N_ACC = (10**4, 10**5, 10**6, 10**6)[L]
GRID_POINTS = (5, 30, 30, 30)[L]
GAMMA_QUAD_M = (512, 2048, 4096, 4096)[L]
QQ_PROBS = np.concatenate(
    [[1e-6, 1e-5, 1e-4], np.linspace(0.001, 0.999, 500), [1 - 1e-4, 1 - 1e-5, 1 - 1e-6]]
)

os.makedirs("results", exist_ok=True)
print("JAX devices:", jax.devices(), flush=True)
print(f"PART={PART} PLATFORM={PLATFORM} RUN_LEVEL={RUN_LEVEL}", flush=True)


def fill(n, values):
    return np.resize(np.asarray(values), n)


def mesh(a, b):
    ga, gb = np.meshgrid(a, b, indexing="ij")
    return ga.ravel(), gb.ravel()


def const(*vals_dtypes):
    return lambda n: tuple(fill(n, [v]).astype(dt) for v, dt in vals_dtypes)


f32, i32 = np.float32, np.int32

POIS_MIX = [0.01, 3.99, 4.01, 9.99, 10.01, 20.0, 50.0, 100.0]
BIN_MIX = mesh(
    [10, 40, 100, 250],
    [0.0079, 0.0081, 0.039, 0.041, 0.099, 0.101, 0.499, 0.501, 0.99],
)
GAMMA_MIX = [0.1, 0.5, 0.99, 1.01, 2.0, 10.0, 50.0, 100.0]
NB_MIX = mesh([1.0, 10.0, 100.0], [0.1, 0.4998, 0.5003, 0.7138, 0.7148, 0.9])

# dist -> sampler label -> fn(key, *args)
SAMPLERS = {
    "poisson": {
        "pypomp rational": functools.partial(ppr.fast_poisson, method="rational"),
        "pypomp giles": functools.partial(ppr.fast_poisson, method="giles"),
        "jax exact": functools.partial(jax.random.poisson, method="exact"),
        "jax approx": functools.partial(jax.random.poisson, method="approximate"),
    },
    "binomial": {
        "pypomp rational": functools.partial(ppr.fast_binomial, method="rational"),
        "pypomp normal": functools.partial(ppr.fast_binomial, method="normal"),
        "jax exact": jax.random.binomial,
    },
    "gamma": {
        "pypomp rational": functools.partial(ppr.fast_gamma, method="rational"),
        "pypomp temme": functools.partial(ppr.fast_gamma, method="temme"),
        "jax exact": functools.partial(jax.random.gamma, method="exact"),
        "jax approx": functools.partial(jax.random.gamma, method="approximate"),
    },
    "nbinomial": {
        "pypomp": lambda k, size, p: ppr.fast_nbinomial(k, size, p=p),
    },
}

# dist -> regime label -> args(n). "mixed" is the headline regime; the others
# sit either side of a switch point.
REGIMES = {
    "poisson": {
        "mixed": lambda n: (fill(n, POIS_MIX).astype(f32),),
        "lambda=0.01": const((0.01, f32)),
        "lambda=3.99 (below pypomp switch)": const((3.99, f32)),
        "lambda=4.01 (above pypomp switch)": const((4.01, f32)),
        "lambda=9.99 (below JAX switch)": const((9.99, f32)),
        "lambda=10.01 (above JAX switch)": const((10.01, f32)),
        "lambda=100": const((100.0, f32)),
    },
    "binomial": {
        "mixed": lambda n: (
            fill(n, BIN_MIX[0]).astype(i32),
            fill(n, BIN_MIX[1]).astype(f32),
        ),
        **{
            f"n=100, p={p} ({where})": const((100, i32), (p, f32))
            for p, where in [
                (0.0079, "below rational switch"),
                (0.0081, "above rational switch"),
                (0.039, "below normal switch"),
                (0.041, "above normal switch"),
                (0.099, "below JAX switch"),
                (0.101, "above JAX switch"),
                (0.499, "below flip"),
                (0.501, "above flip"),
            ]
        },
    },
    "gamma": {
        "mixed": lambda n: (fill(n, GAMMA_MIX).astype(f32),),
        "alpha=0.99 (below JAX switch)": const((0.99, f32)),
        "alpha=1.01 (above JAX switch)": const((1.01, f32)),
    },
    "nbinomial": {
        "mixed": lambda n: (
            fill(n, NB_MIX[0]).astype(f32),
            fill(n, NB_MIX[1]).astype(f32),
        ),
        **{
            f"size=10, mu={mu:g}": const((10.0, f32), (10.0 / (10.0 + mu), f32))
            for mu in [3.99, 4.01, 9.99, 10.01]
        },
    },
}
if PLATFORM == "cpu":
    REGIMES = {d: {"mixed": r["mixed"]} for d, r in REGIMES.items()}


MIN_SECONDS = 0.1
MAX_REPS = 20000


def timed_best(build, initial):
    """Seconds per rep, raising the rep count until one call lasts MIN_SECONDS
    so launch/sync overhead is negligible; best of three calls."""

    def run(call):
        t0 = time.perf_counter()
        call()
        return time.perf_counter() - t0

    reps = initial
    call = build(reps)
    elapsed = run(call)
    if elapsed < MIN_SECONDS and reps < MAX_REPS:
        reps = int(min(MAX_REPS, np.ceil(reps * 1.2 * MIN_SECONDS / elapsed)))
        call = build(reps)
        elapsed = run(call)
    best = min([elapsed] + [run(call) for _ in range(2 if elapsed < 1.0 else 0)])
    return best / reps, reps


def time_sampler(fn, key, args, n):
    def scanned(keys, *a):
        def body(c, k):
            return c + jnp.sum(fn(k, *a).astype(jnp.float32)), None

        return jax.lax.scan(body, jnp.float32(0.0), keys)[0]

    args = [jax.device_put(a) for a in args]

    def build(reps):
        keys = jax.random.split(key, reps)
        compiled = jax.jit(scanned).lower(keys, *args).compile()
        compiled(keys, *args).block_until_ready()
        return lambda: compiled(keys, *args).block_until_ready()

    return timed_best(build, int(np.clip(WORK // n, 10, 1000)))


CUTE_INIT = {
    "poisson": ([5.0], False),
    "binomial": ([100.0, 0.3], True),
    "gamma": ([2.0], False),
    "nbinomial": ([10.0, 0.5], False),
}


def build_cute_sampler(dist, fn):
    """A one-state rproc that adds one draw per Euler step, compiled to CuTe."""
    init_params, int_first = CUTE_INIT[dist]
    nparams = len(init_params)
    statenames = ["acc"] + [f"p{i}" for i in range(nparams)]

    def rinit(theta_, key, covars, t0):
        return {
            "acc": jnp.float32(0.0),
            **{f"p{i}": jnp.float32(v) for i, v in enumerate(init_params)},
        }

    def rproc(X_, theta_, key, covars, t, dt):
        params = [jnp.asarray(X_[f"p{i}"], jnp.float32) for i in range(nparams)]
        if int_first:
            params[0] = params[0].astype(jnp.int32)
        out = {s: X_[s] for s in statenames}
        out["acc"] = X_["acc"] + fn(key, *params).astype(jnp.float32)
        return out

    model = pp.Pomp(
        ys=pd.DataFrame({"y": [0.0]}, index=[1.0]),
        theta=pp.PompParameters({"dummy": 1.0}),
        statenames=statenames,
        rinit=rinit,
        rproc=rproc,
        dmeas=lambda Y_, X_, theta_, covars, t: jnp.float32(0.0),
        t0=0.0,
        nstep=CUTE_STEPS,
    )
    model.set_backend("cute", rng=CUTE_RNG, check=True)
    struct = model.to_struct()
    report = str(model.backend_report())
    if struct.backend is None:
        raise RuntimeError(f"CuTe backend failed for {dist}:\n{report}")
    theta = jnp.array([1.0], dtype=jnp.float32)
    dts = jnp.asarray(model._dt_array_extended, dtype=jnp.float32)
    return struct.backend.pf.rproc, theta, dts, report


def time_sampler_cute(rproc_kernel, theta, dts, key, args, n):
    x0 = jax.device_put(
        jnp.column_stack(
            [jnp.zeros(n, dtype=jnp.float32)]
            + [jnp.asarray(a, dtype=jnp.float32) for a in args]
        )
    )
    t0, t_idx = jnp.float32(0.0), jnp.int32(0)

    def scanned(keys, x_init):
        def body(x, k):
            x_next, _ = rproc_kernel(
                x, theta, k, None, dts, t0, t_idx, CUTE_STEPS, None, False
            )
            return x_next, None

        return jax.lax.scan(body, x_init, keys)[0]

    def build(n_calls):
        keys = jax.random.split(key, n_calls)
        compiled = jax.jit(scanned).lower(keys, x0).compile()
        compiled(keys, x0).block_until_ready()
        return lambda: compiled(keys, x0).block_until_ready()

    per_call, n_calls = timed_best(
        build, int(np.clip(WORK // (n * CUTE_STEPS), 1, 200))
    )
    return per_call / CUTE_STEPS, n_calls * CUTE_STEPS


def speed_row(dist, regime, n, sampler, t, reps):
    print(
        f"{dist:10s} {regime:36s} N={n:>10d} {sampler:16s} {t * 1e3:10.4f} ms",
        flush=True,
    )
    return {
        "dist": dist,
        "regime": regime,
        "n": n,
        "sampler": sampler,
        "reps": reps,
        "seconds": t,
    }


def speed():
    key = jax.random.key(42)
    rows = []
    for dist, regimes in REGIMES.items():
        for regime, make_args in regimes.items():
            for n in N_GRID:
                args = make_args(n)
                for sampler, fn in SAMPLERS[dist].items():
                    key, sub = jax.random.split(key)
                    t, reps = time_sampler(fn, sub, args, n)
                    rows.append(speed_row(dist, regime, n, sampler, t, reps))
    return rows


def speed_cute():
    """jax.random's exact samplers use rejection loops that CuTe cannot compile."""
    key = jax.random.key(42)
    rows, reports, failures = [], {}, {}
    for dist, regimes in REGIMES.items():
        for sampler, fn in SAMPLERS[dist].items():
            if sampler == "jax exact":
                continue
            try:
                kernel, theta, dts, report = build_cute_sampler(dist, fn)
            except Exception as e:  # noqa: BLE001
                failures[f"{dist}:{sampler}"] = repr(e)
                print(f"CuTe build FAILED for {dist}:{sampler}: {e!r}", flush=True)
                continue
            reports[f"{dist}:{sampler}"] = report
            for regime, make_args in regimes.items():
                for n in N_GRID:
                    key, sub = jax.random.split(key)
                    t, reps = time_sampler_cute(
                        kernel, theta, dts, sub, make_args(n), n
                    )
                    rows.append(speed_row(dist, regime, n, sampler, t, reps))
    return rows, reports, failures


# Quantile functions u -> x of jax.random's approximate samplers, from its
# private helpers: jax.random exposes no uniform-driven form.
_poisson_from_normal = jax.jit(_jax_random.poisson.__globals__["_poisson_from_normal"])
_CHI2_COEF = np.asarray(
    _jax_random.gamma.__globals__["_CHI2_QUANTILE_COEF"], dtype=np.float32
)
JAX_GAMMA_BOOSTS = int(_jax_random.gamma.__globals__["_LOGGAMMA_NUM_BOOSTS"])
PP_GAMMA_BOOSTS = 3
# Exact quantile of a float32 uniform: the best any float32-driven sampler can do.
FLOOR = "exact (float32 u)"


def _u32(u):
    """Round to float32, as the samplers see their uniforms and parameters in
    float32; the exact reference must describe the same rounded parameters."""
    return np.asarray(u, np.float32).astype(np.float64)


def _norm32(u):
    """Standard normal from u as jax.random.normal makes it, which pypomp's
    fast_gamma and jax.random's approximate samplers all use: float32
    sqrt(2) * erf_inv(2u - 1)."""
    u_sym = jnp.asarray((_u32(u) - 0.5) * 2.0, dtype=jnp.float32)
    return jnp.float32(np.sqrt(2.0)) * jax.lax.erf_inv(u_sym)


def jax_gamma_base_inv(u, a):
    a_f = jnp.asarray(a, dtype=jnp.float32)
    inv_nu = 1.0 / (2.0 * a_f)
    t = _norm32(u) * jax.lax.rsqrt(2.0 * a_f)
    poly = _CHI2_COEF[-1, 0] + inv_nu * (_CHI2_COEF[-1, 1] + inv_nu * _CHI2_COEF[-1, 2])
    for row in reversed(_CHI2_COEF[:-1]):
        poly = poly * t + (row[0] + inv_nu * (row[1] + inv_nu * row[2]))
    poly = jnp.maximum(poly, jnp.finfo(jnp.float32).tiny)
    return jnp.exp(jnp.log(a_f) + 3.0 * jnp.log(poly))


def pp_gamma_rational_base_inv(u, a):
    a_f = jnp.asarray(a, dtype=jnp.float32)
    return a_f * jnp.exp(_log_rational_quantile(_norm32(u), a_f, jnp.float32))


def pp_gamma_temme_base_inv(u, a):
    a_f = jnp.asarray(a, dtype=jnp.float32)
    return a_f * jnp.exp(_log_lambda_rational(_temme_eta(_norm32(u), a_f, jnp.float32)))


def discrete_w1_tvd(q_fn, ks, exact_cdf, exact_pmf):
    """Exact W1 (= L1 inverse-CDF error) and TVD of a monotone discrete
    quantile function q_fn(u), from its CDF at ks found by bisection. ks may be
    a window [k_min, k_max]; ks[0] then stands for P(X <= k_min)."""
    lo = np.zeros_like(ks, dtype=np.float64)
    hi = np.ones_like(ks, dtype=np.float64)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        le = np.asarray(q_fn(mid)) <= ks
        lo = np.where(le, mid, lo)
        hi = np.where(le, hi, mid)
    F = np.clip(0.5 * (lo + hi), 0.0, 1.0)
    tail_diff = abs(max(0.0, 1.0 - F[-1]) - max(0.0, 1.0 - exact_cdf[-1]))
    if ks[0] > 0:
        head_diff = abs(F[0] - exact_cdf[0])
        pmf_diff = np.sum(np.abs(np.diff(F) - exact_pmf[1:]))
    else:
        head_diff = 0.0
        pmf_diff = np.sum(np.abs(np.diff(np.concatenate([[0.0], F])) - exact_pmf))
    w1 = float(np.sum(np.abs(F - exact_cdf)))
    return w1, float(0.5 * (head_diff + pmf_diff + tail_diff))


def gamma_boosted_w1(q_base_fn, alpha, n_boost, u_grid, x_grid):
    """Exact W1 of a Stuart-boosted Gamma(alpha, 1) sampler whose base draw at
    shape alpha + n_boost has quantile function q_base_fn, by quadrature."""
    q_ap = np.maximum(np.asarray(q_base_fn(u_grid, alpha + n_boost), np.float64), 1e-38)
    q_ex = np.maximum(stats.gamma.ppf(u_grid, alpha + n_boost), 1e-38)
    diffs = np.empty_like(x_grid)
    for i in range(0, x_grid.size, 64):
        xc = x_grid[i : i + 64, None]
        diffs[i : i + 64] = np.mean(
            special.betainc(alpha, n_boost, np.minimum(1.0, xc / q_ap))
            - special.betainc(alpha, n_boost, np.minimum(1.0, xc / q_ex)),
            axis=1,
        )
    return float(np.trapezoid(np.abs(diffs), x_grid))


def deterministic():
    out = {}

    lams = np.geomspace(0.1, 10_000.0, GRID_POINTS)
    if GRID_POINTS >= 10:
        lams = np.sort(np.unique(np.append(lams, [3.99, 4.01, 9.99, 10.01, 1000.0])))
    lams = _u32(lams)
    windows = [
        (
            max(0, int(stats.poisson.ppf(1e-12, lam)) - 5),
            int(stats.poisson.isf(1e-12, lam)) + 5,
        )
        for lam in lams
    ]
    k_pad = max(hi - lo + 1 for lo, hi in windows) + 4

    def padded(f, pad):
        return lambda u: f(np.pad(u, (0, pad), constant_values=0.5))[: u.size]

    rows = []
    for lam, (k_min, k_max) in zip(lams, windows):
        lam = float(lam)
        ks = np.arange(k_min, k_max + 1)
        ecdf, epmf = stats.poisson.cdf(ks, lam), stats.poisson.pmf(ks, lam)
        q_fns = {
            f"pypomp {m}": (
                lambda u, m=m, lam=lam: ppr.poissoninv(
                    jnp.asarray(u, jnp.float32), jnp.float32(lam), method=m
                )
            )
            for m in ("rational", "giles")
        }
        q_fns["jax approx"] = lambda u, lam=lam: _poisson_from_normal(
            _norm32(u), jnp.float32(lam)
        )
        q_fns[FLOOR] = lambda u, lam=lam: stats.poisson.ppf(_u32(u), lam)
        for method, q in q_fns.items():
            w1, tvd = discrete_w1_tvd(padded(q, k_pad - ks.size), ks, ecdf, epmf)
            rows.append(
                {
                    "value": lam,
                    "sd": np.sqrt(lam),
                    "method": method,
                    "w1": w1,
                    "tvd": tvd,
                }
            )
    out["poisson"] = {"param": "lambda", "fixed": {}, "rows": rows}
    print("deterministic poisson done", flush=True)

    n_bin = 100
    ks = np.arange(0, n_bin + 1)
    ps = np.linspace(0.01, 0.99, GRID_POINTS)
    if GRID_POINTS >= 10:
        ps = np.sort(np.unique(np.append(ps, [0.0079, 0.0081, 0.039, 0.041])))
    ps = _u32(ps)
    rows = []
    for p in ps:
        p = float(p)
        ecdf, epmf = stats.binom.cdf(ks, n_bin, p), stats.binom.pmf(ks, n_bin, p)
        q_fns = {
            f"pypomp {m}": (
                lambda u, m=m, p=p: ppr.binominv(
                    jnp.asarray(u, jnp.float32),
                    jnp.int32(n_bin),
                    jnp.float32(p),
                    method=m,
                )
            )
            for m in ("rational", "normal")
        }
        q_fns[FLOOR] = lambda u, p=p: stats.binom.ppf(_u32(u), n_bin, p)
        for method, q in q_fns.items():
            w1, tvd = discrete_w1_tvd(q, ks, ecdf, epmf)
            rows.append(
                {
                    "value": p,
                    "sd": np.sqrt(n_bin * p * (1 - p)),
                    "method": method,
                    "w1": w1,
                    "tvd": tvd,
                }
            )
    out["binomial"] = {"param": "p", "fixed": {"n": n_bin}, "rows": rows}
    print("deterministic binomial done", flush=True)

    u_grid = (np.arange(GAMMA_QUAD_M) + 0.5) / GAMMA_QUAD_M
    p_x = np.unique(
        np.concatenate(
            [
                np.geomspace(1e-10, 1e-3, 100),
                np.linspace(1e-3, 1.0 - 1e-3, 400),
                1.0 - np.geomspace(1e-3, 1e-10, 100),
            ]
        )
    )
    gamma_methods = {
        "pypomp rational": (pp_gamma_rational_base_inv, PP_GAMMA_BOOSTS),
        "pypomp temme": (pp_gamma_temme_base_inv, PP_GAMMA_BOOSTS),
        "jax approx": (jax_gamma_base_inv, JAX_GAMMA_BOOSTS),
    }
    rows = []
    for alpha in _u32(np.geomspace(0.1, 100.0, GRID_POINTS)):
        alpha = float(alpha)
        x_grid = stats.gamma.ppf(p_x, alpha)
        for method, (q, boosts) in gamma_methods.items():
            w1 = gamma_boosted_w1(q, alpha, boosts, u_grid, x_grid)
            rows.append(
                {"value": alpha, "sd": np.sqrt(alpha), "method": method, "w1": w1}
            )
    out["gamma"] = {
        "param": "alpha",
        "fixed": {},
        "quad_m": GAMMA_QUAD_M,
        "boosts": {"pypomp": PP_GAMMA_BOOSTS, "jax approx": JAX_GAMMA_BOOSTS},
        "rows": rows,
    }
    print("deterministic gamma done", flush=True)
    return out


def round_list(x, sig=6):
    return [float(f"{v:.{sig}g}") for v in np.asarray(x, dtype=float)]


def discrete_panel(label, draws, dist):
    """Empirical pmf and quantiles of each method's draws, with the exact
    scipy pmf and quantiles as reference."""
    draws = {m: np.asarray(d).astype(np.int64) for m, d in draws.items()}
    lo = min(int(dist.ppf(1e-7)), *(int(d.min()) for d in draws.values()))
    hi = max(int(dist.isf(1e-7)), *(int(d.max()) for d in draws.values()))
    x = np.arange(lo, hi + 1)
    return {
        "label": label,
        "x": x.tolist(),
        "sd": float(dist.std()),
        "ref": round_list(dist.pmf(x)),
        "ref_q": round_list(dist.ppf(QQ_PROBS)),
        "methods": {
            m: {
                "density": round_list(np.bincount(d - lo, minlength=x.size) / d.size),
                "q": round_list(np.quantile(d, QQ_PROBS, method="inverted_cdf")),
            }
            for m, d in draws.items()
        },
    }


def continuous_panel(label, draws, dist, log10):
    draws = {m: np.asarray(d, dtype=float) for m, d in draws.items()}
    tr = (lambda v: np.log10(v[v > 0])) if log10 else (lambda v: v)
    lo_x, hi_x = max(dist.ppf(1e-5), 1e-38), dist.isf(1e-4)
    edges = np.linspace(
        *((np.log10(lo_x), np.log10(hi_x)) if log10 else (lo_x, hi_x)), 101
    )
    cdf = dist.cdf(10.0**edges if log10 else edges)
    return {
        "label": label,
        "log10": log10,
        "edges": round_list(edges),
        "sd": float(dist.std()),
        "ref": round_list(np.diff(cdf) / np.diff(edges)),
        "ref_q": round_list(dist.ppf(QQ_PROBS)),
        "methods": {
            m: {
                "density": round_list(
                    np.histogram(tr(d), edges)[0] / d.size / np.diff(edges)
                ),
                "q": round_list(np.quantile(d, QQ_PROBS)),
            }
            for m, d in draws.items()
        },
    }


ACC_SAMPLERS = {
    d: {m: f for m, f in s.items() if m != "jax exact"} for d, s in SAMPLERS.items()
}


def panels(key):
    def draws(dist, *args):
        nonlocal key
        out = {}
        for m, fn in ACC_SAMPLERS[dist].items():
            key, sub = jax.random.split(key)
            out[m] = fn(sub, *args)
        return out

    full = lambda v, dt=jnp.float32: jnp.full((N_ACC,), v, dtype=dt)
    out = {d: [] for d in ACC_SAMPLERS}
    for lam in [0.5, 4.01, 20.0, 1000.0]:
        out["poisson"].append(
            discrete_panel(
                f"λ = {lam:g}", draws("poisson", full(lam)), stats.poisson(lam)
            )
        )
    for n, p in [(20, 0.5), (100, 0.0081), (100, 0.041), (2000, 0.01)]:
        out["binomial"].append(
            discrete_panel(
                f"n = {n}, p = {p:g}",
                draws("binomial", full(n, jnp.int32), full(p)),
                stats.binom(n, p),
            )
        )
    for alpha in [0.01, 0.5, 2.0, 50.0]:
        out["gamma"].append(
            continuous_panel(
                f"α = {alpha:g}",
                draws("gamma", full(alpha)),
                stats.gamma(alpha),
                alpha < 0.1,
            )
        )
    for size, p in [(1.0, 0.1), (5.0, 0.5), (20.0, 0.9), (100.0, 0.5)]:
        out["nbinomial"].append(
            discrete_panel(
                f"size = {size:g}, p = {p:g}",
                draws("nbinomial", full(size), full(p)),
                stats.nbinom(size, p),
            )
        )
    print("panels done", flush=True)
    return out


t_start = time.time()
config = {"RUN_LEVEL": RUN_LEVEL, "PART": PART}
if PART == "speed":
    config.update(N_GRID=N_GRID, WORK=WORK)
    result = {"rows": speed()}
    path = f"results/speed_{PLATFORM}_rl{RUN_LEVEL}.json"
elif PART == "speed_cute":
    config.update(N_GRID=N_GRID, WORK=WORK, CUTE_STEPS=CUTE_STEPS, CUTE_RNG=CUTE_RNG)
    rows, reports, failures = speed_cute()
    result = {"rows": rows, "cute_reports": reports, "cute_failures": failures}
    path = f"results/speed_{PLATFORM}_cute_rl{RUN_LEVEL}.json"
elif PART == "accuracy":
    config.update(N_ACC=N_ACC, GRID_POINTS=GRID_POINTS, GAMMA_QUAD_M=GAMMA_QUAD_M)
    result = {
        "deterministic": deterministic(),
        "panels": panels(jax.random.key(200)),
        "qq_probs": QQ_PROBS.tolist(),
    }
    path = f"results/accuracy_rl{RUN_LEVEL}.json"
else:
    raise ValueError(f"unknown PART={PART!r}")

meta = run_metadata(config)
meta["platform"] = f"{PLATFORM}_cute" if PART == "speed_cute" else PLATFORM
meta["elapsed_s"] = round(time.time() - t_start, 1)
with open(path, "w") as f:
    json.dump(dict(meta=meta, **result), f)
print(f"wrote {path} in {meta['elapsed_s']} s", flush=True)
