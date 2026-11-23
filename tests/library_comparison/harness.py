"""Shared CLI, workloads, timing and result files for the bench_*.py adapters.

Only the standard library is imported at module level, so parse_args() can set the device
environment before an adapter imports JAX or torch.
"""

import argparse
import importlib
import importlib.metadata as md
import importlib.util
import json
import os
import platform
import socket
import sys
import time
from datetime import UTC, datetime

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
RESULTS = os.path.join(HERE, "results")

# model -> (folder in models/, panel)
MODELS = {
    "dacca": ("dacca", False),
    "measles": ("measles", False),
    "panel_measles": ("measles", True),
    "spx": ("spx", False),
}
# (nthetas, nreps, J): the particle filter benchmark of the paper.
TABLE = {
    "dacca": (36, 36, 5000),
    "measles": (36, 36, 5000),
    "panel_measles": (36, 36, 5000),
    "spx": (36, 24, 1000),
}
# Loglik agreement check, every library on the same small workload.
CHECK = (3, 50, 1000)
QUICK = (2, 2, 100, 5)  # nthetas, nreps, J, T


def parse_args(lib, cpu_only=False, extra=None):
    p = argparse.ArgumentParser(description=f"particle filter benchmark: {lib}")
    p.add_argument("model", choices=list(MODELS))
    p.add_argument(
        "--workload",
        choices=["table", "check", "quick"],
        default="table",
        help="table: the paper's workload (one filter for CPU-only libraries); "
        "check: loglik agreement; quick: smoke test",
    )
    p.add_argument(
        "--device", choices=["cpu", "gpu"], default="cpu" if cpu_only else "gpu"
    )
    p.add_argument(
        "--procs", type=int, default=1, help="worker processes (CPU-only libraries)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--out", help="result file (default results/<model>/<cell>[_<workload>].json)"
    )
    if extra is not None:
        extra(p)
    a = p.parse_args()
    if cpu_only and a.device != "cpu":
        p.error(f"{lib} runs only on CPUs")
    a.T = None
    if a.workload == "table":
        a.nthetas, a.nreps, a.J = TABLE[a.model]
        if cpu_only:
            a.nthetas, a.nreps = 1, 1
    elif a.workload == "check":
        a.nthetas, a.nreps, a.J = CHECK
    else:
        a.nthetas, a.nreps, a.J, a.T = QUICK
    folder, a.panel = MODELS[a.model]
    sys.path.insert(0, os.path.join(HERE, "models", folder))
    if a.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        os.environ["JAX_PLATFORMS"] = "cpu"
    else:
        os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if cpu_only:
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[v] = "1"
    return a


def load_quant_model(subdir):
    """Import quant's tests/<subdir>/model.py, the model the timing tests use."""
    path = os.path.join(TESTS, subdir, "model.py")
    sys.path.insert(0, os.path.join(TESTS, subdir))
    if TESTS not in sys.path:
        sys.path.append(TESTS)
    spec = importlib.util.spec_from_file_location(f"quant_{subdir}_model", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def tasks(args, units):
    """(theta, rep, unit) of every filter, theta-major."""
    return [
        (i, r, u)
        for i in range(args.nthetas)
        for r in range(args.nreps)
        for u in range(units)
    ]


def task_seed(seed, i, r, u):
    """A 31-bit seed per filter (pypfilt's prng_seed must fit in int32)."""
    import numpy as np

    return int(np.random.SeedSequence([seed, i, r, u]).generate_state(1)[0] >> 1)


def timed_calls(run):
    """Time a first and a second call of run(); return the first call's logliks."""
    t0 = time.perf_counter()
    ll = run()
    cold = time.perf_counter() - t0
    t0 = time.perf_counter()
    run()
    warm = time.perf_counter() - t0
    return ll, cold, warm


def run_pool(fn, items, procs):
    """map(fn, items) on a fork pool of procs workers, reused across calls (procs 1: in-process)."""
    if procs <= 1:
        return lambda: [fn(x) for x in items], None
    import multiprocessing as mp

    pool = mp.get_context("fork").Pool(procs)
    return lambda: pool.map(fn, items, chunksize=1), pool


def versions(*pkgs):
    out = {}
    for p in pkgs:
        try:
            dist = md.distribution(p)
        except md.PackageNotFoundError:
            out[p] = None
            continue
        v = dist.version
        url = dist.read_text("direct_url.json")
        commit = json.loads(url).get("vcs_info", {}).get("commit_id") if url else None
        out[p] = f"{v}+{commit[:7]}" if commit else v
    return out


def record(args, cell, lib, ll, cold_s, warm_s, pkgs, **meta):
    """Write one result file. ll: (nthetas, nreps, units) filter logliks, summed over units."""
    import numpy as np

    ll = (
        np.asarray(ll, dtype=np.float64)
        .reshape(args.nthetas, args.nreps, -1)
        .sum(axis=2)
    )
    row = {
        "cell": cell,
        "lib": lib,
        "model": args.model,
        "workload": args.workload,
        "device": args.device,
        "J": args.J,
        "nthetas": args.nthetas,
        "nreps": args.nreps,
        "cold_s": round(cold_s, 4),
        "warm_s": round(warm_s, 4),
        "loglik": [
            [round(float(v), 3) if np.isfinite(v) else None for v in r] for r in ll
        ],
        "versions": versions(*pkgs),
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "when": datetime.now(UTC).isoformat(timespec="seconds"),
        **meta,
    }
    path = args.out or out_path(args.model, cell, args.workload)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(row, f, indent=1)
        f.write("\n")
    print(json.dumps({k: v for k, v in row.items() if k != "loglik"}), flush=True)


def out_path(model, cell, workload):
    if workload == "quick":
        return os.path.join(RESULTS, "quick", model, cell + ".json")
    name = cell if workload == "table" else f"{cell}_{workload}"
    return os.path.join(RESULTS, model, name + ".json")


def jax_filters(pf1, thetas, units, keys, J, gpu):
    """Run pf1(key, theta, unit) for every filter under jit(vmap).

    On a GPU the filters run in lax.map batches of about 3M particles, the batch size pypomp
    1.4.0 uses for its own filters.
    """
    import jax
    import jax.numpy as jnp

    N = thetas.shape[0]
    C = N
    if gpu:
        target = min(N, max(1, -(-3 * 2**20 // J)))
        if target < N:  # largest batch in [target/2, target] with the least padding
            C = min(range((target + 1) // 2, target + 1), key=lambda b: (-N % b, -b))
    nb = -(-N // C)
    pad = nb * C - N
    if pad:
        thetas, units, keys = (
            jnp.concatenate([a, jnp.repeat(a[-1:], pad, 0)])
            for a in (thetas, units, keys)
        )
    vpf = jax.vmap(pf1)

    @jax.jit
    def run_all(keys, thetas, units):
        if nb == 1:
            return vpf(keys, thetas, units)
        xs = (keys.reshape(nb, C), thetas.reshape(nb, C, -1), units.reshape(nb, C))
        return jax.lax.map(lambda a: vpf(*a), xs).reshape(-1)

    def run():
        return jax.block_until_ready(run_all(keys, thetas, units))[:N]

    return run, C
