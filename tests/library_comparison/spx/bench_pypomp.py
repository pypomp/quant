"""pypomp: pypomp.models.spx() through pypomp.functional.pfilter (float32, systematic, thresh=0).

layout api (default, alias 'nested'): calls pypomp.functional.pfilter directly with
    thetas (nthetas, d) and keys (nthetas, nreps), using pypomp's own batching heuristic
    (auto-batching up to ~3M particles on GPU, reps_batch_size=1 on CPU) without an outer
    jax.jit that would disable _run_reps's batching logic.
layout flat: thetas repeated to (nthetas*nreps, d), keys (nthetas*nreps, 1), wrapped in
    jax.jit so every filter runs in a single vmap.

usage: python bench_pypomp.py --J 1000 --nthetas 36 --nreps 24 --device gpu [--layout flat]
"""

import os

import spx_common as C


def _extra(p):
    p.add_argument("--layout", choices=["nested", "api", "flat"], default="nested")


args = C.parse_args("pypomp", extra=_extra)

import jax
import jax.numpy as jnp
import numpy as np
import pypomp as pp
import pypomp.functional as F

C.check_jax_device(args, jax)
inp = C.load_inputs(args.T, args.nthetas, args.theta_set)
full = C.load_inputs()
T = len(inp["ys"])

BACKEND, CUTE_RNG = (
    os.environ.get("PFB_BACKEND", "xla"),
    os.environ.get("PFB_CUTE_RNG", "philox"),
)
obj = pp.models.spx()
obj.set_backend(BACKEND, rng=CUTE_RNG)
struct = obj.to_struct()
# The struct must be exactly what the other libraries read from inputs.npz.
assert list(struct.param_names) == list(full["param_names"])
assert np.array_equal(np.asarray(struct.ys)[:, 0], full["ys"])
assert np.array_equal(np.asarray(struct.covars_extended)[:, 0], full["covars_extended"])
assert np.array_equal(np.asarray(struct.dt_array_extended), full["dt_array_extended"])
assert np.array_equal(np.asarray(struct.nstep_array), full["nstep_array"])
struct = struct._replace(
    ys=struct.ys[:T],
    times=struct.times[:T],
    dt_array_extended=struct.dt_array_extended[:T],
    nstep_array=struct.nstep_array[:T],
    covars_extended=struct.covars_extended[: T + 1],
)

J, nth, nrep = args.J, args.nthetas, args.nreps
thetas = jnp.asarray(inp["thetas"], dtype=jnp.float32)
keys = jax.random.split(jax.random.key(args.seed), nth * nrep)

if args.layout in ("nested", "api"):
    th_in, keys_in = thetas, keys.reshape(nth, nrep)
    # Call F.pfilter directly (it is jitted internally): wrapping in an outer jax.jit would
    # trigger _is_traced() and bypass pypomp's GPU/CPU batching heuristic.
    pf = lambda th, k: F.pfilter(struct, th, J, k)["logLik"]
else:
    th_in, keys_in = jnp.repeat(thetas, nrep, axis=0), keys.reshape(nth * nrep, 1)
    pf = jax.jit(lambda th, k: F.pfilter(struct, th, J, k)["logLik"])


def run():
    return np.asarray(jax.block_until_ready(pf(th_in, keys_in))).reshape(nth, nrep)


cold, ll = C.timed(run)
warm, ll2 = C.timed(run)
assert np.array_equal(ll, ll2, equal_nan=True)
C.record(
    args,
    "pypomp",
    T,
    cold,
    warm,
    ll,
    C.versions("pypomp", "jax", "jaxlib"),
    variant=f"functional/{args.layout}",
    dtype="float32",
    resampler="systematic",
    jax_device=str(jax.devices()[0]),
    backend=BACKEND,
    cute_rng=None if BACKEND == "xla" else CUTE_RNG,
    backend_report=str(obj.backend_report()),
)
