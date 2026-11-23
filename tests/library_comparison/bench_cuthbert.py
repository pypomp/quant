"""cuthbert: the model as cuthbert.smc.particle_filter functions, run by cuthbert.filter under
jit(vmap) over filters. float32, cuthbertlib's systematic resampling at every observation.

The model functions see neither theta nor time, so the filter is built inside a function of
theta (as cuthbert's examples do) and each observation's model inputs carry its interval's data.
cuthbert draws x0 unweighted and weights after each propagation, so it targets p(y_1..y_T).
cuthbert lives in its own env, .venv-ssm.

    python bench_cuthbert.py <model> [--samplers pypomp] [--workload table|check|quick]
"""

import harness as H


def extra(p):
    p.add_argument(
        "--samplers",
        choices=["jax", "pypomp"],
        default="jax",
        help="measles: jax.random's exact samplers, or the inverse-CDF samplers pypomp's model uses",
    )


args = H.parse_args("cuthbert", extra=extra)
if args.samplers == "pypomp" and not args.model.endswith("measles"):
    raise SystemExit("--samplers pypomp is for the measles models")

import cuthbert
import jax
import jax.numpy as jnp
from cuthbert.smc import particle_filter
from cuthbertlib.resampling import systematic
from jax_model import Model

from data import Data

data = Data(args.T, args.panel)
M = Model(data, args)


def pf1(key, theta, u):
    mi = M.inputs(u)
    mi0 = jax.tree.map(lambda a: a[0], mi)
    pf = particle_filter.build_filter(
        init_sample=lambda k: M.rinit(theta, mi0),
        propagate_sample=lambda k, x, m: M.rprocess(k, x, m, theta),
        log_potential=lambda x_prev, x, m: M.dmeasure(x, m, theta),
        n_filter_particles=args.J,
        resampling_fn=systematic.resampling,
    )
    init_key, filter_key = jax.random.split(key)
    states = cuthbert.filter(pf, mi, pf.init_prepare(key=init_key), key=filter_key)
    return states.log_normalizing_constant[-1]


tasks = H.tasks(args, data.U)
thetas = jnp.asarray([data.thetas[i, u] for i, r, u in tasks], dtype=jnp.float32)
units = jnp.asarray([u for i, r, u in tasks], dtype=jnp.int32)
keys = jax.random.split(jax.random.key(args.seed), len(tasks))
run, chunk = H.jax_filters(pf1, thetas, units, keys, args.J, args.device == "gpu")
ll, cold, warm = H.timed_calls(run)
cell = "cuthbert_fast" if args.samplers == "pypomp" else "cuthbert"
H.record(
    args,
    cell,
    "cuthbert",
    ll,
    cold,
    warm,
    ("cuthbert", "cuthbertlib", "jax", "jaxlib"),
    chunk=chunk,
    jax_device=str(jax.devices()[0]),
    **M.meta,
)
