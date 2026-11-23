"""pfjax: the model as a pfjax BaseModel, pfjax.particle_filter under jit(vmap) over filters.
float32, multinomial resampling at every observation (the only resampler pfjax ships).

pf_init draws x0 and pushes it through the first interval before weighting, so the filter
targets p(y_1..y_T) like pypomp.

    python bench_pfjax.py <model> [--samplers pypomp] [--workload table|check|quick]
"""

import harness as H


def extra(p):
    p.add_argument(
        "--samplers",
        choices=["jax", "pypomp"],
        default="jax",
        help="measles: jax.random's exact samplers, or the inverse-CDF samplers pypomp's model uses",
    )


args = H.parse_args("pfjax", extra=extra)
if args.samplers == "pypomp" and not args.model.endswith("measles"):
    raise SystemExit("--samplers pypomp is for the measles models")

import jax
import jax.numpy as jnp
import pfjax
from jax_model import Model
from pfjax.models.base_model import BaseModel

from data import Data

data = Data(args.T, args.panel)
M = Model(data, args)


class Adapter(BaseModel):
    def __init__(self):
        super().__init__(bootstrap=True)

    def pf_init(self, key, y_init, theta):
        x = M.rprocess(key, M.rinit(theta, y_init), y_init, theta)
        return x, M.dmeasure(x, y_init, theta)

    def pf_step(self, key, x_prev, y_curr, theta):
        x = M.rprocess(key, x_prev, y_curr, theta)
        return x, M.dmeasure(x, y_curr, theta)


model = Adapter()
resampler = pfjax.particle_resamplers.resample_multinomial


def pf1(key, theta, u):
    return pfjax.particle_filter(
        model, key, M.inputs(u), theta, args.J, resampler=resampler
    )["loglik"]


tasks = H.tasks(args, data.U)
thetas = jnp.asarray([data.thetas[i, u] for i, r, u in tasks], dtype=jnp.float32)
units = jnp.asarray([u for i, r, u in tasks], dtype=jnp.int32)
keys = jax.random.split(jax.random.key(args.seed), len(tasks))
run, chunk = H.jax_filters(pf1, thetas, units, keys, args.J, args.device == "gpu")
ll, cold, warm = H.timed_calls(run)
cell = "pfjax_fast" if args.samplers == "pypomp" else "pfjax"
H.record(
    args,
    cell,
    "pfjax",
    ll,
    cold,
    warm,
    ("pfjax", "jax", "jaxlib"),
    chunk=chunk,
    jax_device=str(jax.devices()[0]),
    **M.meta,
)
