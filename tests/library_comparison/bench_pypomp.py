"""pypomp: the model quant's timing tests use, through pypomp.functional.pfilter (panel_pfilter
for the panel) on its struct, as Pomp.pfilter and PanelPomp.pfilter call it. float32,
systematic resampling at every observation.

    python bench_pypomp.py <model> [--backend cute] [--workload table|check|quick]
"""

import harness as H


def extra(p):
    p.add_argument(
        "--backend",
        choices=["xla", "cute"],
        default="xla",
        help="cute uses the Philox generator",
    )


args = H.parse_args("pypomp", extra=extra)

import jax
import numpy as np
import pypomp.functional as F
from pypomp_model import build

from data import Data

data = Data(args.T, args.panel)
obj, struct, th = build(data, args.backend, args.nthetas)  # th (n, U, P)
n, R, U = args.nthetas, args.nreps, data.U
key = jax.random.key(args.seed)
if args.panel:
    thetas = jax.numpy.asarray(np.repeat(th, R, axis=0))  # PanelPomp.pfilter's layout
    keys = jax.random.split(key, n * R * U).reshape(n * R, U)

    def run():
        return np.asarray(
            jax.block_until_ready(
                F.panel_pfilter(struct, thetas, args.J, keys)["logLik"]
            )
        )
else:
    thetas = jax.numpy.asarray(th[:, 0])
    keys = jax.random.split(key, n * R).reshape(n, R)

    def run():
        return np.asarray(
            jax.block_until_ready(F.pfilter(struct, thetas, args.J, keys)["logLik"])
        )


ll, cold, warm = H.timed_calls(run)
H.record(
    args,
    "pypomp" if args.backend == "xla" else "pypomp_cute",
    "pypomp",
    ll,
    cold,
    warm,
    ("pypomp", "jax", "jaxlib"),
    jax_device=str(jax.devices()[0]),
    backend_report=str(obj.backend_report()),
)
