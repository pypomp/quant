"""pypfilt: the model as pypfilt components (pypfilt_components.py) in a scenario TOML, run by
pypfilt.fit. float64, numpy's exact samplers, "deterministic" (systematic) resampling at every
observation. pypfilt never weights its initial state, so it targets p(y_1..y_T).
One filter per task, each built from its own TOML, on --procs worker processes.

    python bench_pypfilt.py <model> [--workload table|check|quick] [--procs N]
"""

import harness as H

args = H.parse_args("pypfilt", cpu_only=True)

import io
import os
import shutil
import tempfile

import pypfilt
import pypfilt_components as PC
from np_model import Model

from data import STATES, Data

data = Data(args.T, args.panel)
PC.FACTORY = lambda i, u: Model(data, data.thetas[i, u], u)
PC.STATES = STATES
WORK = tempfile.mkdtemp(prefix="pypfilt-bench-")
for u in range(data.U):
    with open(os.path.join(WORK, f"obs{u}.ssv"), "w") as f:
        f.write("time value\n")
        f.writelines(f"{n} {float(v)!r}\n" for n, v in enumerate(data.ys[u], start=1))


def toml(i, u, seed):
    return f"""
[components]
model = "pypfilt_components.Model"
time = "pypfilt.Scalar"
sampler = "pypfilt.sampler.LatinHypercube"
summary = "pypfilt.summary.HDF5"

[time]
start = 0.0
until = {float(data.T)}
steps_per_unit = 1

[bench]
i = {i}
u = {u}

[filter]
particles = {args.J}
prng_seed = {seed}
history_window = -1
resample.threshold = 1.0
resample.method = "deterministic"
regularisation.enabled = false

[files]
input_directory = "{WORK}"
output_directory = "{WORK}"
delete_cache_file_before_forecast = true
delete_cache_file_after_forecast = true

[scenario.bench]
name = "bench"

[scenario.bench.observations.y]
model = "pypfilt_components.Obs"
file = "{os.path.join(WORK, f"obs{u}.ssv")}"
"""


def run_one(task):
    i, r, u = task
    (inst,) = pypfilt.load_instances(
        io.StringIO(toml(i, u, H.task_seed(args.seed, i, r, u)))
    )
    PC.LOGLIK[0] = 0.0
    pypfilt.fit(inst.build_context(), filename=None)
    return PC.LOGLIK[0]


if __name__ == "__main__":
    run, pool = H.run_pool(run_one, H.tasks(args, data.U), args.procs)
    try:
        ll, cold, warm = H.timed_calls(run)
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
        if pool:
            pool.close()
    H.record(
        args,
        "pypfilt",
        "pypfilt",
        ll,
        cold,
        warm,
        ("pypfilt", "numpy", "scipy"),
        procs=args.procs,
    )
