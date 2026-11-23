"""pypfilt: He10 measles via a scenario TOML (pypfilt_he10.He10Model + He10Obs), pypfilt.fit.

Time is counted in Euler steps (Scalar time, steps_per_unit = 1), observations sit
at the end of each interval, and the model's init() sets the state at t0 (pypomp's
rinit), so pypfilt already targets p(y_1..y_T). Resampling: "deterministic"
(systematic), threshold 1 (every observation), no regularisation. float64, numpy
Generator samplers (pypfilt's "model" PRNG stream). The marginal loglik is
accumulated in He10Obs.log_llhd (pypfilt does not report one).

history_window is finite (default 49 steps): pypfilt's default of keeping the whole
history (-1) would allocate (K+1) x J state records, about 1.8 GB per filter at J=5000.

CPU only: one filter per task, a multiprocessing (fork) pool of --procs workers,
one BLAS/OpenMP thread each.

    python bench_pypfilt.py --J 1000 --nthetas 3 --nreps 10 --procs 8 [--panel]
"""

import copy
import io
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he10 as H

H.single_thread_env()


def add_args(p):
    p.add_argument(
        "--history-window",
        type=int,
        default=49,
        help="pypfilt filter.history_window (time units = steps)",
    )


args = H.parse_args("pypfilt", add_args)

import multiprocessing as mp

import numpy as np
import pypfilt
import pypfilt_he10 as M

inp = H.Inputs(args.panel, args.T)
WORK = tempfile.mkdtemp(prefix="pfb_pypfilt_he10_")
obs_end = np.cumsum(inp.nstep)
OBS = []
for u in range(inp.U):
    path = os.path.join(WORK, f"obs-unit{u}.ssv")
    with open(path, "w") as f:
        f.write("time value\n")
        f.writelines(f"{int(t)} {float(v)!r}\n" for t, v in zip(obs_end, inp.ys[u]))
    OBS.append(path)


def toml(i, u, seed):
    th = inp.thetas(args.nthetas)[i, u]
    return f"""
[components]
model = "pypfilt_he10.He10Model"
time = "pypfilt.Scalar"
sampler = "pypfilt.sampler.LatinHypercube"
summary = "pypfilt.summary.HDF5"

[time]
start = 0.0
until = {float(inp.K)}
steps_per_unit = 1

[filter]
particles = {args.J}
prng_seed = {seed}
history_window = {args.history_window}
resample.threshold = 1.0
resample.method = "deterministic"
regularisation.enabled = false

[files]
input_directory = "{WORK}"
output_directory = "{WORK}"
delete_cache_file_before_forecast = true
delete_cache_file_after_forecast = true

[he10]
inputs = "{inp.path}"
T = {inp.T}
unit = {u}
theta = [{", ".join(repr(float(v)) for v in th)}]

[scenario.bench]
name = "bench"

[scenario.bench.observations.cases]
model = "pypfilt_he10.He10Obs"
file = "{OBS[u]}"
"""


# Parse one template Instance and load observation tables per unit once outside the timer,
# so per-filter runs do not re-parse TOML or re-read .ssv files from disk.
BASE_INST = []
OBS_TABLES = []
for u in range(inp.U):
    (inst,) = list(pypfilt.load_instances(io.StringIO(toml(0, u, 1))))
    BASE_INST.append(inst)
    OBS_TABLES.append(inst.build_context().data["obs"])


def run_one(task):
    i, r, u = task
    seed = int(
        np.random.SeedSequence(H.task_seed(args.seed, i, r, u)).generate_state(1)[0]
        % 2**31
    )  # pypfilt wants int32
    base = BASE_INST[u]
    settings = copy.deepcopy(base.settings)
    settings["filter"]["prng_seed"] = seed
    settings["he10"]["theta"] = [float(v) for v in inp.thetas(args.nthetas)[i, u]]
    inst = base._replace(settings=settings)
    ctx = inst.build_context(obs_tables=OBS_TABLES[u])
    M.LOGLIK[0] = 0.0
    pypfilt.fit(ctx, filename=None)
    return M.LOGLIK[0]


if __name__ == "__main__":
    tasks = H.task_list(args.nthetas, args.nreps, inp.U)
    pool = mp.get_context("fork").Pool(args.procs) if args.procs > 1 else None
    try:

        def run():
            out = (
                pool.map(run_one, tasks, chunksize=1)
                if pool
                else [run_one(t) for t in tasks]
            )
            return np.array(out).reshape(args.nthetas, args.nreps, inp.U)

        ll, tm = H.timed_calls(run, args.calls)
    finally:
        if pool:
            pool.close()
            pool.join()
        shutil.rmtree(WORK, ignore_errors=True)
    cold, warm = tm.pop("cold_s"), tm.pop("warm_s", None)
    H.record(
        args,
        "pypfilt",
        inp,
        ll,
        cold,
        warm,
        **tm,
        samplers="numpy Generator standard_gamma / poisson / binomial (exact)",
        dtype="float64",
        versions=H.versions("pypfilt", "numpy", "scipy"),
        resampling="deterministic (systematic) every observation, threshold 1",
        history_window=args.history_window,
    )
