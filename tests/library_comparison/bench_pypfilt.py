"""pypfilt: user-defined model + obs model via a scenario TOML; systematic ("deterministic") resampling every obs.

usage: python bench_pypfilt.py MODEL J [J ...]
"""

import copy
import io
import os
import sys

import common as C
import pypfilt
import pypfilt_models as M

model_name = sys.argv[1]
Js = [int(j) for j in sys.argv[2:]]
y = C.data(model_name)

obs_file = os.path.join(C.HERE, f"pypfilt-{model_name}-obs.ssv")
with open(obs_file, "w") as f:
    f.write("time value\n")
    f.writelines(f"{t} {float(v)!r}\n" for t, v in enumerate(y, start=1))

if model_name == "lg":
    comp, steps, prior, sdev = (
        "pypfilt_models.LGModel",
        1,
        'x = { name = "norm", args.loc = 0.0, args.scale = 1.0 }',
        C.SY,
    )
else:
    comp, steps, sdev = "pypfilt_models.SDEModel", C.NSTEP, C.TAU
    prior = f'x = {{ name = "norm", args.loc = {C.Z0M!r}, args.scale = {C.Z0S!r} }}'


def toml(J, seed):
    return f"""
[components]
model = "{comp}"
time = "pypfilt.Scalar"
sampler = "pypfilt.sampler.LatinHypercube"
summary = "pypfilt.summary.HDF5"

[time]
start = 0.0
until = {float(C.T)}
steps_per_unit = {steps}

[prior]
{prior}

[filter]
particles = {J}
prng_seed = {seed}
history_window = 10
resample.threshold = 1.0
resample.method = "deterministic"
regularisation.enabled = false

[files]
input_directory = "{C.HERE}"
output_directory = "{C.HERE}"
delete_cache_file_before_forecast = true
delete_cache_file_after_forecast = true

[scenario.bench]
name = "bench"

[scenario.bench.observations.y]
model = "pypfilt_models.GaussObs"
file = "{obs_file}"
parameters.sdev = {sdev!r}
"""


for J in Js:
    (base_inst,) = list(pypfilt.load_instances(io.StringIO(toml(J, 1))))
    obs_tables = base_inst.build_context().data["obs"]

    def run(seed, base_inst=base_inst, obs_tables=obs_tables):
        settings = copy.deepcopy(base_inst.settings)
        settings["filter"]["prng_seed"] = seed + 1
        ctx = base_inst._replace(settings=settings).build_context(obs_tables=obs_tables)
        M.LOGLIK[0] = 0.0
        pypfilt.fit(ctx, filename=None)
        return M.LOGLIK[0]

    first, med, lls = C.timeit(run, n_rep=3)
    C.record("pypfilt", "deterministic", model_name, "cpu", J, first, med, lls)
