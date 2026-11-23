"""pydpf (PyTorch): the model as pydpf Modules in a ParticleFilter, every filter one element of
pydpf's batch dimension. float32, torch's exact samplers, the Euler step and measurement density
under torch.compile, systematic resampling at every observation.

The prior draws x0 and pushes it through the first interval, so the filter targets
p(y_1..y_T) like pypomp.

    python bench_pydpf.py <model> [--workload table|check|quick]
"""

import harness as H

args = H.parse_args("pydpf")

import numpy as np
import pydpf
import torch
from torch_model import Model

from data import Data

dev = torch.device("cuda" if args.device == "gpu" else "cpu")
if args.device == "cpu":
    torch.set_num_threads(args.procs)
data = Data(args.T, args.panel)
tasks = H.tasks(args, data.U)
thetas = np.stack([data.thetas[i, u] for i, r, u in tasks])
units = np.array([u for i, r, u in tasks])
gen = torch.Generator(device=dev)
M = Model(data, thetas, units, dev, gen)


class Prior(pydpf.Module):
    def sample(self, batch_size, n_particles, **kw):
        return M.rprocess(M.rinit(n_particles), 0)


class Dyn(pydpf.Module):
    def sample(self, prev_state, t, **kw):
        return M.rprocess(prev_state, int(t))


class Obs(pydpf.Module):
    def fitness(self, state, observation, **kw):
        return M.dmeasure(state, observation)


pf = pydpf.ParticleFilter(
    resampler=pydpf.SystematicResampler(generator=gen),
    SSM=pydpf.FilteringModel(
        dynamic_model=Dyn(), observation_model=Obs(), prior_model=Prior()
    ),
).to(dev)
agg = pydpf.LogLikelihoodFactors()


def run():
    gen.manual_seed(args.seed)
    with torch.inference_mode():
        f = pf(
            n_particles=args.J,
            time_extent=data.T - 1,
            aggregation_function=agg,
            observation=M.ys,
        )
        if f.shape[0] != data.T:
            raise RuntimeError(f"pydpf stopped at step {f.shape[0]} (all weights zero)")
        return (
            f.to(torch.float64).sum(0).reshape(-1).cpu().numpy()
        )  # .cpu() syncs the device


ll, cold, warm = H.timed_calls(run)
H.record(
    args,
    "pydpf",
    "pydpf",
    ll,
    cold,
    warm,
    ("pydpf", "torch"),
    torch_device=torch.cuda.get_device_name() if args.device == "gpu" else "cpu",
)
