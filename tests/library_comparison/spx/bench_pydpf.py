"""pydpf (PyTorch): SPX as pydpf Modules; plain ParticleFilter, SystematicResampler (float32).

All nthetas*nreps filters run as pydpf's batch dimension B. Per-filter parameters go in
`series_metadata` (B, 6); the leverage covariate goes in `control` (T, B, 1), with
control[n] = covars_extended[n], the previous return pypomp's rproc reads on the step into
observation n. pydpf observes its initial state, so the prior draws x0 = (V_0, S0) and applies
one step, and every library targets p(y_1..y_T). Resampling happens at every observation.

On --device cpu, --procs sets torch's intra-op thread count (default 1).

usage: python bench_pydpf.py --J 1000 --nthetas 36 --nreps 24 --device gpu
"""

import spx_common as C


def _extra(p):
    p.add_argument(
        "--compile", action="store_true", help="torch.compile move and Obs.fitness"
    )


args = C.parse_args("pydpf", extra=_extra)

import math

import numpy as np
import pydpf
import torch

inp = C.load_inputs(args.T, args.nthetas, args.theta_set)
T = len(inp["ys"])
S0 = float(inp["S0"])
VF = float(inp["V_floor"])

dev = torch.device("cuda" if args.device == "gpu" else "cpu")
if args.device == "cpu":
    # torch's default (one intra-op thread per core) oversubscribes a shared box badly:
    # 100x slower here under load. --procs sets the thread count instead.
    torch.set_num_threads(args.procs)
gen = torch.Generator(device=dev)
J, nth, nrep = args.J, args.nthetas, args.nreps
B = nth * nrep

f32 = {"dtype": torch.float32, "device": dev}
y = torch.tensor(inp["ys"], **f32).reshape(T, 1, 1).expand(T, B, 1).contiguous()
ctrl = torch.tensor(inp["y_prev"], **f32).reshape(T, 1, 1).expand(T, B, 1).contiguous()
meta_np = np.repeat(inp["thetas"], nrep, axis=0)  # (B, 6)
# Precompute sqrt(1 - rho^2) as column 6 so move() does not recompute it on all 3,523 steps.
sqrt_1m_rho2 = np.sqrt(1.0 - meta_np[:, 4:5] ** 2)
meta = torch.tensor(np.concatenate([meta_np, sqrt_1m_rho2], axis=1), **f32)  # (B, 7)
HALF_LOG_2PI = 0.5 * math.log(2 * math.pi)


def _move_body(x, y_prev, th, dZ):
    """x (B, K, 2) = (V, S); y_prev (B, 1); th (B, 7)."""
    V, S = x[..., 0], x[..., 1]
    mu, kappa, theta, xi, rho, s1mr2 = (th[:, i : i + 1] for i in (0, 1, 2, 3, 4, 6))
    sqrt_V = torch.sqrt(V)
    dWs = (y_prev - mu + 0.5 * V) / sqrt_V
    dWv = rho * dWs + s1mr2 * dZ
    S = S + S * (mu + sqrt_V * dWs)
    V = V + kappa * (theta - V) + xi * sqrt_V * dWv
    return torch.stack([torch.clamp(V, min=VF), S], dim=-1)


def _fitness_body(V, obs, mu):
    sd = torch.sqrt(V)
    d = (obs - (mu - 0.5 * V)) / sd
    return -0.5 * d * d - torch.log(sd) - HALF_LOG_2PI


_move_fn = torch.compile(_move_body) if args.compile else _move_body
_fitness_fn = torch.compile(_fitness_body) if args.compile else _fitness_body


def move(x, y_prev, th):
    dZ = torch.randn(x.shape[:-1], generator=gen, **f32)
    return _move_fn(x, y_prev, th, dZ)


class Prior(pydpf.Module):
    def sample(self, batch_size, n_particles, control, series_metadata, **kw):
        V0 = torch.clamp(series_metadata[:, 5:6], min=VF).expand(
            batch_size, n_particles
        )
        x0 = torch.stack([V0, torch.full_like(V0, S0)], dim=-1)
        return move(x0, control, series_metadata)  # state at the first observation


class Dyn(pydpf.Module):
    def sample(self, prev_state, control, series_metadata, **kw):
        return move(prev_state, control, series_metadata)


class Obs(pydpf.Module):
    def fitness(self, state, observation, series_metadata, **kw):
        return _fitness_fn(state[..., 0], observation[:, 0:1], series_metadata[:, 0:1])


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
        out = pf(
            n_particles=J,
            time_extent=T - 1,
            aggregation_function=agg,
            observation=y,
            control=ctrl,
            series_metadata=meta,
        )
        ll = out.to(torch.float64).sum(0).cpu().numpy()  # .cpu() syncs the device
    return ll.reshape(nth, nrep)


cold, ll = C.timed(run)
warm, ll2 = C.timed(run)
C.record(
    args,
    "pydpf+compile" if args.compile else "pydpf",
    T,
    cold,
    warm,
    ll,
    C.versions("pydpf", "torch"),
    variant="ParticleFilter/batch+compile" if args.compile else "ParticleFilter/batch",
    dtype="float32",
    resampler="systematic",
    torch_threads=torch.get_num_threads(),
    torch_compile=args.compile,
    warm_reproduced=bool(np.array_equal(ll, ll2, equal_nan=True)),
)
