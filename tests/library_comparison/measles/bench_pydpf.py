"""pydpf (PyTorch): He10 measles as pydpf Modules in a plain ParticleFilter, batched over filters.

Every (theta, rep[, unit]) filter is one element of pydpf's batch dimension; the
modules hold per-batch-element parameters (B, 13) and precomputed per-step schedules
(B, K), and the dynamic model reads pydpf's time index t to pick the interval's Euler
steps. The prior module draws the initial state at t0 (pypomp's rinit) and pushes it
through the first interval, so the filter targets p(y_1..y_T) like pypomp.

Samplers (--samplers):
  torch   exact torch._standard_gamma / torch.poisson / torch.binomial on one torch.Generator
  pypomp  pure-PyTorch port of pypomp.random's inverse-CDF samplers (torch_samplers.py) on a
          single torch.rand draw per Euler step; separates sampler cost from framework cost.
Optional --compile applies torch.compile to the inner Euler step and measurement density.

Resampling: pydpf.SystematicResampler at every observation; loglik from
pydpf.LogLikelihoodFactors summed over time.

    python bench_pydpf.py --J 1000 --nthetas 3 --nreps 10 --device cpu [--panel] [--samplers pypomp] [--compile]

--procs sets torch's intra-op CPU threads (default 1). --chunk B runs the filters in
sequential batches of B (memory bound on large GPU workloads).
"""

import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he10 as H


def add_args(p):
    p.add_argument("--samplers", choices=["torch", "pypomp"], default="torch")
    p.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile inner step and observation functions",
    )
    p.add_argument(
        "--chunk", type=int, default=0, help="filters per torch batch (0 = all at once)"
    )
    p.add_argument(
        "--dtype",
        choices=["float32", "float64"],
        default="float32",
        help="float64 is a precision cross-check, not the benchmark setting",
    )


args = H.parse_args("pydpf", add_args)

import numpy as np
import pydpf
import torch
import torch_samplers as ts

H.check_device(args, "gpu" if torch.cuda.is_available() else "cpu")
if args.device == "gpu":
    dev = torch.device("cuda")
else:
    dev = torch.device("cpu")
    torch.set_num_threads(max(1, args.procs))
FT = torch.float64 if args.dtype == "float64" else torch.float32
I = H.P
MU, TOL = H.MU, H.TOL
LOG_TOL_T = torch.tensor(math.log(TOL), dtype=FT, device=dev)
inp = H.Inputs(args.panel, args.T)
n, R, U, J = args.nthetas, args.nreps, inp.U, args.J
gen = torch.Generator(device=dev)
STEP0 = inp.step0.tolist()
NSTEP = inp.nstep.tolist()
GAMMA_IDX = torch.arange(ts.GAMMA_ADJ - 1, -1, -1, dtype=FT, device=dev).view(
    ts.GAMMA_ADJ, 1, 1
)


class Batch:
    """Per-batch-element parameters, precomputed Euler-step schedules, and observations."""

    def __init__(self, tasks):
        th = np.stack([inp.thetas(n)[i, u] for i, r, u in tasks])
        us = [u for i, r, u in tasks]
        self.B = len(tasks)
        self.th = {
            k: torch.tensor(th[:, j], dtype=FT, device=dev)[:, None]
            for k, j in I.items()
        }
        self.pop = torch.tensor(inp.pop[us], dtype=FT, device=dev)  # (B, K+1)
        self.y = torch.tensor(inp.ys[us].T, dtype=FT, device=dev)[
            :, :, None
        ].contiguous()  # (T, B, 1)

        # Precompute time- and parameter-dependent schedules that do not depend on particles J.
        dt_row = torch.tensor(inp.dt, dtype=FT, device=dev)[None, :]  # (1, K)
        term_row = torch.tensor(inp.term, dtype=torch.bool, device=dev)[
            None, :
        ]  # (1, K)
        coh_row = torch.tensor(inp.cohort_step, dtype=torch.bool, device=dev)[None, :]
        bk = torch.tensor(inp.birthrate[us, : inp.K], dtype=FT, device=dev)  # (B, K)

        coh = self.th["cohort"]
        amp = self.th["amplitude"]
        gamma_p = self.th["gamma"]
        sigma_p = self.th["sigma"]
        s2 = self.th["sigmaSE"] ** 2

        br = torch.where(
            coh_row, coh * bk / dt_row + (1.0 - coh) * bk, (1.0 - coh) * bk
        )
        seas = torch.where(term_row, 1.0 + amp * (0.2411 / 0.7589), 1.0 - amp)
        beta = (
            self.th["R0"] * seas * (1.0 - torch.exp(-(gamma_p + MU) * dt_row)) / dt_row
        )

        self.s2 = s2  # (B, 1)
        self.inv_sigmaSE = 1.0 / self.th["sigmaSE"]  # (B, 1)
        self.iota = self.th["iota"]  # (B, 1)
        self.dt_row = dt_row.contiguous()  # (1, K)
        self.beta_over_pop = (beta / self.pop[:, : inp.K]).contiguous()  # (B, K)
        self.br_dt = (br * dt_row).contiguous()  # (B, K)
        self.alpha_gamma = (dt_row / s2).contiguous()  # (B, K)

        # E and I exit probabilities depend only on (theta, dt), not on particles.
        rs_E = sigma_p + MU
        sc_E = (1.0 - torch.exp(-rs_E * dt_row)) / rs_E
        pE0 = (sigma_p * sc_E).clamp(0.0, 1.0)
        pE1 = MU * sc_E
        prem_E = 1.0 - pE0
        qE1 = (pE1 / torch.where(prem_E > 0.0, prem_E, 1.0)).clamp(0.0, 1.0)

        rs_I = gamma_p + MU
        sc_I = (1.0 - torch.exp(-rs_I * dt_row)) / rs_I
        pI0 = (gamma_p * sc_I).clamp(0.0, 1.0)
        pI1 = MU * sc_I
        prem_I = 1.0 - pI0
        qI1 = (pI1 / torch.where(prem_I > 0.0, prem_I, 1.0)).clamp(0.0, 1.0)

        self.pE0, self.pE1, self.qE1 = (
            pE0.contiguous(),
            pE1.contiguous(),
            qE1.contiguous(),
        )
        self.pI0, self.pI1, self.qI1 = (
            pI0.contiguous(),
            pI1.contiguous(),
            qI1.contiguous(),
        )


def _step_torch_body(
    S, E, Ii, W, C, dt, bop, br_dt, alpha_g, s2, inv_s, iota, pE0, qE1, pI0, qI1
):
    shape = S.shape
    dw = torch._standard_gamma(alpha_g.expand(shape).contiguous(), generator=gen) * s2
    births = torch.poisson(br_dt.expand(shape).contiguous(), generator=gen)

    rS0 = bop * (Ii + iota) * (dw / dt)
    rsS = rS0 + MU
    scS = (1.0 - torch.exp(-rsS * dt)) / rsS
    pS0 = (rS0 * scS).clamp(0.0, 1.0)
    pS1 = MU * scS
    premS = 1.0 - pS0
    qS1 = (pS1 / torch.where(premS > 0.0, premS, 1.0)).clamp(0.0, 1.0)

    xS0 = torch.binomial(S, pS0, generator=gen)
    xS1 = torch.binomial(S - xS0, qS1, generator=gen)
    xE0 = torch.binomial(E, pE0.expand(shape).contiguous(), generator=gen)
    xE1 = torch.binomial(E - xE0, qE1.expand(shape).contiguous(), generator=gen)
    xI0 = torch.binomial(Ii, pI0.expand(shape).contiguous(), generator=gen)
    xI1 = torch.binomial(Ii - xI0, qI1.expand(shape).contiguous(), generator=gen)

    S = S + births - xS0 - xS1
    E = E + xS0 - xE0 - xE1
    Ii = Ii + xE0 - xI0 - xI1
    W = W + (dw - dt) * inv_s
    C = C + xI0
    return S, E, Ii, W, C


def _step_pypomp_body(
    u, S, E, Ii, W, C, dt, bop, br_dt, alpha_g, s2, inv_s, iota, pE0, pE1, pI0, pI1
):
    u_gamma = u[: ts.N_GAMMA_UNIFORMS]
    u_rest = u[ts.N_GAMMA_UNIFORMS :]

    dw = ts.gamma(u_gamma, alpha_g, GAMMA_IDX) * s2
    births = ts.poisson(u_rest[0], br_dt)
    foi_dw_dt = bop * (Ii + iota) * (dw / dt)
    xS0, xS1 = ts.euler_exits(u_rest[1], u_rest[2], S, foi_dw_dt, MU, dt)
    xE0, xE1 = ts.multinom_exits(u_rest[3], u_rest[4], E, pE0, pE1)
    xI0, xI1 = ts.multinom_exits(u_rest[5], u_rest[6], Ii, pI0, pI1)

    S = S + births - xS0 - xS1
    E = E + xS0 - xE0 - xE1
    Ii = Ii + xE0 - xI0 - xI1
    W = W + (dw - dt) * inv_s
    C = C + xI0
    return S, E, Ii, W, C


def _obs_fitness_body(C, y, rho, psi):
    m = rho * C
    v = m * (1.0 - rho + psi**2 * m)
    sd = torch.sqrt(v) + TOL
    z_hi = (y + 0.5 - m) / sd
    z_lo = (y - 0.5 - m) / sd
    log_lik = torch.where(
        y > TOL, ts.log_ndtr_diff(z_hi, z_lo), torch.special.log_ndtr(z_hi)
    )
    log_lik = torch.logaddexp(log_lik, LOG_TOL_T)
    log_lik = torch.where(C < 0, float("-inf"), log_lik)
    return torch.where(torch.isnan(y), 0.0, log_lik)


_step_pypomp = torch.compile(_step_pypomp_body) if args.compile else _step_pypomp_body
_obs_fitness = torch.compile(_obs_fitness_body) if args.compile else _obs_fitness_body
_step_torch = torch.compile(_step_torch_body) if args.compile else _step_torch_body


def euler_interval(b, x, i):
    """Advance x (B, J, 6) through observation interval i; W and C reset to 0 first."""
    S, E, Ii = x[..., 0], x[..., 1], x[..., 2]
    W = torch.zeros_like(S)
    C = torch.zeros_like(S)
    k0 = STEP0[i]
    k1 = k0 + NSTEP[i]
    if args.samplers == "pypomp":
        u_shape = (ts.N_GAMMA_UNIFORMS + 7, S.shape[0], S.shape[1])
        for k in range(k0, k1):
            u = torch.rand(u_shape, generator=gen, dtype=FT, device=dev)
            S, E, Ii, W, C = _step_pypomp(
                u,
                S,
                E,
                Ii,
                W,
                C,
                b.dt_row[:, k : k + 1],
                b.beta_over_pop[:, k : k + 1],
                b.br_dt[:, k : k + 1],
                b.alpha_gamma[:, k : k + 1],
                b.s2,
                b.inv_sigmaSE,
                b.iota,
                b.pE0[:, k : k + 1],
                b.pE1[:, k : k + 1],
                b.pI0[:, k : k + 1],
                b.pI1[:, k : k + 1],
            )
    else:
        for k in range(k0, k1):
            S, E, Ii, W, C = _step_torch(
                S,
                E,
                Ii,
                W,
                C,
                b.dt_row[:, k : k + 1],
                b.beta_over_pop[:, k : k + 1],
                b.br_dt[:, k : k + 1],
                b.alpha_gamma[:, k : k + 1],
                b.s2,
                b.inv_sigmaSE,
                b.iota,
                b.pE0[:, k : k + 1],
                b.qE1[:, k : k + 1],
                b.pI0[:, k : k + 1],
                b.qI1[:, k : k + 1],
            )
    Rr = b.pop[:, k1 - 1 : k1] - S - E - Ii
    return torch.stack([S, E, Ii, Rr, W, C], dim=-1)


class Prior(pydpf.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def sample(self, batch_size, n_particles, **kw):
        th = self.b.th
        m = self.b.pop[:, 0:1] / (th["S_0"] + th["E_0"] + th["I_0"] + th["R_0"])
        cols = [
            torch.round(m * th[k]).expand(batch_size, n_particles)
            for k in ("S_0", "E_0", "I_0", "R_0")
        ]
        z = torch.zeros((batch_size, n_particles), dtype=FT, device=dev)
        x0 = torch.stack(cols + [z, z], dim=-1)
        return euler_interval(self.b, x0, 0)  # state at the first observation


class Dyn(pydpf.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def sample(self, prev_state, t, **kw):
        return euler_interval(self.b, prev_state, int(t))


class Obs(pydpf.Module):
    def __init__(self, b):
        super().__init__()
        self.b = b

    def fitness(self, state, observation, **kw):
        return _obs_fitness(
            state[..., 5], observation[:, 0:1], self.b.th["rho"], self.b.th["psi"]
        )


tasks = H.task_list(n, R, U)
N = len(tasks)
CH = args.chunk if 0 < args.chunk < N else N
groups = [tasks[s : s + CH] for s in range(0, N, CH)]
batches = [Batch(g) for g in groups]
agg = pydpf.LogLikelihoodFactors()
pfs = [
    pydpf.ParticleFilter(
        resampler=pydpf.SystematicResampler(generator=gen),
        SSM=pydpf.FilteringModel(
            dynamic_model=Dyn(b), observation_model=Obs(b), prior_model=Prior(b)
        ),
    ).to(dev)
    for b in batches
]


def run():
    gen.manual_seed(args.seed)
    out = []
    with torch.inference_mode():
        for pf, b in zip(pfs, batches):
            fac = pf(
                n_particles=J,
                time_extent=inp.T - 1,
                aggregation_function=agg,
                observation=b.y,
            )
            if fac.shape[0] != inp.T:
                raise RuntimeError(
                    f"pydpf stopped early at step {fac.shape[0]} (all weights zero)"
                )
            out.append(
                fac.sum(0).reshape(-1).double().cpu().numpy()
            )  # .cpu() syncs the device
    return np.concatenate(out).reshape(n, R, U)


ll, tm = H.timed_calls(run, args.calls)
cold, warm = tm.pop("cold_s"), tm.pop("warm_s", None)

lib_name = "pydpf" if args.samplers == "torch" else "pydpf+pypomp_samplers"
if args.compile:
    lib_name += "+compile"

H.record(
    args,
    lib_name,
    inp,
    ll,
    cold,
    warm,
    **tm,
    samplers=(
        "torch._standard_gamma / torch.poisson / torch.binomial (exact), one torch.Generator"
        if args.samplers == "torch"
        else "PyTorch port of pypomp.random inverse-CDF (binominv/poissoninv/gammainv) on single torch.rand per interval"
    ),
    dtype=args.dtype,
    versions=dict(
        H.versions("pydpf", "torch"),
        torch_threads=torch.get_num_threads(),
        cuda=torch.version.cuda if args.device == "gpu" else None,
        torch_compile=args.compile,
    ),
    resampling="systematic every observation (pydpf.SystematicResampler)",
    chunk=CH,
)
