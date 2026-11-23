"""particles (Chopin): He10 measles as a StateSpaceModel; Bootstrap FK, SMC, systematic resampling every step.

Custom ProbDists (vectorized over particles, float64, numpy Generator samplers):
PX0 draws the initial state at t0 (pypomp's rinit) and pushes it through the
first observation interval, so the filter targets p(y_1..y_T) like pypomp; PX(t, xp)
runs the Euler steps of interval t (index into the shared Euler grid); PY is He10's
discretised-normal measurement density. The model maths is he10.np_step / np_dmeas.

CPU only: one filter per task, a multiprocessing (fork) pool of --procs workers,
one BLAS/OpenMP thread each. ESSrmin=1 resamples at every observation.

    python bench_particles.py --J 1000 --nthetas 3 --nreps 10 --procs 8 [--panel]
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import he10 as H

H.single_thread_env()
args = H.parse_args("particles")

import multiprocessing as mp

import numpy as np
import particles
from particles import distributions as dists
from particles import state_space_models as ssm

inp = H.Inputs(args.panel, args.T)


class IntervalDist(dists.ProbDist):
    """Law of the state at observation t given the state xp at the previous one (xp None: from rinit at t0)."""

    dim = 6

    def __init__(self, mod, t, xp=None):
        self.mod, self.t, self.xp = mod, t, xp

    def rvs(self, size=None):
        m = self.mod
        if self.xp is None:
            x = H.np_rinit(m.th, m.inp.pop[m.u, 0], size)
            S, E, I = x[0], x[1], x[2]
        else:
            S, E, I = self.xp[:, 0], self.xp[:, 1], self.xp[:, 2]
        W = np.zeros(S.shape[0])
        C = np.zeros(S.shape[0])
        k0 = m.inp.step0[self.t]
        for k in range(k0, k0 + m.inp.nstep[self.t]):
            S, E, I, R, W, C = H.np_step(m.rng, S, E, I, W, C, m.th, k, m.inp, m.u)
        out = np.empty((S.shape[0], 6))
        out[:, 0], out[:, 1], out[:, 2], out[:, 3], out[:, 4], out[:, 5] = (
            S,
            E,
            I,
            R,
            W,
            C,
        )
        return out


class MeasDist(dists.ProbDist):
    def __init__(self, x, th):
        self.x, self.th = x, th

    def logpdf(self, y):
        return H.np_dmeas(y, self.x[:, 5], self.th["rho"], self.th["psi"])


class He10SSM(ssm.StateSpaceModel):
    """kwargs: th (dict of natural-scale params), inp (he10.Inputs), u (unit index), rng (numpy Generator)."""

    def PX0(self):
        return IntervalDist(self, 0)

    def PX(self, t, xp):
        return IntervalDist(self, t, xp)

    def PY(self, t, xp, x):
        return MeasDist(x, self.th)


def run_one(task):
    i, r, u = task
    seed = H.task_seed(args.seed, i, r, u)
    np.random.seed(
        np.random.SeedSequence(seed).generate_state(1)
    )  # particles' resampling uses np.random
    mod = He10SSM(
        th=H.np_theta(inp.thetas(args.nthetas)[i, u]),
        inp=inp,
        u=u,
        rng=np.random.default_rng(seed),
    )
    alg = particles.SMC(
        fk=ssm.Bootstrap(ssm=mod, data=list(inp.ys[u])),
        N=args.J,
        resampling="systematic",
        ESSrmin=1.0,
        store_history=False,
        collect=None,
        verbose=False,
    )
    alg.run()
    return float(alg.logLt)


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
    cold, warm = tm.pop("cold_s"), tm.pop("warm_s", None)
    H.record(
        args,
        "particles",
        inp,
        ll,
        cold,
        warm,
        **tm,
        samplers="numpy Generator standard_gamma / poisson / binomial (exact)",
        dtype="float64",
        versions=H.versions("particles", "numpy", "scipy"),
        resampling="systematic every observation (ESSrmin=1)",
    )
