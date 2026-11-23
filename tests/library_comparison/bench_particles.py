"""particles (Chopin): the model as a StateSpaceModel; Bootstrap Feynman-Kac model, SMC with
systematic resampling at every observation (ESSrmin=1), float64, numpy's exact samplers.

PX0 draws x0 and pushes it through the first interval, so the filter targets p(y_1..y_T).
One filter per task, on --procs worker processes.

    python bench_particles.py <model> [--workload table|check|quick] [--procs N]
"""

import harness as H

args = H.parse_args("particles", cpu_only=True)

import numpy as np
import particles
from np_model import Model
from particles import distributions as dists
from particles import state_space_models as ssm

from data import Data

data = Data(args.T, args.panel)


class Interval(dists.ProbDist):
    """x at observation i, given x at the previous one (x0 ~ rinit when xp is None)."""

    def __init__(self, m, i, xp=None):
        self.m, self.i, self.xp = m, i, xp

    def rvs(self, size=None):
        x = self.m.rinit(self.m.rng, size) if self.xp is None else self.xp
        return self.m.rprocess(self.m.rng, x, self.i)


class Meas(dists.ProbDist):
    def __init__(self, m, i, x):
        self.m, self.i, self.x = m, i, x

    def logpdf(self, y):
        return self.m.dmeasure(self.x, self.i)


class SSM(ssm.StateSpaceModel):
    def __init__(self, m):
        self.m = m

    def PX0(self):
        return Interval(self.m, 0)

    def PX(self, t, xp):
        return Interval(self.m, t, xp)

    def PY(self, t, xp, x):
        return Meas(self.m, t, x)


def run_one(task):
    i, r, u = task
    seed = H.task_seed(args.seed, i, r, u)
    np.random.seed(seed)  # particles resamples with numpy's global generator
    m = Model(data, data.thetas[i, u], u)
    m.rng = np.random.default_rng(seed)
    fk = ssm.Bootstrap(ssm=SSM(m), data=data.ys[u])
    alg = particles.SMC(
        fk=fk,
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
    run, pool = H.run_pool(run_one, H.tasks(args, data.U), args.procs)
    ll, cold, warm = H.timed_calls(run)
    if pool:
        pool.close()
    H.record(
        args,
        "particles",
        "particles",
        ll,
        cold,
        warm,
        ("particles", "numpy", "scipy"),
        procs=args.procs,
    )
