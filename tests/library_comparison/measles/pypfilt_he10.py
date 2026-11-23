"""pypfilt components for the He10 benchmark (imported by dotted path from the scenario TOML).

Time is counted in Euler steps (pypfilt.Scalar, steps_per_unit = 1): pypfilt step
k runs Euler step k of the shared grid, and observation i sits at the end of its
interval. The scenario's [he10] table names the inputs file, the unit, T and the
13 parameter values; the model reads its covariates and Euler grid from there.
"""

import he10 as H
import numpy as np
import pypfilt
import pypfilt.io
import scipy.special
import scipy.stats

# Accumulated log p(y_1..y_t): pypfilt does not report a marginal likelihood.
LOGLIK = [0.0]
_INPUTS = {}


def _setup(ctx):
    cfg = ctx.settings["he10"]
    key = (cfg["inputs"], cfg["T"])
    if key not in _INPUTS:
        _INPUTS[key] = H.Inputs(path=cfg["inputs"], T=cfg["T"])
    th = dict(zip(H.PARAMS, (float(v) for v in cfg["theta"])))
    return _INPUTS[key], th, int(cfg["unit"])


class He10Model(pypfilt.Model):
    def field_types(self, ctx):
        return [(s, np.dtype(float)) for s in H.STATES]

    def init(self, ctx, vec):
        # Cache parsed inputs/theta on the model instance instead of rebuilding the 13-key
        # dict on all 5,110 Euler steps.
        self._inp, self._th, self._u = _setup(ctx)
        x = H.np_rinit(self._th, self._inp.pop[self._u, 0], vec.shape[0])
        for j, s in enumerate(H.STATES):
            vec[s] = x[j]

    def update(self, ctx, time_step, is_fs, prev, curr):
        inp, th, u = self._inp, self._th, self._u
        k = round(time_step.start)
        rng = ctx.component["random"]["model"]
        if inp.first_step[
            k
        ]:  # accumvars: W and C restart at every observation interval
            W = np.zeros(prev.shape[0])
            C = np.zeros(prev.shape[0])
        else:
            W, C = prev["W"], prev["C"]
        S, E, I, R, W, C = H.np_step(
            rng, prev["S"], prev["E"], prev["I"], W, C, th, k, inp, u
        )
        curr["S"], curr["E"], curr["I"], curr["R"], curr["W"], curr["C"] = (
            S,
            E,
            I,
            R,
            W,
            C,
        )


class He10Obs(pypfilt.obs.Univariate):
    def _params(self, ctx):
        # Cache rho/psi per context instance to avoid rebuilding the dict on all 730 observations.
        if getattr(self, "_ctx_id", None) != id(ctx):
            _, th, _ = _setup(ctx)
            self._ctx_id = id(ctx)
            self._rho, self._psi = th["rho"], th["psi"]
        return self._rho, self._psi

    def distribution(self, ctx, snapshot):
        # Only used for simulating observations / quantiles, not for filtering.
        rho, psi = self._params(ctx)
        m = rho * snapshot.state_vec["C"]
        v = m * (1.0 - rho + psi**2 * m)
        return scipy.stats.norm(loc=m, scale=np.sqrt(v) + H.TOL)

    def log_llhd(self, ctx, snapshot, obs):
        rho, psi = self._params(ctx)
        logs = H.np_dmeas(float(obs["value"]), snapshot.state_vec["C"], rho, psi)
        # Weights still hold the previous (normalised) values at this point.
        with np.errstate(divide="ignore"):
            logw = np.log(snapshot.vec["weight"])
        LOGLIK[0] += float(scipy.special.logsumexp(logs + logw))
        return logs

    def from_file(self, filename, time_scale):
        fields = [pypfilt.io.time_field("time"), ("value", np.float64)]
        return pypfilt.io.read_fields(time_scale, filename, fields)
