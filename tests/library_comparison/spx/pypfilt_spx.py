"""pypfilt components for the SPX benchmark (imported by dotted path from the scenario TOML).

Simulation time is the observation index: time n is observation n (1..T) and t0 = 0, with one
model step per unit of time. pypomp's SPX rproc ignores dt and takes one step per observation
interval, so this reproduces it exactly while avoiding pypfilt's fixed-size steps (real
trading days are 1 or 3 or more calendar days apart). Parameters come from the [spx] table.
"""

import math

import numpy as np
import pypfilt
import pypfilt.io
import scipy.special
import scipy.stats
import spx_common as C

_INP = C.load_inputs()
Y_PREV = _INP["y_prev"].astype(np.float64)  # step n-1 -> n reads covars_extended[n-1]
S0 = float(_INP["S0"])
VF = float(_INP["V_floor"])
HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)

# Accumulated log p(y_1..y_n); pypfilt does not report a marginal likelihood.
LOGLIK = [0.0]


class SPXModel(pypfilt.Model):
    def field_types(self, ctx):
        return [("V", np.dtype(float)), ("S", np.dtype(float))]

    def init(self, ctx, vec):
        # Cache scalar parameters once per filter instead of dict lookups on all 3,523 steps.
        p = ctx.settings["spx"]
        self._mu = float(p["mu"])
        self._kappa = float(p["kappa"])
        self._theta = float(p["theta"])
        self._xi = float(p["xi"])
        self._rho = float(p["rho"])
        self._sqrt_1m_rho2 = math.sqrt(1.0 - self._rho**2)
        # x0 = (V_0, S0), deterministic, as pypomp's rinit.
        vec["V"] = max(float(p["V_0"]), VF)
        vec["S"] = S0

    def update(self, ctx, time_step, is_fs, prev, curr):
        y_prev = Y_PREV[round(time_step.start)]
        rnd = ctx.component["random"]["model"]
        V, S = prev["V"], prev["S"]
        dZ = rnd.standard_normal(curr.shape)
        sqrt_V = np.sqrt(V)
        dWs = (y_prev - self._mu + 0.5 * V) / sqrt_V
        dWv = self._rho * dWs + self._sqrt_1m_rho2 * dZ
        curr["S"] = S + S * (self._mu + sqrt_V * dWs)
        curr["V"] = np.maximum(
            V + self._kappa * (self._theta - V) + self._xi * sqrt_V * dWv, VF
        )


class SPXObs(pypfilt.obs.Univariate):
    def distribution(self, ctx, snapshot):
        V = snapshot.state_vec["V"]
        return scipy.stats.norm(
            loc=ctx.settings["spx"]["mu"] - 0.5 * V, scale=np.sqrt(V)
        )

    def log_llhd(self, ctx, snapshot, obs):
        if getattr(self, "_ctx_id", None) != id(ctx):
            self._ctx_id = id(ctx)
            self._mu = float(ctx.settings["spx"]["mu"])
        V = snapshot.state_vec["V"]
        diff = float(obs["value"]) - (self._mu - 0.5 * V)
        logs = -0.5 * (diff * diff / V + np.log(V)) - HALF_LOG_2PI
        # Weights still hold the previous (normalised) values at this point.
        with np.errstate(divide="ignore"):
            logw = np.log(snapshot.vec["weight"])
        LOGLIK[0] += float(scipy.special.logsumexp(logs + logw))
        return logs

    def from_file(self, filename, time_scale):
        fields = [pypfilt.io.time_field("time"), ("value", np.float64)]
        return pypfilt.io.read_fields(time_scale, filename, fields)
