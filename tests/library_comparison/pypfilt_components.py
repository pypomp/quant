"""pypfilt model and observation components for bench_pypfilt.py (loaded by dotted path from
the scenario TOML). One pypfilt time step is one observation interval."""

import numpy as np
import pypfilt
import pypfilt.io
import scipy.special

FACTORY = None  # (theta index, unit) -> np_model.Model; set by bench_pypfilt.py
STATES = None
LOGLIK = [0.0]  # pypfilt does not report the marginal likelihood, so Obs accumulates it


def _stack(vec):
    return np.stack([vec[s] for s in STATES], axis=1)


class Model(pypfilt.Model):
    def field_types(self, ctx):
        return [(s, np.dtype(float)) for s in STATES]

    def init(self, ctx, vec):
        b = ctx.settings["bench"]
        self.m = FACTORY(int(b["i"]), int(b["u"]))
        x = self.m.rinit(ctx.component["random"]["model"], vec.shape[0])
        for j, s in enumerate(STATES):
            vec[s] = x[:, j]

    def update(self, ctx, time_step, is_fs, prev, curr):
        x = self.m.rprocess(
            ctx.component["random"]["model"], _stack(prev), round(time_step.start)
        )
        for j, s in enumerate(STATES):
            curr[s] = x[:, j]


class Obs(pypfilt.obs.Univariate):
    def distribution(self, ctx, snapshot):
        raise NotImplementedError("only filtering is used")

    def log_llhd(self, ctx, snapshot, obs):
        logs = ctx.component["model"].m.dmeasure(
            _stack(snapshot.state_vec), round(obs["time"]) - 1
        )
        # The weights still hold the previous (normalised) values here.
        with np.errstate(divide="ignore"):
            logw = np.log(snapshot.vec["weight"])
        LOGLIK[0] += float(scipy.special.logsumexp(logs + logw))
        return logs

    def from_file(self, filename, time_scale):
        fields = [pypfilt.io.time_field("time"), ("value", np.float64)]
        return pypfilt.io.read_fields(time_scale, filename, fields)
