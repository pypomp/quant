import numpy as np
import pypomp as pp


def build(data, backend, nthetas):
    obj = pp.models.spx()
    obj.set_backend(backend, rng="philox")
    s = obj.to_struct()
    raw, T = data.raw, data.T
    assert list(s.param_names) == data.param_names
    assert np.array_equal(np.asarray(s.ys)[:, 0], raw["ys"])
    assert np.array_equal(np.asarray(s.covars_extended)[:, 0], raw["covars_extended"])
    assert np.array_equal(np.asarray(s.dt_array_extended), raw["dt_array_extended"])
    assert np.array_equal(np.asarray(s.nstep_array), raw["nstep_array"])
    s = s._replace(
        ys=s.ys[:T],
        times=s.times[:T],
        dt_array_extended=s.dt_array_extended[:T],
        nstep_array=s.nstep_array[:T],
        covars_extended=s.covars_extended[: T + 1],
    )
    return obj, s, data.thetas[:nthetas].astype(np.float32)
