import numpy as np
from harness import load_quant_model


def build(data, backend, nthetas):
    obj = load_quant_model("dacca").dacca()
    obj.set_backend(backend, rng="philox")
    s = obj.to_struct()
    n = data.T * data.K
    s = s._replace(
        ys=s.ys[: data.T],
        times=s.times[: data.T],
        nstep_array=s.nstep_array[: data.T],
        dt_array_extended=s.dt_array_extended[:n],
        covars_extended=s.covars_extended[: n + 1],
    )
    assert list(s.param_names) == data.param_names
    assert np.array_equal(np.asarray(s.covars_extended), data.covars)
    assert np.array_equal(np.asarray(s.dt_array_extended), data.dt_flat)
    assert np.array_equal(np.asarray(s.ys)[:, 0], data.ys[0].astype(np.float32))
    return obj, s, data.thetas[:nthetas].astype(np.float32)
