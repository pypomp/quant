import numpy as np
from harness import load_quant_model

from data import PARAMS


def build(data, backend, nthetas):
    T, K = data.T, data.K
    if data.U > 1:
        PM = load_quant_model("panel_measles")
        obj = PM.panel_measles(PM.fixed_starts(36))
        obj.set_backend(backend, rng="philox")
        s = obj.to_struct()
        s = s._replace(
            ys_per_unit=s.ys_per_unit[:, :T],
            times=s.times[:T],
            nstep_array=s.nstep_array[:T],
            dt_array_extended=s.dt_array_extended[:K],
            covars_per_unit=s.covars_per_unit[:, : K + 1],
        )
        assert list(s.unit_names) == data.units
        canon = list(s.shared_param_names) + list(s.unit_param_names)
        ys, cov = np.asarray(s.ys_per_unit)[:, :, 0], np.asarray(s.covars_per_unit)
        names = list(obj.unit_objects[data.units[0]].covars.columns)
    else:
        M = load_quant_model("measles")
        obj = M.measles("London", theta=M.fixed_starts(36))
        obj.set_backend(backend, rng="philox")
        s = obj.to_struct()
        s = s._replace(
            ys=s.ys[:T],
            times=s.times[:T],
            nstep_array=s.nstep_array[:T],
            dt_array_extended=s.dt_array_extended[:K],
            covars_extended=s.covars_extended[: K + 1],
        )
        canon = list(obj.canonical_param_names)
        ys, cov = np.asarray(s.ys)[None, :, 0], np.asarray(s.covars_extended)[None]
        names = list(obj.covars.columns)
    assert np.array_equal(np.asarray(s.dt_array_extended, dtype=np.float64), data.dt)
    assert np.array_equal(np.asarray(s.nstep_array), data.nstep)
    assert np.array_equal(ys.astype(np.float64), data.ys)
    assert np.array_equal(cov[:, :, names.index("pop")].astype(np.float64), data.pop)
    assert np.array_equal(
        cov[:, :, names.index("birthrate")].astype(np.float64), data.birthrate
    )
    thetas = data.thetas[:nthetas][..., [PARAMS.index(c) for c in canon]]
    assert np.array_equal(thetas.astype(np.float32).astype(np.float64), thetas)
    return obj, s, thetas.astype(np.float32)
