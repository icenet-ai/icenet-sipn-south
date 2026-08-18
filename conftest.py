"""Stub the (optional, heavy) `icenet` package during test collection.

`icenet_sipn_south/__init__.py` eagerly imports `SIPNSouthOutputs` and
`IceNetForecastLoader`, which together pull in `icenet.data.sic.mask`,
`icenet.plotting.utils`, `icenet.plotting.video`, and `icenet.process.predict` --
none of which are needed by the pure Sea Ice Area computations exercised in
`metrics/test_sea_ice_area.py`. This keeps that test module runnable without
installing the full `icenet` package (TensorFlow and friends), matching the
"doesn't need SLURM/HPC access" scope of issue #4.

If `icenet` is genuinely installed (e.g. in a full dev/CI environment), this
stub is skipped entirely and the real package is used.
"""

import sys
import types

if "icenet" not in sys.modules:
    try:
        import icenet  # noqa: F401  (already installed -- nothing to stub)
    except ImportError:
        _stub_modules = {
            "icenet": {},
            "icenet.data": {},
            "icenet.data.sic": {},
            "icenet.data.sic.mask": {"Masks": object},
            "icenet.plotting": {},
            "icenet.plotting.utils": {"get_obs_da": lambda *a, **k: None},
            "icenet.plotting.video": {"xarray_to_video": lambda *a, **k: None},
            "icenet.process": {},
            "icenet.process.predict": {
                "get_prediction_data": lambda *a, **k: None,
                "get_refcube": lambda *a, **k: None,
                "get_refsic": lambda *a, **k: None,
            },
        }
        for name, attrs in _stub_modules.items():
            module = types.ModuleType(name)
            for attr_name, attr_value in attrs.items():
                setattr(module, attr_name, attr_value)
            sys.modules[name] = module
