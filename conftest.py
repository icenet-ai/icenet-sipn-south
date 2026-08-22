"""Stub unavailable optional IceNet modules during synthetic test collection.

The package eagerly imports the full forecast loader at module import time.
The submission contract tests do not need TensorFlow, forecast data, a scheduler,
or a remote IceNet runtime, so they provide only the import surface required by
the local modules.  A complete IceNet runtime, when present, is left intact.
"""

import sys
import types


try:
    from icenet.data.sic.mask import Masks  # noqa: F401
    from icenet.plotting.utils import get_obs_da  # noqa: F401
    from icenet.plotting.video import xarray_to_video  # noqa: F401
    from icenet.process.predict import get_prediction_data  # noqa: F401
except ModuleNotFoundError:
    for module_name in list(sys.modules):
        if module_name == "icenet" or module_name.startswith("icenet."):
            del sys.modules[module_name]

    _stub_modules = {
        "icenet": {},
        "icenet.data": {},
        "icenet.data.sic": {},
        "icenet.data.sic.mask": {"Masks": object},
        "icenet.plotting": {},
        "icenet.plotting.utils": {"get_obs_da": lambda *args, **kwargs: None},
        "icenet.plotting.video": {"xarray_to_video": lambda *args, **kwargs: None},
        "icenet.process": {},
        "icenet.process.predict": {
            "get_prediction_data": lambda *args, **kwargs: None,
            "get_refcube": lambda *args, **kwargs: None,
            "get_refsic": lambda *args, **kwargs: None,
        },
    }
    for module_name, attributes in _stub_modules.items():
        module = types.ModuleType(module_name)
        for attribute_name, attribute_value in attributes.items():
            setattr(module, attribute_name, attribute_value)
        sys.modules[module_name] = module
