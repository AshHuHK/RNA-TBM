"""Late binding to the audited 3A geometry adapter. No global GPU probes."""
import importlib, importlib.util, os, sys
from pathlib import Path
from functools import lru_cache

@lru_cache(maxsize=4)
def _load(path):
    if not path:
        try:
            return importlib.import_module(".geom3d_adapter",__package__)
        except ModuleNotFoundError as ex:
            if ex.name!=__package__+".geom3d_adapter":raise
            raise RuntimeError("install the 3A adapter or set ULTRA_RTBM_GEOM3D_ADAPTER") from ex
    file=Path(path).resolve(strict=True)
    if file.suffix!=".py" or not file.is_file():
        raise ValueError("expected path to geom3d_adapter.py")
    spec=importlib.util.spec_from_file_location(__package__+"._adapter_"+str(abs(hash(str(file)))),file)
    if spec is None or spec.loader is None:
        raise ImportError(str(file))
    obj=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=obj
    try:
        spec.loader.exec_module(obj)
        for k in ("GeometryEngine","GeometryLeaseError","probe_cuda_available"):
            if not hasattr(obj,k):raise ImportError("adapter missing "+k)
    except BaseException:
        sys.modules.pop(spec.name,None)
        raise
    return obj

def adapter():
    return _load(os.getenv("ULTRA_RTBM_GEOM3D_ADAPTER"))

def __getattr__(name):
    if name in ("GeometryEngine","GeometryLeaseError","probe_cuda_available","GeometryBatch","prepare_panel"):
        return getattr(adapter(),name)
    raise AttributeError(name)

