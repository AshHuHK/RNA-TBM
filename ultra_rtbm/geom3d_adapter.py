"""GeometryV1. No Torch dependency. Only an explicit probe or GPU route touches CUDA.

The frozen CPU and GPU DSOs implement the same P4 x I3 calculation. Preparation
owns immutable input buffers. A live lease retains its engine exclusively.
"""
import ctypes as ct
import hashlib
import os
import sys
import threading
import time
from collections.abc import Mapping
from contextlib import contextmanager
from pathlib import Path
from types import MappingProxyType

import numpy as np

__all__ = ["probe_cuda_available", "GeometryLeaseError", "GeometryEngine",
           "BorrowedGeometryView", "GeometryBatch", "prepare_panel", "PAIR", "RESULT"]
_HERE = Path(__file__).resolve().parent
_SHA = {
    "librigid_gpu.so": "ab60dae66a71bb141cf8fb30e871d45adae191f7ae6d87db38cda49a4ca7450e",
    "librigid_cpu.so": "e88fe40d1ed5f6100b85a54e55b46f9a32cdb0ed99ede2d45c0f8c35bce2a90f",
    "affine_ref.so": "d13eda7236f58842e2a8725b36be0b207186fb64873eaa4e89ff2039d987c0a3",
}
PAIR = np.dtype([("q","<i4"), ("t","<i4"), ("n","<i4"), ("m","<i4"), ("scale","<f4")])
RESULT = np.dtype([("tm","<f8",12), ("pose","<f8",(4,3)), ("orthogonal_error","<f8"),
                   ("det_error","<f8"), ("dp","<f4",12), ("status","u1",16),
                   ("best","<i4"), ("matched","<i4")])
_TIMES = "host_ms alloc_ms upload_ms exec_ms download_ms check_ms forward_ms traceback_ms".split()
_COUNTS = "device host used chunks fallbacks grows transferred".split()
_MAX = 2**31-1

class _Stats(ct.Structure):
    _fields_ = [(k,ct.c_double) for k in _TIMES] + [(k,ct.c_uint64) for k in _COUNTS]

def _ms(t):
    return (time.perf_counter_ns()-t)*1e-6

def _require(ok, message):
    if not ok:
        raise ValueError(message)

def _sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()

def _ptr(array):
    return array.ctypes.data if array is not None else None

def _ids(data, count, name):
    v=np.asarray(data)
    _require(v.dtype.kind in "iu" and v.shape==(count,) and v.min()>=0 and v.max()<=_MAX,
             "invalid "+name+" row IDs")
    _require(len(np.unique(v))==count, "duplicate "+name+" row IDs")
    return tuple(map(int,v))

def _immutable(x):
    return np.frombuffer(x.tobytes(order="C"),dtype=x.dtype).reshape(x.shape)

class GeometryBatch:
    """Query-major compact bank with one common, regular template axis.

    Offsets count xyz rows. Output paths index the target's compact rows.
    q_rows and tpl_rows map local axes back to the caller's source rows.
    """
    __slots__=("bank","pairs","nq","nt","q_rows","tpl_rows","input_sha256",
               "source_sha256","source","map_entries","cells","_sealed")

    def __setattr__(self,key,val):
        if getattr(self,"_sealed",False):
            raise AttributeError("prepared GeometryBatch is immutable")
        object.__setattr__(self,key,val)

    def __delattr__(self,key):
        raise AttributeError("prepared GeometryBatch is immutable")

    def __init__(self,bank,pairs,nq,*,q_rows=None,tpl_rows=None,source="batch",source_sha256=None):
        xyz=np.asarray(bank)
        p=np.asarray(pairs)
        _require(type(nq) is int or isinstance(nq,np.integer), "nq must be integral")
        nq=int(nq)
        _require(xyz.ndim==2 and xyz.shape[1]==3 and xyz.dtype==np.dtype("<f4") and
                 0<len(xyz)<=_MAX and xyz.nbytes<=2**30, "expected a bounded FP32 xyz bank")
        _require(p.dtype==PAIR and p.ndim==1 and 0<len(p)<1_000_000 and
                 0<nq<=len(p) and len(p)%nq==0, "invalid or irregular descriptor count")
        nt=len(p)//nq
        xyz,p=_immutable(xyz),_immutable(p)
        _require(np.isfinite(xyz).all(), "non-finite coordinates")
        _require(np.isfinite(p["scale"]).all() and (p["scale"]>0).all(), "invalid scale")
        n,m=p["n"].astype("i8"),p["m"].astype("i8")
        _require(n.min()>=3 and n.max()<=8192 and m.min()>=3 and m.max()<=768,
                 "require n in [3,8192] and m in [3,768]")
        _require(p["q"].min()>=0 and p["t"].min()>=0 and
                 (p["q"]+n).max()<=len(xyz) and (p["t"]+m).max()<=len(xyz),
                 "coordinate index outside bank")
        grid=p.reshape(nq,nt)
        for name in ("q","n","scale"):
            _require((grid[name]==grid[name][:,:1]).all(), "irregular query axis: "+name)
        for name in ("t","m"):
            _require((grid[name]==grid[name][:1,:]).all(), "irregular template axis: "+name)
        nm=int(n.sum())
        _require(nm+len(xyz)<=_MAX and nm*4+len(p)*280+255<=2**31,
                 "output exceeds v2 host pool")
        widths=np.array([32,64,128,256,512,768])
        trace=int((n+31)@widths[np.searchsorted(widths,m)])
        # Includes xyz, transformed points, descriptors, poses, scores,
        # results, maps, padded traceback storage and alignment gaps.
        required=(len(xyz)+nm)*12+len(p)*(48+96+280+4)+8*nm+trace+7*255
        _require(required<=12*2**30, "split batch to fit v2 workspace")
        self.bank,self.pairs,self.nq,self.nt=xyz,p,nq,nt
        self.q_rows=_ids(np.arange(nq) if q_rows is None else q_rows,nq,"query")
        self.tpl_rows=_ids(np.arange(nt) if tpl_rows is None else tpl_rows,nt,"template")
        self.source,self.source_sha256=str(source),source_sha256
        self.map_entries,self.cells=nm,int(n@m)
        h=hashlib.sha256()
        for arr in (np.array([nq,nt,len(xyz)],"<i8"),xyz,p,
                    np.asarray(self.q_rows,"<i8"),np.asarray(self.tpl_rows,"<i8")):
            h.update(memoryview(arr).cast("B"))
        self.input_sha256=h.hexdigest()
        self._sealed=True

    def single(self,i):
        _require(type(i) is int and 0<=i<self.nq,"query index out of range")
        return GeometryBatch(self.bank,self.pairs[i*self.nt:(i+1)*self.nt],1,
                             q_rows=[self.q_rows[i]],tpl_rows=self.tpl_rows,
                             source=f"{self.source}#query={i}",source_sha256=self.source_sha256)

def _from_panel(z,source,sha):
    fields=("q_coords","q_off","q_scales","q_rows","tpl_coords","tpl_off","tpl_rows")
    _require(all(k in z for k in fields),"missing coordinates, offsets, scales or row IDs")
    q,qo,scale,qr,t,to,tr=[np.asarray(z[k]) for k in fields]
    axes=[]
    for coords,offsets,rows,limit in ((q,qo,qr,8192),(t,to,tr,768)):
        _require(coords.ndim==2 and coords.shape[1]==3 and coords.dtype==np.dtype("<f4")
                 and 0<len(coords)<=_MAX,"expected FP32 compact xyz")
        _require(offsets.ndim==1 and len(offsets)>1 and offsets.dtype.kind in "iu" and
                 offsets[0]==0 and offsets[-1]==len(coords) and offsets.max()<=len(coords)
                 and offsets.min()>=0 and rows.shape==(len(offsets)-1,), "invalid compact offsets")
        off=offsets.astype("i8")
        sizes=np.diff(off)
        _require(sizes.min()>=3 and sizes.max()<=limit, "invalid compact lengths")
        axes.append((off,sizes))
    nq,nt=len(qr),len(tr)
    _require(scale.dtype==np.dtype("<f4") and scale.shape==(nq,), "expected FP32 query scales")
    _require(nq*nt<1_000_000 and q.nbytes+t.nbytes<=2**30,"panel too large")
    pairs=np.empty((nq,nt),PAIR)
    pairs["q"]=axes[0][0][:-1,None]
    pairs["t"]=axes[1][0][:-1]+len(q)
    pairs["n"]=axes[0][1][:,None]
    pairs["m"]=axes[1][1]
    pairs["scale"]=scale[:,None]
    return GeometryBatch(np.concatenate((q,t)),pairs.ravel(),nq,q_rows=qr,tpl_rows=tr,
                         source=source,source_sha256=sha)

def prepare_panel(panel_npz_or_batch):
    """Materialize and validate once for repeated calls. No cached answers."""
    x=panel_npz_or_batch
    if type(x) is GeometryBatch:
        return x
    if isinstance(x,(str,os.PathLike)):
        path=Path(x).resolve(strict=True)
        with path.open("rb") as file:
            h=hashlib.sha256()
            for chunk in iter(lambda:file.read(1<<20),b""):
                h.update(chunk)
            file.seek(0)
            with np.load(file,allow_pickle=False) as z:
                return _from_panel(z,str(path),h.hexdigest())
    if isinstance(x,Mapping):
        if "bank" in x:
            _require(x.get("mode",2)==2 and "pairs" in x and "nq" in x,"invalid geometry batch")
            return GeometryBatch(x["bank"],x["pairs"],x["nq"],
                                 q_rows=x.get("q_rows"),tpl_rows=x.get("tpl_rows"))
        return _from_panel(x,"arrays",None)
    if all(hasattr(x,k) for k in ("bank","pairs","nq")) and getattr(x,"mode",2)==2:
        return GeometryBatch(x.bank,x.pairs,x.nq,q_rows=getattr(x,"q_rows",None),
                             tpl_rows=getattr(x,"tpl_rows",None))
    raise TypeError("expected an NPZ path, named panel arrays or a mode 2 batch")

class GeometryLeaseError(RuntimeError):
    """A live lease blocks mutation, or a previously borrowed object expired."""


class _LeasedArray:
    """A guarded array facade. Never export raw pointers or an unguarded buffer.

    Slices stay leased. Conversion to an ordinary ndarray is an explicit
    lifetime boundary: NumPy gets a detached copy, read-only by default.
    """
    __slots__=("_lease","_array")

    def __init__(self,view,array):
        self._lease=view
        self._array=array

    def _get(self):
        self._lease._check()
        return self._array

    @property
    def shape(self):return self._get().shape
    @property
    def dtype(self):return self._get().dtype
    @property
    def size(self):return self._get().size
    @property
    def ndim(self):return self._get().ndim
    @property
    def nbytes(self):return self._get().nbytes
    @property
    def flags(self):
        return self._get().view().flags

    def __len__(self):return len(self._get())

    def __getitem__(self,key):
        value=self._get()[key]
        if isinstance(value,np.ndarray):
            return _LeasedArray(self._lease,value)
        if isinstance(value,np.void):
            return value.copy()
        return value

    def __setitem__(self,key,value):
        self._lease._check()
        raise ValueError("read-only GeometryV1 lease")

    def __array__(self,dtype=None,copy=None):
        if copy is False:
            raise GeometryLeaseError("cannot export raw borrowed memory")
        a=self._get().copy()
        if dtype is not None:
            a=a.astype(dtype,copy=False)
        a.flags.writeable=False
        return a

    def copy(self):return self._get().copy()
    def tolist(self):
        # Structured rows can contain ndarray views, even inside a Python list.
        a=self._get()
        return (a.copy() if a.dtype.fields else a).tolist()
    def tobytes(self):return self._get().tobytes()

    def sha256(self):
        a=self._get()
        return hashlib.sha256(memoryview(np.ascontiguousarray(a)).cast("B")).hexdigest()


class BorrowedGeometryView(Mapping):
    """Read-only mapping of GeometryV1 arrays valid inside search_borrowed()."""
    __slots__=("_engine","_generation","_arrays","_provenance","_timings")
    def __init__(self,engine,arrays,provenance,timings):
        self._engine=engine
        self._generation=engine.generation
        self._arrays=arrays
        self._provenance=MappingProxyType(provenance)
        self._timings=MappingProxyType(timings)
        for a in arrays.values():
            a.flags.writeable=False

    def _check(self):
        e=self._engine
        e._owner_check()
        if self._arrays is None or e.closed or e._active!=self._generation or e.generation!=self._generation:
            raise GeometryLeaseError("expired geometry view")

    @property
    def generation(self):
        return self._generation

    @property
    def provenance(self):
        self._check()
        return self._provenance

    @property
    def timings_ms(self):
        self._check()
        return self._timings

    @property
    def arrays(self):
        self._check()
        return self

    @property
    def data(self):
        self._check()
        return self

    def __getitem__(self,name):
        self._check()
        if name=="provenance":return self._provenance
        if name=="timings_ms":return self._timings
        return _LeasedArray(self,self._arrays[name])

    def __getattr__(self,name):
        if name in ("result","paths","cuts","best_tm","order","history"):
            try:return self[name]
            except KeyError:pass
        raise AttributeError(name)

    def __iter__(self):
        self._check()
        return iter(tuple(self._arrays))

    def __len__(self):
        self._check()
        return len(self._arrays)

    def copy(self):
        self._check()
        start=time.perf_counter_ns()
        data={k:v.copy() for k,v in self._arrays.items()}
        times=dict(self._timings,copy_ms=_ms(start))
        times["wall_ms"]+=times["copy_ms"]
        data.update(provenance=dict(self._provenance,ownership="owned"),timings_ms=times)
        return data


def probe_cuda_available() -> tuple[bool,str]:
    """Explicit device probe. No implicit probe during import or CPU requests."""
    visible=os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None and visible.strip()!="0":
        return False,"CUDA_VISIBLE_DEVICES must select only device 0"
    try:
        cuda=ct.CDLL("libcuda.so.1")
        device,major,minor=ct.c_int(),ct.c_int(),ct.c_int()
        if cuda.cuInit(0) or cuda.cuDeviceGet(ct.byref(device),0):
            return False,"CUDA device 0 unavailable"
        if cuda.cuDeviceComputeCapability(ct.byref(major),ct.byref(minor),device):
            return False,"cannot query compute capability"
        arch=f"sm_{major.value}{minor.value}"
        return arch=="sm_89","CUDA device 0 / "+arch
    except (OSError,AttributeError) as exc:
        return False,str(exc)


def _library_path(name,lib_dir):
    env=os.environ.get("ULTRA_RTBM_LIB_DIR") or os.environ.get("ULTRA_RTBM_GEOM_LIB_DIR")
    if lib_dir is not None or env:
        base=Path(lib_dir if lib_dir is not None else env)
        choices=[base/name]
    else:
        choices=[_HERE/name,_HERE/"lib"/name]
        choices.extend(root/"phase2_exec"/"track2a_cuda_v2"/name for root in list(_HERE.parents)[:5])
    for path in choices:
        if path.is_file():
            if _sha(path)!=_SHA[name]:
                raise ValueError("unexpected frozen library digest: "+str(path))
            return path.resolve()
    raise FileNotFoundError(f"{name} not found. Specify lib_dir or ULTRA_RTBM_LIB_DIR")


def _load(gpu,lib_dir):
    name="librigid_gpu.so" if gpu else "librigid_cpu.so"
    path=_library_path(name,lib_dir)
    lib=ct.CDLL(str(path))
    i,p=ct.c_int,ct.c_void_p
    if gpu:
        lib.ua_create.argtypes=[i]
        lib.ua_create.restype=p
        lib.ua_destroy.argtypes=[p]
        lib.ua_destroy.restype=i
        lib.ua_error.argtypes=[]
        lib.ua_error.restype=ct.c_char_p
        lib.geom_gpu.argtypes=[p,i,p,i,p,ct.POINTER(p),ct.POINTER(p),p,ct.POINTER(_Stats)]
        lib.geom_gpu.restype=i
        lib.fit_gpu.argtypes=[p,i,p,p,p,p,p]
        lib.fit_gpu.restype=i
    else:
        # Check the actual resolved scalar dependency, including LD_LIBRARY_PATH.
        deps={Path(line.split(None,5)[-1]) for line in Path("/proc/self/maps").read_text().splitlines()
              if line.endswith("/affine_ref.so")}
        _require(len(deps)==1 and _sha(next(iter(deps)))==_SHA["affine_ref.so"],
                 "missing or ambiguous frozen affine_ref.so")
        lib.geom_cpu.argtypes=[i,p,i,p,p,p,p,i]
        lib.geom_cpu.restype=i
        lib.fit_cpu.argtypes=[i,p,p,p,p,p]
        lib.fit_cpu.restype=i
    return lib,path


class GeometryEngine:
    """One owner thread, one native context. Use separate engines after spawn."""

    def __init__(self,backend="auto",lib_dir=None,mode="deterministic"):
        start=time.perf_counter_ns()
        _require(mode=="deterministic","GeometryV1 requires deterministic mode")
        _require(backend in ("auto","cpu4","cuda"),"unknown geometry backend")
        _require(sys.byteorder=="little" and ct.sizeof(ct.c_void_p)==8 and
                 PAIR.itemsize==20 and RESULT.itemsize==280,"unsupported v2 ABI")
        self._thread=threading.current_thread()
        self._pid=os.getpid()
        self._active=None
        self._generation=0
        self._closed=True
        self._context=None
        self.requested_backend=backend
        self.mode=mode
        self.fallback_reason=None
        self._backend="cpu4"
        if backend!="cpu4":
            ok,message=probe_cuda_available()
            if ok:
                try:
                    self._lib,self._path=_load(True,lib_dir)
                    self._context=self._lib.ua_create(1)
                    if not self._context:
                        raise RuntimeError(self._error())
                    self._backend="cuda"
                except (OSError,RuntimeError,AttributeError) as exc:
                    if backend=="cuda":raise
                    self.fallback_reason=str(exc)
            elif backend=="cuda":
                raise RuntimeError(message)
            else:
                self.fallback_reason=message
        if self.backend=="cpu4":
            self._lib,self._path=_load(False,lib_dir)
        self._closed=False
        self.init_ms=_ms(start)
        self.last_stats={}

    @property
    def generation(self):return self._generation

    @property
    def closed(self):return self._closed

    @property
    def backend(self):return self._backend

    def _error(self):
        return (self._lib.ua_error() or b"GPU context failure").decode("utf8","replace")

    def _owner_check(self):
        if self._pid!=os.getpid() or threading.current_thread() is not self._thread:
            raise GeometryLeaseError("geometry engine belongs to another thread or process")

    def _idle(self):
        self._owner_check()
        if self._active is not None:
            raise GeometryLeaseError("active lease blocks reuse, growth and close")
        if self.closed:raise GeometryLeaseError("engine closed")

    def __enter__(self):
        self._idle()
        return self

    def __exit__(self,*exc):
        self.close()

    def close(self):
        if self.closed:return
        self._idle()
        if self._context:
            if self._lib.ua_destroy(self._context):
                raise RuntimeError(self._error())
            self._context=None
        self._closed=True

    def __del__(self):
        if getattr(self,"_context",None) and self._pid==os.getpid() and self._active is None:
            self._lib.ua_destroy(self._context)
            self._context=None

    def grow(self,panel_npz_or_batch):
        """Prewarm the native pools with the requested shape using a real search."""
        self._idle()
        with self.search_borrowed(panel_npz_or_batch):
            return dict(self.last_stats)

    def _compute(self,batch,audit):
        count,nm=len(batch.pairs),batch.map_entries
        cuts=np.empty(count+1,"<i8")
        cuts[0]=0
        np.cumsum(batch.pairs["n"],dtype="i8",out=cuts[1:])
        history=np.empty((12,nm),"<i4") if audit else None
        args=(len(batch.bank),_ptr(batch.bank),count,_ptr(batch.pairs))
        clock=time.perf_counter_ns()
        self.last_stats={}
        if self.backend=="cuda":
            out,maps,stats=ct.c_void_p(),ct.c_void_p(),_Stats()
            if self._lib.geom_gpu(self._context,*args,ct.byref(out),ct.byref(maps),
                                  _ptr(history),ct.byref(stats)):
                raise RuntimeError(self._error())
            result=np.ctypeslib.as_array((ct.c_ubyte*(count*280)).from_address(out.value)).view(RESULT)
            paths=np.ctypeslib.as_array((ct.c_int32*nm).from_address(maps.value))
            self.last_stats={k:getattr(stats,k) for k in _TIMES+_COUNTS}
        else:
            result=np.empty(count,RESULT)
            paths=np.empty(nm,"<i4")
            if self._lib.geom_cpu(*args,_ptr(result),_ptr(paths),_ptr(history),4):
                raise ValueError("native CPU geometry rejected batch")
        native_ms=_ms(clock)
        best=result["tm"][np.arange(count),result["best"]]
        if not np.isfinite(best).all():
            raise ArithmeticError("invalid fitted score")
        order=np.argsort(-best.reshape(batch.nq,batch.nt),axis=1,kind="stable")
        arrays=dict(result=result,paths=paths,cuts=cuts,best_tm=best,order=order)
        if audit:arrays["history"]=history
        return arrays,native_ms

    @contextmanager
    def search_borrowed(self,panel_npz_or_batch,*,audit=False):
        self._idle()
        start=time.perf_counter_ns()
        self._generation+=1
        self._active=self._generation
        view=None
        try:
            batch=prepare_panel(panel_npz_or_batch)
            prepare_ms=_ms(start)
            arrays,native_ms=self._compute(batch,audit)
            provenance=dict(contract="GeometryV1",mode=self.mode,backend=self.backend,
                            requested_backend=self.requested_backend,resolved_backend=self.backend,
                            fallback_reason=self.fallback_reason,library=str(self._path),
                            library_sha256=_SHA[self._path.name],input_sha256=batch.input_sha256,
                            source=batch.source,source_sha256=batch.source_sha256,
                            q_rows=batch.q_rows,tpl_rows=batch.tpl_rows,queries=batch.nq,
                            templates=batch.nt,pairs=len(batch.pairs),dp_cells=12*batch.cells,
                            map_entries=batch.map_entries,poses=4,iterations=3,audit=bool(audit),
                            path_index="zero-based compact template index, -1 unmatched",
                            ownership="borrowed",generation=self.generation)
            if self.backend=="cpu4":provenance["affine_sha256"]=_SHA["affine_ref.so"]
            times=dict(prepare_ms=prepare_ms,native_ms=native_ms,copy_ms=0.0,
                       **{k:v for k,v in self.last_stats.items() if k in _TIMES})
            view=BorrowedGeometryView(self,arrays,provenance,times)
            times["wall_ms"]=_ms(start)
            yield view
        finally:
            if view is not None:view._arrays=None
            self._active=None

    def search_copy(self,panel_npz_or_batch,*,audit=False):
        start=time.perf_counter_ns()
        with self.search_borrowed(panel_npz_or_batch,audit=audit) as view:
            data=view.copy()
        data["timings_ms"]["wall_ms"]=_ms(start)
        return data
