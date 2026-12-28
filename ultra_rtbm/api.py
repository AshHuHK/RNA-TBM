"""Typed API and atomic run-level provenance. CPU and geometry are independent engines."""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, Sequence
from contextlib import contextmanager
import datetime, json, os, uuid
from .assets import Assets, Config, StageTracer, digest, now, signature

@dataclass(frozen=True)
class Handle:
    directory:Path
    manifest:dict
    @property
    def run_id(self):return self.manifest['run_id']

@dataclass(frozen=True)
class FullEvidenceV1(Handle):
    records:list[dict]

@dataclass(frozen=True)
class StandardV1(Handle):
    records:list[dict]
    arrays:dict[str,dict]

@dataclass(frozen=True)
class RfamEvidenceV1(Handle):
    stats:dict

@dataclass(frozen=True)
class CacheManifestV1(Handle):
    stats:dict

@dataclass(frozen=True)
class InspectReportV1(Handle):
    stats:dict

def full_files(result:FullEvidenceV1)->list[Path]:
    if type(result) is not FullEvidenceV1 or result.manifest['contract']!='FullEvidenceV1':
        raise TypeError("full evidence required")
    return [result.directory/(str(row['row'])+'.evidence.npz') for row in result.records]

class Run:
    def __init__(self,cfg,contract,mode,backend):
        self.clock=now()
        self.trace=StageTracer()
        uid=uuid.uuid4().hex
        self.out=Path(cfg.out_dir).resolve()/uid
        self.out.mkdir(exist_ok=False,parents=True)
        self.info=dict(run_id=uid,schema="RTBMRunV1",contract=contract,mode=mode,
                       requested_backend=backend,fallback_reason=None,
                       created_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
    def finish(self,resolved_backend,assets,outputs,**meta):
        self.info.update(assets.record())
        self.info.update(meta,resolved_backend=resolved_backend,outputs=outputs,output_digest=signature(outputs),
                         stages_s=self.trace.s,elapsed_before_commit_s=now()-self.clock)
        p=self.out/'.manifest.pending'
        with p.open("x") as f:
            json.dump(self.info,f,ensure_ascii=False,allow_nan=False,sort_keys=True,indent=2)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(p,self.out/'run_manifest.json')
        return self.info

class RTBMEngine:
    """Use from a single host thread with single-threaded BLAS. Close before changing device context."""
    def __init__(self,config:Config|None=None,*,use_default_cache:bool=True,**kwargs):
        if type(use_default_cache)!=bool:raise TypeError("use_default_cache must be boolean")
        self._use_default_cache=use_default_cache
        if config is not None and kwargs:
            raise TypeError("use a Config or keyword arguments")
        self.config=config if config is not None else Config(**kwargs)
        if not isinstance(self.config,Config) or type(self.config.workers)!=int or self.config.workers not in (1,4):
            raise ValueError("workers must be 1 or 4")
        if type(self.config.reuse_q)!=bool:raise ValueError("reuse_q must be boolean")
        self._session=self._dispatch=self._geo=None
        self._gpu=False
        self._gpu_lib_dir=None
        self._slot=0
        self._closed=False
        self.last_manifest=None
    def _check(self):
        if self._closed:raise RuntimeError("engine is closed")
    def __enter__(self):
        self._check()
        return self
    def __exit__(self,*exc):
        self.close()
    def _retire_search(self):
        if self._dispatch is not None:
            self._dispatch.close()
            self._dispatch=None
        self._session=None
        self._gpu=False
        self._gpu_lib_dir=None
        self._slot=0
    def close(self):
        if self._geo is not None:
            self._geo.close()
            self._geo=None
        self._retire_search()
        self._closed=True
    def _assets(self):
        return Assets(self.config.manifest)
    def _prepare(self,backend):
        from .search import Session
        if self._geo is not None:
            self._geo.close()
            self._geo=None
        if self._session is None or self._session.backend!=backend:
            self._retire_search()
            assets=self._assets()
            cfg=self.config
            if backend=="cpu-exact" and cfg.cache_dir is None and self._use_default_cache:
                # The trusted Phase 3 manifest names the single authorized publisher.
                # Resolve relative to the manifest, including after a project relocation.
                owner=Path(assets.manifest["sole_writers"]["track3b_codex2"]).name
                location=assets.path.parent.parent/owner/"mmap_dev"
                if location.is_symlink():
                    raise ValueError("default cache must be a real directory")
                if location.exists():
                    if digest(location/"manifest.json")!="ae126a33e2b0ca025674a4e1c55c3e422aeef27745378b0b385e33a4736cfd65":
                        raise ValueError("default cache identity mismatch")
                    cfg=replace(cfg,cache_dir=location)
            self._session=Session(cfg,assets,backend)
        return self._session
    def _search(self,kind,keys,mode,backend,export):
        self._check()
        if mode!="exact" or backend not in ("auto","cpu-exact","cpu-ref","cuda-exact"):
            raise ValueError("invalid exact search backend or mode")
        if kind not in ("full_evidence","std_only"):
            raise ValueError("explicit full_evidence or std_only required")
        if backend=="cuda-exact":
            from .gpu_classify_adapter import GPUDispatch,_path,CACHE_SHA,_backend
            _backend(kind,mode)
            if self._dispatch is not None and not self._gpu:
                self._retire_search()
            run=Run(self.config,"FullEvidenceV1",mode,backend)
            from .search import finalize
            with run.trace.span("prepare"):
                session=self._prepare("cpu-exact")
                lib_dir=self.config.lib_dir or os.environ.get("ULTRA_RTBM_CLASSIFY_LIB_DIR") or (session.assets.p2.parent/"phase4_exec/track4a_gpu_classify")
                if not self._gpu:
                    self._dispatch=GPUDispatch(self.config.workers,[session],lib_dir=lib_dir)
                    self._gpu=True
                    self._gpu_lib_dir=lib_dir
                indices=session.indices(keys)
                d=self._dispatch
            with run.trace.span("execute"):
                rows,work_s,peaks=d.run(0,kind,indices,run.out)
            with run.trace.span("validate_and_output"):
                records,arrays,hashes=finalize(session,indices,kind,rows,run.out,export)
            manifest=run.finish(backend,session.assets,hashes,workers=d.n,requested_workers=d.requested,
                    setup=session.setup,rss_peak_kib=peaks,reuse_q=self.config.reuse_q,
                    query_keys=[r['key']for r in records],worker_s=work_s,
                    scheduling="dynamic" if d.n>1 else "static",
                    cache_dir=str(session.config.cache_dir) if session.config.cache_dir else None,
                    cache_source=("explicit" if self.config.cache_dir else
                                  "accepted_default" if session.config.cache_dir else "none"),
                    mmap_manifest_sha256=CACHE_SHA,resources=d.peaks,
                    gpu_libs={k:digest(_path(k,self._gpu_lib_dir)) for k in ("libclassify4.so","libfinish4.so")})
            self.last_manifest=manifest
            return FullEvidenceV1(run.out,manifest,records)
        if self._gpu:
            raise RuntimeError("use a fresh CPU process for a CPU worker pool")
        from .pack_opt_adapter import parse
        if self.config.pack_options is not None and parse(self.config.pack_options) and (kind!="full_evidence" or backend=="cpu-ref"):
            raise ValueError("pack optimization requires full_evidence and an optimized backend")
        cls=FullEvidenceV1 if kind=="full_evidence" else StandardV1
        run=Run(self.config,cls.__name__,mode,backend)
        from .search import Dispatch,finalize
        resolved="cpu-exact" if backend=="auto" else backend
        with run.trace.span("prepare"):
            session=self._prepare(resolved)
            indices=session.indices(keys)
            if self._dispatch is None:
                self._dispatch=Dispatch(self.config.workers,[session])
        with run.trace.span("execute"):
            rows,work_s,peaks=self._dispatch.run(self._slot,kind,indices,run.out)
        with run.trace.span("validate_and_output"):
            records,arrays,hashes=finalize(session,indices,kind,rows,run.out,export)
        manifest=run.finish(resolved,session.assets,hashes,workers=self.config.workers,setup=session.setup,
                rss_peak_kib=peaks,reuse_q=self.config.reuse_q and cls is FullEvidenceV1,
                pack_options=list(session.parts) if cls is FullEvidenceV1 else [],
                query_keys=[r['key']for r in records],worker_s=work_s,
                scheduling='dynamic' if cls is FullEvidenceV1 and self.config.workers==4 else 'static',
                cache_dir=str(session.config.cache_dir) if session.config.cache_dir else None,
                cache_source=("explicit" if self.config.cache_dir else
                              "accepted_default" if session.config.cache_dir else "none"))
        self.last_manifest=manifest
        if cls is StandardV1:return cls(run.out,manifest,records,arrays)
        return cls(run.out,manifest,records)
    def search_full(self,keys:Sequence[str]|None=None,*,mode:Literal["exact"]="exact",backend="auto")->FullEvidenceV1:
        return self._search("full_evidence",keys,mode,backend,False)
    def search_std(self,keys:Sequence[str]|None=None,*,mode:Literal["exact"]="exact",backend="auto",export=False)->StandardV1:
        return self._search("std_only",keys,mode,backend,export)
    def rfam(self,panel:Literal["dev60","dev240"],*,mode:Literal["exact"]="exact",backend="auto",schedule:Literal["static","dynamic"]|None=None)->RfamEvidenceV1:
        self._check()
        if mode!="exact" or backend not in ("auto","infernal-cpu") or panel not in ("dev60","dev240"):
            raise ValueError("invalid rfam panel, mode or backend")
        self._retire_search()
        run=Run(self.config,"RfamEvidenceV1",mode,backend)
        from . import rfam
        assets=self._assets()
        stats=rfam.execute(assets,panel,self.config.workers,run.out,run.trace,schedule)
        self.last_manifest=run.finish("infernal-cpu",assets,stats['hashes'],panel=panel,stats=stats,schedule=stats["schedule"],workers=self.config.workers)
        return RfamEvidenceV1(run.out,self.last_manifest,stats)
    def build_cache(self,directory:Path|str|None=None)->CacheManifestV1:
        self._check()
        self._retire_search()
        from . import cache
        run=Run(self.config,"CacheManifestV1",None,"cpu")
        assets=self._assets()
        with run.trace.span("publish"):
            report=cache.build(assets,directory or self.config.cache_dir)
        self.last_manifest=run.finish("cpu",assets,report)
        return CacheManifestV1(run.out,self.last_manifest,report)
    def inspect(self,*,verify_cache:bool=False)->InspectReportV1:
        self._check()
        if verify_cache and not self.config.cache_dir:raise ValueError("--cache-dir required")
        run=Run(self.config,"InspectReportV1",None,"cpu")
        assets=self._assets()
        from . import cache,reference,native
        with run.trace.span("search_assets"):
            assets.search()
            e=reference.engine(assets)
            native.bind(e)
            data=dict(rows=len(e.rows),queries=len(e.Q),exact_abi=True)
        if verify_cache:
            with run.trace.span("verify_cache"):
                maps,report=cache.read(e,self.config.cache_dir)
                data['cache']=report
                del maps
        with run.trace.span("rfam_assets"):
            assets.rfam('dev60')
            key="phase2/frozen_inputs/dev240_rfam.fa"
            assets.attest(key,assets.AUD2/'frozen_inputs/dev240_rfam.fa',assets.pins[key]['sha256'])
        self.last_manifest=run.finish("cpu",assets,data)
        return InspectReportV1(run.out,self.last_manifest,data)
    def _geometry(self,backend,mode):
        self._check()
        if mode!="deterministic" or backend not in ("auto","cpu4","cuda"):
            raise ValueError("invalid search3d backend or mode")
        from .geom3d_engine import adapter
        if self._geo is not None and self._geo.requested_backend!=backend:
            self._geo.close()
            self._geo=None
        if self._geo is None:
            self._retire_search()
            lib_dir=self.config.lib_dir or os.getenv("ULTRA_RTBM_LIB_DIR") or (self._assets().p2/"track2a_cuda_v2")
            self._geo=adapter().GeometryEngine(backend=backend,lib_dir=lib_dir,mode=mode)
        return self._geo
    def _record_geometry(self,run,geo,outputs,provenance,timings):
        from .geom3d_engine import adapter
        assets=self._assets()
        prov=dict(provenance)
        for key in ('q_rows','tpl_rows'):
            if hasattr(prov.get(key),'tolist'):prov[key]=prov[key].tolist()
        lib=Path(prov["library"])
        assets.tools["geometry"]={"path":str(lib),"sha256":prov["library_sha256"]}
        assets.tools["adapter"]={"path":str(adapter().__file__),"sha256":digest(adapter().__file__)}
        assets.checked["geometry_input"]=prov["input_sha256"]
        self.last_manifest=run.finish(geo.backend,assets,outputs,provenance=prov,timings_ms=dict(timings),
                                       fallback_reason=prov.get("fallback_reason"))
    @contextmanager
    def search3d_borrowed(self,panel,*,mode="deterministic",backend="auto",audit=False):
        """A generation-bound lease. Never keep references after exiting this context."""
        geo=self._geometry(backend,mode)
        run=Run(self.config,"GeometryV1",mode,backend)
        with geo.search_borrowed(panel,audit=audit) as view:
            run.trace.s["compute"]=view.timings_ms["wall_ms"]/1000.
            with run.trace.span("validate"):
                outputs={k:view[k].sha256() for k in view}
            self._record_geometry(run,geo,outputs,view.provenance,view.timings_ms)
            yield view
    def search3d(self,panel,*,mode:Literal["deterministic"]="deterministic",backend="auto",
                 audit=False,export=False)->dict[str,Any]:
        from .search import array_summary
        import numpy as np
        geo=self._geometry(backend,mode)
        run=Run(self.config,"GeometryV1",mode,backend)
        with run.trace.span("compute_copy"):
            result=geo.search_copy(panel,audit=audit)
        with run.trace.span("validate_and_output"):
            outputs=array_summary(result)
            if export:
                p=run.out/"geometry.npz"
                np.savez(p,**{k:result[k] for k in outputs})
                outputs["geometry.npz"]=digest(p)
        self._record_geometry(run,geo,outputs,result["provenance"],result["timings_ms"])
        return result

