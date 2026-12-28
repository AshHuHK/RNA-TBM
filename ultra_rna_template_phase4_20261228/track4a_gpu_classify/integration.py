"""Independent call-through to the unmodified frozen P3 session and pack."""
from ultra_rtbm import RTBMEngine,FullEvidenceV1
from ultra_rtbm.api import Run
from ultra_rtbm.search import finalize
from ultra_rtbm.assets import digest
from gpu_classify_adapter import GPUDispatch,_path,CACHE_SHA,_backend

class Engine4(RTBMEngine):
    """Test integration with explicit backend. Never auto-select an experimental path."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._gpu=False
    def _retire_search(self):
        super()._retire_search()
        self._gpu=False
    def _prepare(self,backend):
        if backend!='cuda-exact':
            if self._gpu:
                raise RuntimeError("use a fresh CPU process for a CPU worker pool")
            return super()._prepare(backend)
        if self._dispatch and not self._gpu:self._retire_search()
        s=super()._prepare('cpu-exact')
        if not self._gpu:
            self._dispatch=GPUDispatch(self.config.workers,[s])
            self._gpu=True
        return s
    def _search(self,kind,keys,mode,backend,export):
        if backend!='cuda-exact':
            return super()._search(kind,keys,mode,backend,export)
        self._check()
        _backend(kind,mode)
        run=Run(self.config,'FullEvidenceV1',mode,backend)
        with run.trace.span("prepare"):
            s=self._prepare(backend)
            indices=s.indices(keys)
            d=self._dispatch
        with run.trace.span("execute"):
            rows,work_s,peaks=d.run(0,kind,indices,run.out)
        with run.trace.span("validate_and_output"):
            records,arrays,hashes=finalize(s,indices,kind,rows,run.out,export)
        self.last_manifest=run.finish(backend,s.assets,hashes,workers=d.n,requested_workers=d.requested,
            setup=s.setup,rss_peak_kib=peaks,reuse_q=self.config.reuse_q,query_keys=[r['key']for r in records],
            worker_s=work_s,scheduling="dynamic" if d.n>1 else "static",
            cache_dir=str(s.config.cache_dir),cache_source="explicit"if self.config.cache_dir else "accepted_default",
            mmap_manifest_sha256=CACHE_SHA,resources=d.peaks,
            gpu_libs={k:digest(_path(k,None))for k in ("libclassify4.so","libfinish4.so")})
        return FullEvidenceV1(run.out,self.last_manifest,records)
