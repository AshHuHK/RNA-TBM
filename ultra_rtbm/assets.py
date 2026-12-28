"""Explicit assets, verified before execution. No upstream setup scripts or data discovery."""
from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json, os, sys, platform, time
from pathlib import Path
from contextlib import contextmanager
from typing import Literal

P1 = "4102e1bece975dd346a05e94d43257c945b45645597432ce00db680ba01033ec"
P2 = "e9c1a50aa960bd7fa1ffd2626de20ab11af319cfb271f4d156be1347a09e558d"
P3 = "22c94bc4508e5e25309dece79266d88787a6286f3c87a27e74114ac273095d7b"
CORE_KEYS = ("phase1/audit/affine_ref.so","phase1/track2/libavx512.so","phase2/track2b/pair_c2f_exact.so")
now = time.perf_counter
def load(p):
    return json.loads(Path(p).read_bytes())

def save(p,obj):
    Path(p).write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n')

def digest(path):
    h=sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''):
            h.update(chunk)
    return h.hexdigest()

def signature(obj):
    return sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def verify(path,expected):
    if digest(path)!=expected:
        raise ValueError(f"asset checksum mismatch: {path}")
    return expected

def sha(seq):
    return sha256(seq.encode('ascii')).hexdigest()

class StageTracer:
    def __init__(self):
        self.s={}
    @contextmanager
    def span(self,name):
        t=now()
        try:
            yield
        finally:
            self.s[name]=self.s.get(name,0.)+(now()-t)

@dataclass(frozen=True)
class Config:
    manifest: Path | str | None = None
    out_dir: Path | str = "runs"
    workers: Literal[1,4] = 4
    cache_dir: Path | str | None = None
    reuse_q: bool = True
    lib_dir: Path | str | None = None
    pack_options: str | None = None

class Assets:
    def __init__(self,path=None):
        if not __debug__:
            raise RuntimeError("checks require enabled Python assertions")
        p=path or os.environ.get("ULTRA_RTBM_MANIFEST")
        if not p:
            raise ValueError("provide --manifest or ULTRA_RTBM_MANIFEST")
        self.path=Path(p).resolve()
        self.hash=verify(self.path,P3)
        self.manifest=load(self.path)
        self.pins=self.manifest["pinned_artifacts"]
        def root(name,key,levels):
            return Path(os.getenv("ULTRA_RTBM_"+name,Path(self.pins[key]["path"]).parents[levels])).resolve()
        self.M=root("M2","M2/rfam/Rfam.cm",1)
        self.TBM=Path(os.getenv("ULTRA_RTBM_TBM",self.M.parents[1]/"work_tbm_upperbound_20261225/scripts")).resolve()
        self.RB=root("RF2NA","RF2NA/cmscan",0)
        self.p1=root("PHASE1","phase1/audit/PHASE1_FROZEN_MANIFEST.json",1)
        self.p2=root("PHASE2","phase2/audit/PHASE2_FROZEN_MANIFEST.json",1)
        self.AUD=self.p1/"audit"
        self.AUD2=self.p2/"audit"
        self.PROJ=self.AUD/"frozen_inputs"
        self.W2=self.p2/"track2b_e2e_and_rfam"
        self.AVX=self.p1/"track2_cuda_affine/libavx512.so"
        self.pair=self.W2/"pair_c2f_exact.so"
        m1=self.AUD/"PHASE1_FROZEN_MANIFEST.json"
        m2=self.AUD2/"PHASE2_FROZEN_MANIFEST.json"
        self.checked={"manifest":self.hash,"phase1":verify(m1,P1),"phase2":verify(m2,P2)}
        self.m1,self.m2=load(m1),load(m2)
        self.tools={}
        self.abi=dict(python=sys.version.split()[0],machine=platform.machine(),endian=sys.byteorder,
                      system=platform.system(),libc=platform.libc_ver(),native_abi="exact_init(sizeof(Template),sizeof(Query))")
    def attest(self,key,p,h,tool=False):
        self.checked[key]=verify(p,h)
        if tool:
            self.tools[key]=dict(path=str(p),sha256=h)
    def search(self,native=True):
        for key,h in self.m1['source_hashes'].items():
            ns,rel=key.split('/',1)
            if rel.startswith("prior/"):
                continue
            p={"M2":self.M,"TBM":self.TBM,"audit":self.AUD}[ns]/rel
            self.attest(key,p,h,p.suffix=='.so')
        for rel,h in self.m1['projected_hashes'].items():
            if not rel.startswith('frozen_inputs/mode2'):
                self.attest(rel,self.AUD/rel,h)
        for q in load(self.PROJ/'dev60_manifest.json')['queries']:
            if sha(q['seq'])!=q['seq_sha256']:
                raise ValueError("bad query")
            rel='prior/mono/'+q['seq_sha256']+'.npz'
            self.attest(rel,self.M/rel,q['mono_sha256'])
        if native:
            for key,p in zip(CORE_KEYS[1:],(self.AVX,self.pair)):
                self.attest(key,p,self.pins[key]['sha256'],True)
            import numpy as np
            features=getattr(np.core._multiarray_umath,"__cpu_features__",{})
            if not all(features.get(k,False) for k in ('AVX512F','AVX512BW')):
                raise RuntimeError("cpu-exact requires AVX512F/BW")
    def rfam(self,name):
        if name not in ("dev60","dev240"):
            raise ValueError("only the certified dev60 or dev240 panel is accepted")
        for k,h in self.m2["pinned_tools_and_dbs"].items():
            ns,rel=k.split('/',1)
            if ns=="M2" or (ns=="RF2NA" and rel in ('cmscan','cmalign','cmfetch')):
                self.attest(k,(self.M if ns=="M2" else self.RB)/rel,h,ns=="RF2NA")
        rel='frozen_inputs/'+name+'_rfam.fa'
        self.attest(rel,self.AUD2/rel,self.m2['phase2_projected_hashes'][rel])
        rel='frozen_inputs/dev2171_rfam_pp.json'
        self.attest(rel,self.AUD/rel,self.m1['projected_hashes'][rel])
    def record(self):
        import numpy as np
        return dict(abi=dict(self.abi,numpy=np.__version__),tool_hashes=self.tools,
                    validated_inputs=dict(self.checked),input_digest=signature(self.checked))

