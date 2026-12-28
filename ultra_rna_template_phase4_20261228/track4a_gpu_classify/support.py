"""Frozen comparison tools and protocol. No CUDA access during import."""
from locked import HERE,AUDIT,verify,now
import sys,os,time,json,hashlib,resource
from pathlib import Path
import numpy as np
mf=json.loads((AUDIT/'PHASE4_FROZEN_MANIFEST.json').read_text())
base=mf["reference_baselines"]
P3=Path(base['integrated_pkg_v03'])
CACHE=Path(base['default_mmap_dev'])
A=Path(base['phase1_A_1w'])
MANIFEST=P3.parent/'audit'/'PHASE3_FROZEN_MANIFEST.json'
sys.path.insert(0,str(P3))
def no_gpu():
    m=Path('/proc/self/maps').read_text()
    assert not any(name in m for name in ('libcuda.so','libcudart','libtorch','libclassify4.so'))
    assert 'torch' not in sys.modules
no_gpu()
from ultra_rtbm import RTBMEngine
from ultra_rtbm.assets import digest
import gpu_classify_adapter as adapter
no_gpu()
def make(out,workers=1):
    return RTBMEngine(manifest=MANIFEST,out_dir=out,workers=workers)
def save(path,item):
    with Path(path).open("x")as fd:json.dump(item,fd,indent=2,sort_keys=True,allow_nan=False);fd.write("\n")
def jsonl(path,data):
    with Path(path).open('a')as f:
        print(json.dumps(data,sort_keys=True,allow_nan=False),file=f,flush=True)
def compare(where,items,deep=True):
    where=Path(where)
    fields=set();elements=files=maps=0
    for a in items:
        row=str(a['row'])
        for ext in ('.evidence.npz','.npz','.json'):
            name=row+ext
            new=where/name
            old=A/name
            equal=digest(new)==digest(old)
            if deep and ext!='.json':
                with np.load(new,allow_pickle=False)as x,np.load(old,allow_pickle=False)as y:
                    assert x.files==y.files
                    for k in x.files:
                        p=x[k];q=y[k]
                        assert (p.shape,p.dtype)==(q.shape,q.dtype) and p.tobytes()==q.tobytes(),(name,k,p.dtype,p.shape)
                        elements+=p.size
                        fields.add((ext,k))
                        if k=='pair_map':maps+=p.size
            assert equal,name
            files+=1
    result=dict(files=files,keys=len(items),fields=len(fields),elements=elements,paths=maps,deep=deep)
    if deep and len(items)==60:
        assert (files,len(fields),elements,maps)==(180,37,9754681,5935951),result
    return result
