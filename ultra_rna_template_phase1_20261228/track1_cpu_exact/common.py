"""Local execution support. Only the manifest-approved subset is opened."""
import os, sys, json, hashlib, math, datetime as dt, resource, time, fcntl, functools
import traceback
from pathlib import Path
from contextlib import contextmanager
from multiprocessing.connection import Pipe
W=Path(__file__).resolve().parent
AUD=W.parent/'audit'
PROJ=AUD/'frozen_inputs'
M=W.parents[2]/'work_rna_tpl_m2_20261225/step1_pool_and_t3'
TBM=W.parents[2]/'work_tbm_upperbound_20261225/scripts'
os.sched_setaffinity(0,set(range(48,64))|set(range(112,128)))
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[k]='1'
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['TMPDIR']=str(W/'tmp')
(W/'tmp').mkdir(exist_ok=True)
import numpy as np
now=time.perf_counter
def utc(): return dt.datetime.now(dt.timezone.utc).isoformat()
def rss(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
def sha(s): return hashlib.sha256(s.encode('ascii')).hexdigest()
def digest(file):
    h=hashlib.sha256()
    with open(file,'rb') as f:
        for chunk in iter(lambda:f.read(4<<20),b''): h.update(chunk)
    return h.hexdigest()
def load(path): return json.loads(Path(path).read_bytes())
def save(path,obj):
    path=Path(path)
    path.write_text(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def append(file,obj):
    with open(W/file,'a') as f:
        f.write(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)+'\n')
MF=AUD/'PHASE1_FROZEN_MANIFEST.json'
assert __debug__ and digest(MF)=='4102e1bece975dd346a05e94d43257c945b45645597432ce00db680ba01033ec'
manifest=load(MF)
def verify():
    required=['M2/'+v for v in ['engine.py','pack.py','classify.py','compact.py','affine.cpp','pool/registry.json','pool/observed.npy','meta/input_pool.json','meta/deny.json','reranker_refit/dev_queries.json','reranker_refit/split.json','reranker_refit/LOCKED.json','reranker_refit/pairridge.json']]
    required+=['TBM/tbm_geometry_ext.py','TBM/tbm_metrics.py','audit/affine_ref.so']
    hashes={}
    for key in required:
        kind,sub=key.split('/',1)
        path={'M2':M,'TBM':TBM,'audit':AUD}[kind]/sub
        assert digest(path)==manifest['source_hashes'][key],key
        hashes[key]=manifest['source_hashes'][key]
    for key,val in manifest['projected_hashes'].items():
        assert digest(AUD/key)==val,key
        hashes['audit/'+key]=val
    for q in load(PROJ/'dev60_manifest.json')['queries']:
        assert q['seq_sha256']==sha(q['seq'])
        key='prior/mono/'+q['seq_sha256']+'.npz'
        assert digest(M/key)==q['mono_sha256']
        hashes['M2/'+key]=q['mono_sha256']
    return hashes

@contextmanager
def locked(stage):
    path=AUD/'TIMING_LOCK'
    assert str(path)==manifest['timing_lockfile']
    print(utc(),'waiting for lock',stage,flush=True)
    with path.open('rb') as fd:
        fcntl.flock(fd.fileno(),fcntl.LOCK_EX)
        row=dict(stage=stage,pid=os.getpid(),start=utc(),lock=str(path))
        print(row,flush=True)
        try:
            yield
            row['ok']=True
        finally:
            row['end']=utc()
            append('locks.jsonl',row)
            print(row,flush=True)
            fcntl.flock(fd.fileno(),fcntl.LOCK_UN)

class Workers:
    """Persistent single-threaded workers without pool/queue support threads."""
    def __init__(self,n,fn):
        assert n in (1,4)
        self.fn=fn
        self.n=n
        self.kids=[]
        if n==1:return
        for i in range(n):
            a,b=Pipe()
            pid=os.fork()
            if not pid:
                a.close()
                for _,c in self.kids:c.close()
                try:
                    while True:
                        task=b.recv()
                        if task is None:break
                        try:
                            ans=fn(task)
                            b.send((True,ans,rss()))
                        except BaseException:
                            b.send((False,traceback.format_exc(),rss()))
                except EOFError:pass
                finally:os._exit(0)
            b.close()
            self.kids.append((pid,a))
    def run(self,cmds):
        assert len(cmds)==self.n
        t=now()
        if self.n==1:
            out=[self.fn(cmds[0])]
            peaks=[rss()]
        else:
            for (_,a),arg in zip(self.kids,cmds):a.send(arg)
            res=[c.recv() for _,c in self.kids]
            for ok,r,_ in res:
                if not ok:raise RuntimeError(r)
            out=[v for _,v,_ in res]
            peaks=[x for _,_,x in res]+[rss()]
        return out,now()-t,peaks
    def __enter__(self):return self
    def __exit__(self,*args):
        for _,c in self.kids:
            try:c.send(None)
            except OSError:pass
        for pid,c in self.kids:
            c.close()
            _,rc=os.waitpid(pid,0)
            assert rc==0,rc

def partitions(n,weights):
    """LPT, deterministic ties by input position and worker."""
    v=[[] for _ in range(n)]
    sums=[0]*n
    for i in sorted(range(len(weights)),key=lambda k:-weights[k]):
        w=min(range(n),key=sums.__getitem__)
        v[w].append(i)
        sums[w]+=weights[i]
    return v
if __name__=='__main__':
    hs=verify()
    save(W/'verified_inputs.json',hs)
    print('PASS',len(hs),'hashes',M,TBM,np.__version__,rss())
