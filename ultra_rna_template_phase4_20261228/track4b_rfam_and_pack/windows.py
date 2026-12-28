"""One exclusive lock per paired block, with a single supervising parent."""
import fcntl, json, os, sys, subprocess, time, datetime
from contextlib import contextmanager
from pathlib import Path

W=Path(__file__).resolve().parent
P=W.parents[1]
import hashlib
def digest(p):
    with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def save(p,d):
    Path(p).write_text(json.dumps(d,indent=2,sort_keys=True,ensure_ascii=False,allow_nan=False)+"\n")
A4=W.parent/'audit'
mf_path=A4/'PHASE4_FROZEN_MANIFEST.json'
assert digest(mf_path)=="4e338c9526fa1f787a5691652c994d8000a32639f2f907785bd2ddeed94579b1"
mf=json.loads(mf_path.read_bytes())
assert Path(mf['sole_writers']['track4b_codex2'])==W
f3=P/'phase3_exec'
src=Path(mf['reference_baselines']['integrated_pkg_v03'])
site=W/"offline/site"
env=dict(os.environ,PYTHONPATH=str(site))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_bytes())
def append(p,rec):
    with (W/p).open("a") as f:
        f.write(json.dumps(rec,sort_keys=True,allow_nan=False)+"\n")
@contextmanager
def locked(stage):
    lock=W.parent/'audit/TIMING_LOCK'
    affinity=sorted(os.sched_getaffinity(0))
    assert affinity==[*range(48,64),*range(112,128)]
    assert os.environ["CUDA_VISIBLE_DEVICES"]==""
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
    assert str(lock)==read(os.environ["PHASE4_MANIFEST"])["timing_lockfile"]
    print(utc(),"wait",stage,flush=True)
    with lock.open('rb') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        rec=dict(stage=stage,pid=os.getpid(),affinity=affinity,start=utc(),start_ns=time.time_ns(),lock=str(lock),ok=False)
        print(utc(),"begin",stage,flush=True)
        try:
            yield
            rec['ok']=True
        finally:
            rec.update(end=utc(),end_ns=time.time_ns())
            append('locks_track4b.jsonl',rec)
            print(utc(),'end',stage,rec['ok'],flush=True)
            fcntl.flock(f,fcntl.LOCK_UN)

if __name__=="__main__":
    with locked(sys.argv[1]):
        subprocess.run(sys.argv[2:],cwd=W,check=True)
