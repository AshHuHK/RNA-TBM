"""Exclusive, audited Phase 3 windows. No worker threads in this process."""
from pathlib import Path
import os, sys, json, fcntl, datetime, subprocess, time
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
base = Path(__file__).resolve().parent
lock = base.parent/'audit/TIMING_LOCK'
aff = sorted(os.sched_getaffinity(0))
assert aff==[*range(48,64),*range(112,128)]
assert os.environ['CUDA_VISIBLE_DEVICES']==''
assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'))
assert str(lock)==json.loads((lock.parent/'PHASE3_FROZEN_MANIFEST.json').read_bytes())['timing_lockfile']
with lock.open('rb') as fd:
    print(utc(),'waiting',sys.argv[1],flush=True)
    fcntl.flock(fd, fcntl.LOCK_EX)
    row = dict(stage=sys.argv[1],pid=os.getpid(),affinity=aff,lock=str(lock),start=utc(),start_ns=time.time_ns())
    print(utc(),'locked',sys.argv[1],flush=True)
    try:
        rc=subprocess.call(sys.argv[2:],cwd=base,pass_fds=(fd.fileno(),))
        row.update(ok=rc==0,rc=rc)
    finally:
        row.update(end=utc(),end_ns=time.time_ns())
        with (base/'locks_track3b.jsonl').open('a') as f:
            f.write(json.dumps(row)+'\n')
        print(row,flush=True)
        fcntl.flock(fd,fcntl.LOCK_UN)
sys.exit(rc)
