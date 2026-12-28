"""Serialized Phase 3 runs. Include preflight, test attempts and failures."""
from pathlib import Path
import datetime as dt
import fcntl
import json
import os
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parent/'audit'
LOCK = AUDIT/'TIMING_LOCK'

def now():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='microseconds')

def verify_lock():
    fd=int(os.environ['TRACK3A_LOCK_FD'])
    assert os.path.samestat(os.fstat(fd), LOCK.stat())
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    assert sorted(os.sched_getaffinity(0)) == [*range(32,48),*range(96,112)]
    assert os.environ['CUDA_VISIBLE_DEVICES'] in ('0','')
    return fd

def main(tag, *cmd):
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert cmd and os.getcwd()==str(HERE) and not (HERE / (tag+'.log')).exists()
    with LOCK.open('rb') as lock:
        print('Queued', now(),tag,flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        os.environ['TRACK3A_LOCK_FD']=str(lock.fileno())
        fd=verify_lock()
        t=time.perf_counter()
        rec=dict(name=tag,lock=str(LOCK),inode=os.fstat(fd).st_ino,start=now(),
                 pid=os.getpid(),cpu=sorted(os.sched_getaffinity(0)),gpu=0,
                 cuda_visible_devices='0',command=cmd,status='FAILED')
        print('Acquired',rec,flush=True)
        try:
            with open(HERE/(tag+'.log'),'x') as out:
                with subprocess.Popen(cmd,stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd,)) as p:
                    rec['child_pid']=p.pid
                    rec['exit_code']=p.wait()
                out.flush()
                os.fsync(out.fileno())
                if rec['exit_code']:raise SystemExit(rec['exit_code'])
                rec['status']='OK'
        finally:
            rec.update(end=now(),duration_s=time.perf_counter()-t)
            with (HERE/'locks_track3a.jsonl').open('a') as f:
                print(json.dumps(rec,sort_keys=True),file=f,flush=True)
                os.fsync(f.fileno())
            print(rec,flush=True)

if __name__=='__main__':main(*sys.argv[1:])
