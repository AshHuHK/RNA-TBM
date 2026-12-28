"""Exclusive, UTC-stamped timing sessions. Workers use inherited lock 9."""
import sys,os,json,subprocess,fcntl,resource,time
from datetime import datetime,timezone
from pathlib import Path
HERE=Path(__file__).resolve().parent
LOCK=HERE.parent/'audit/TIMING_LOCK'
def now():
    return datetime.now(timezone.utc).isoformat(timespec='microseconds')
def check_lock():
    fd=os.fstat(9)
    assert (fd.st_dev,fd.st_ino)==(LOCK.stat().st_dev,LOCK.stat().st_ino)
    fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)
    assert sorted(os.sched_getaffinity(0))==[*range(32,48),*range(96,112)]
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
def stamp(facts):
    facts.update(rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 threads=len(os.listdir('/proc/self/task')),pid=os.getpid())
    assert facts['threads']<=6 and facts['rss_kib']<64*1024**2
    assert facts.get('device',0)<16*1024**3
    print(json.dumps(facts,allow_nan=False,sort_keys=True),flush=True)
def session(tag,commands):
    check_lock()
    record=dict(name=tag,lock=str(LOCK),inode=os.fstat(9).st_ino,start=now(),
                cpu=sorted(os.sched_getaffinity(0)),status='RUNNING')
    print(record,flush=True)
    try:
        with open(HERE/(tag+'_timings.jsonl'),'x') as fh:
            for cmd in commands:
                subprocess.run([sys.executable,'-Bu',*cmd],stdout=fh,pass_fds=(9,),check=True)
                fh.flush()
                print(now(),*cmd,flush=True)
            os.fsync(fh.fileno())
        record['status']='OK'
    finally:
        record['end']=now()
        with open(HERE/'locks_track2a.jsonl','a')as fh:
            print(json.dumps(record,sort_keys=True),file=fh)
        print(record,flush=True)
