"""Exclusive window in the process that owns all compute children."""
import os,sys,fcntl,time,json,datetime,contextlib,subprocess,runpy,resource
from pathlib import Path
HERE=Path(__file__).resolve().parent
AUDIT=HERE.parent/'audit'
LOCK=AUDIT/'TIMING_LOCK'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec='microseconds')
def check():
    assert Path.cwd()==HERE and sorted(os.sched_getaffinity(0))==[*range(32,48),*range(96,112)]
    assert all(os.environ[k]=='1'for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and __debug__
def verify():
    check()
    fd=int(os.environ['TRACK4A_FD'])
    assert os.path.samestat(os.fstat(fd),LOCK.stat())
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    return fd
@contextlib.contextmanager
def window(label,cmd):
    check()
    print('Queued',label,now(),flush=True)
    with LOCK.open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        os.environ['TRACK4A_FD']=str(lock.fileno())
        fd=verify()
        rec=dict(name=label,command=cmd,start=now(),pid=os.getpid(),cpu=sorted(os.sched_getaffinity(0)),gpu=0,
                 lock=str(LOCK),inode=os.fstat(fd).st_ino,status='FAILED',cuda_visible_devices='0')
        t=time.perf_counter()
        print('Start',label,rec['start'],flush=True)
        try:
            yield rec
            rec.update(status='OK',exit_code=0)
        finally:
            rec.update(end=now(),duration_s=time.perf_counter()-t,
                       rss_kib=resource.getrusage(0).ru_maxrss,threads_at_end=len(os.listdir('/proc/self/task')))
            with open(HERE/'locks_track4a.jsonl','a')as log:
                print(json.dumps(rec,sort_keys=True),file=log,flush=True)
                os.fsync(log.fileno())
            os.environ.pop('TRACK4A_FD')
            print('Finished',label,rec['status'],rec['end'],flush=True)
if __name__=='__main__':
    name,*args=sys.argv[1:]
    assert not Path(name+'.log').exists()
    with window(name,args) as rec,open(name+'.log','x')as out:
        if args[0].endswith('.py'):
            with contextlib.redirect_stdout(out),contextlib.redirect_stderr(out):
                sys.argv=args[:]
                runpy.run_path(args[0],run_name='__main__')
        else:
            with subprocess.Popen(args,stdout=out,stderr=subprocess.STDOUT,pass_fds=(verify(),))as p:
                rec['child_pid']=p.pid
                rec['exit_code']=p.wait()
            if rec['exit_code']:raise SystemExit(rec['exit_code'])
