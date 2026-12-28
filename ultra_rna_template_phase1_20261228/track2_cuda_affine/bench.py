"""Fresh-process AB/BA comparison with exactly one active compute process."""
import time
T0=time.perf_counter_ns()
import sys
import os
import fcntl
import resource
import subprocess
import datetime as dt
from ultra_affine import *
from parity import digest

def timestamp():
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec='microseconds')

def assert_lock():
    actual=os.fstat(9)
    expected=(AUDIT/'TIMING_LOCK').stat()
    if (actual.st_dev,actual.st_ino)!=(expected.st_dev,expected.st_ino):
        raise RuntimeError('use benchmark.sh to acquire the shared timing lock')
    fcntl.flock(9,fcntl.LOCK_EX|fcntl.LOCK_NB)

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

def output(row):
    print(json.dumps(row,sort_keys=True,allow_nan=False),flush=True)

def worker(rep,mode,trace,backend,order):
    assert_lock()
    assert len(os.sched_getaffinity(0))==32
    assert os.environ['CUDA_VISIBLE_DEVICES']=='0'
    assert os.environ['OMP_NUM_THREADS']=='1'
    t0=time.perf_counter_ns()
    batches=list(cases(mode))
    t1=time.perf_counter_ns()
    runtime=Runtime(backend)
    t2=time.perf_counter_ns()
    for i,b in enumerate([batches[0]]+batches):
        # The cold full invocation warms all length specializations. No answer caching.
        wall_start=timestamp()
        result,metrics=runtime.run(b,trace)
        wall_end=timestamp()
        ns_end=time.perf_counter_ns()
        scores,maps,cuts=result
        threads=len(os.listdir('/proc/self/task'))
        if threads>6 or (backend=='cpu4' and threads<4):
            raise RuntimeError(f'unexpected thread count {threads}')
        if rss()>64*1024**2 or metrics.get('bytes',0)>16*1024**3:
            raise RuntimeError('memory limit')
        assert np.isfinite(scores).all()
        if trace:
            assert maps.min()>=-1 and maps.size==b.work()['map_entries']
        output(dict(rep=rep,order=order,backend=backend,trace=trace,phase='cold' if i==0 else 'warm',
                    pid=os.getpid(),cpu_list=sorted(os.sched_getaffinity(0)),
                    start_utc=wall_start,end_utc=wall_end,
                    rss_peak_kib=rss(),threads=threads,**b.work(),**metrics,
                    input_decode_ms=(t1-t0)/1e6,load_lib_ms=(t2-t1)/1e6,
                    first_call_with_import_ms=(ns_end-T0)/1e6 if i==0 else None,
                    score_sha256=digest(scores),path_sha256=digest(maps),cuts_sha256=digest(cuts)))
        del scores,maps,cuts,result

def controller(reps):
    assert_lock()
    assert reps>=5
    assert json.loads((HERE/'parity_track2.json').read_text())['verdict']=='PASS'
    start=timestamp()
    gpu_info=subprocess.check_output(['nvidia-smi','-i','0',
        '--query-gpu=name,driver_version,memory.total,memory.used,pstate,temperature.gpu',
        '--format=csv'],text=True)
    state=dict(start_utc=start,lock=str(AUDIT/'TIMING_LOCK'),lock_inode=os.fstat(9).st_ino,
               cpu=sorted(os.sched_getaffinity(0)),python=sys.version,numpy=np.__version__,
               reps=reps,gpu_before=gpu_info,log='timings.jsonl')
    (HERE/'timing_window.json').write_text(json.dumps(state,indent=2)+'\n')
    print('LOCKED',start,flush=True)
    with (HERE/'timings.jsonl').open('w') as fh:
        for rep in range(reps):
            order='AB' if rep%2==0 else 'BA'
            for mode,trace in [(0,False),(0,True),(2,False),(2,True)]:
                devices=['cpu1','cpu4','gpu']
                if order=='BA': devices.reverse()
                for backend in devices:
                    cmd=[sys.executable,'-Bu',str(HERE/'bench.py'),'worker',
                         str(rep),str(mode),str(int(trace)),backend,order]
                    subprocess.run(cmd,pass_fds=(9,),check=True,stdout=fh)
                    fh.flush()
                    print(timestamp(),rep,order,mode,int(trace),backend,flush=True)
        os.fsync(fh.fileno())
    state['end_utc']=timestamp()
    state['gpu_after']=subprocess.check_output(['nvidia-smi','-i','0',
        '--query-gpu=name,driver_version,memory.total,memory.used,pstate,temperature.gpu',
        '--format=csv'],text=True)
    (HERE/'timing_window.json').write_text(json.dumps(state,indent=2)+'\n')
    print('DONE',state['end_utc'],flush=True)

if __name__=='__main__':
    if sys.argv[1]=='worker':
        worker(int(sys.argv[2]),int(sys.argv[3]),bool(int(sys.argv[4])),sys.argv[5],sys.argv[6])
    elif sys.argv[1]=='controller':
        controller(int(sys.argv[2]))
    else:
        raise ValueError('run benchmark.sh')
