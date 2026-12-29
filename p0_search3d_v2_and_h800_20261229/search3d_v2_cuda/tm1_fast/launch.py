"""Plan by default. --wave1cb starts the authorized exclusive phase only after the independent audit."""
import argparse,sys,os,fcntl,datetime,subprocess,json,time
from pathlib import Path
from contextlib import contextmanager
HERE=Path(__file__).resolve().parent
WORK=HERE.parent
AUDIT=WORK.parent/'audit'
BASE=WORK.parent.parent
os.environ.update(BASE=str(BASE),BA=str(AUDIT),PYTHONDONTWRITEBYTECODE='1',CUDA_VISIBLE_DEVICES='0',
   OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',BLIS_NUM_THREADS='1')
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def jobs():
    for panel in ['post22','val39_cut2021','val39_prior']:
        for arm in ['G0','G1','R2','R1']+(['R3']if panel=='post22'else []):
            for w in [1,4]:
                for label in ['cold1','cold2','cold3','warm']:
                    yield panel,arm,w,label
def emit(path,r):
    with open(path,'a')as f:
        f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,sort_keys=True)+'\n')
        f.flush();os.fsync(f.fileno())
def sync(dir):
    for base,ds,files in os.walk(dir,topdown=False):
        for name in files+['.']:
            fd=os.open(os.path.join(base,name),os.O_RDONLY)
            try:os.fsync(fd)
            finally:os.close(fd)
@contextmanager
def exclusive(dest):
    # No worker is created and no panel input is loaded until flock succeeds.
    with (AUDIT/'TIMING_LOCK').open('a+')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        t=time.monotonic();start=now()
        ok=False
        try:
            yield lock.fileno()
            ok=True
        finally:
            emit(dest/'locks.jsonl',dict(lock=str(AUDIT/'TIMING_LOCK'),start=start,end=now(),duration_s=time.monotonic()-t,
                 parent=os.getpid(),cpu_affinity=sorted(os.sched_getaffinity(0)),gpu_visible='0',ok=ok))
            sync(dest)
            fcntl.flock(lock,fcntl.LOCK_UN)
def worker(args):
    fd=int(os.environ['PARENT_TIMING_FD'])
    if not os.path.samefile('/proc/self/fd/'+str(fd),AUDIT/'TIMING_LOCK'):raise RuntimeError('lock identity')
    fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
    dest=WORK/args.name
    panel,arm,w,label=args.child;w=int(w)
    if (panel,arm,w,label)not in jobs():raise RuntimeError('unregistered')
    from blind import data,run,publish,METHODS
    origin=float(os.environ['PARENT_ORIGIN'])
    d=data(panel,arm)
    setup=time.perf_counter()-origin
    for i in range(4 if label=='warm'else 1):
        t=time.perf_counter()
        tag=f'{panel}_{arm}_{w}_{label}_{i}'
        stage='cold'if label!='warm'else 'warmup'if i==0 else 'warm'
        out=(dest/'bundles'/panel/METHODS[arm])if w==4 and label=='cold1'else (dest/'runs'/tag)
        rec,arr,metrics=run(d,arm,w)
        start_io=time.perf_counter()
        h=publish(d,arm,rec,arr,out,metrics['semantic_sha256'])
        sync(out)
        end=time.perf_counter()
        emit(dest/'timings.jsonl',dict(tag=tag,panel=panel,arm=arm,stage=stage,workers=w,method_id=METHODS[arm],
            output=str(out.relative_to(dest)),bundle_manifest_sha256=h,wall_s=end-(t if i else origin),startup_s=0 if i else setup,
            batch_s=end-t,write_sync_s=end-start_io,**metrics))
        print(tag,stage,round(metrics['matcher_s'],4),round(end-t,4),metrics['semantic_sha256'],flush=True)
def execute(args):
    if not set(os.sched_getaffinity(0))<=set(range(32,48))|set(range(96,112)):raise RuntimeError('CPU affinity')
    dest=WORK/args.name
    dest.mkdir(exist_ok=False)
    temp=dest/'tmp';temp.mkdir()
    os.environ.update(TMPDIR=str(temp),CUDA_CACHE_PATH=str(temp/'cuda'),XDG_CACHE_HOME=str(temp),XDG_CONFIG_HOME=str(temp))
    (temp/'cuda').mkdir()
    with exclusive(dest)as fd:
        for panel,arm,w,label in jobs():
            t=time.perf_counter();stamp=now()
            env=dict(os.environ,PARENT_ORIGIN=str(t),PARENT_TIMING_FD=str(fd))
            cmd=[sys.executable,'-B','-u',str(HERE/'launch.py'),'--name',args.name,'--child',panel,arm,str(w),label]
            p=subprocess.run(cmd,env=env,cwd=HERE,pass_fds=(fd,))
            emit(dest/'children.jsonl',dict(panel=panel,arm=arm,workers=w,label=label,start=stamp,end=now(),wall_s=time.perf_counter()-t,returncode=p.returncode))
            p.check_returncode()
        audit(dest)
def audit(dest):
    rows=[json.loads(v)for v in (dest/'timings.jsonl').read_text().splitlines()]
    keys=sorted({(p,a,w)for p,a,w,tag in jobs()})
    if len(rows)!=len(keys)*7:raise RuntimeError('incomplete measurements')
    import statistics
    result=[]
    for p,a,w in keys:
        selected=[r for r in rows if (r['panel'],r['arm'],r['workers'])==(p,a,w)]
        sig={r['semantic_sha256']for r in rows if r['panel']==p and r['arm']==a}
        if len(sig)!=1 or len(selected)!=7 or any(any(r['legacy_calls'].values())for r in selected):raise RuntimeError('drift or sentinel')
        for stage,n in [('cold',3),('warmup',1),('warm',3)]:
            v=[r for r in selected if r['stage']==stage]
            if len(v)!=n:raise RuntimeError('stage count')
            stats={k:statistics.median(x[k]for x in v)for k in ('wall_s','batch_s','matcher_s','native_s','matching_process_s','sequence_s','rerank_rebuild_s','write_sync_s')}
            result.append(dict(panel=p,arm=a,workers=w,stage=stage,n=n,median=stats,semantic_sha256=next(iter(sig))))
    emit(dest/'audit.jsonl',dict(status='PASS',n_observations=len(rows),results=result))
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--wave1cb',action='store_true')
    ap.add_argument('--name',default='wave1cb')
    ap.add_argument('--child',nargs=4)
    args=ap.parse_args()
    if not args.name.startswith('wave1cb')or Path(args.name).name!=args.name:raise RuntimeError('output root')
    if args.child:worker(args)
    elif args.wave1cb:execute(args)
    else:
        work=list(jobs())
        print(json.dumps(dict(plan_only=True,blind_panels=3,arms=len(set(z[:2]for z in work)),jobs=len(work),measurements=sum(4 if t[-1]=='warm'else 1 for t in work))))
if __name__=='__main__':main()
