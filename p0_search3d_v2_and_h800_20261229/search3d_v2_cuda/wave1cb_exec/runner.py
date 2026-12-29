"""Plan by default. --wave1cb starts the authorized exclusive phase only after the independent audit."""
import argparse,sys,os,fcntl,datetime,subprocess,json,time
from pathlib import Path
from contextlib import contextmanager
SCRIPT=Path(__file__).resolve()
HERE=SCRIPT.parent.parent/'tm1_fast'
sys.path.insert(0,str(HERE))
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
            emit(dest/'events.jsonl',dict(event='locked',pid=os.getpid(),at=start,fd=lock.fileno()))
            yield lock.fileno()
            ok=True
        finally:
            sync(dest)
            emit(dest/'locks_p0_v2.jsonl',dict(lock=str(AUDIT/'TIMING_LOCK'),start=start,end=now(),duration_s=time.monotonic()-t,
                 child_ledger="children.jsonl",resources="resource_monitor.jsonl",parent=os.getpid(),cpu_affinity=sorted(os.sched_getaffinity(0)),gpu_visible='0',ok=ok))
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
        calls=metrics['gpu_calls']
        total=sum(len(x)for x in (d.fixed if arm=='R3'else d.rows))
        if not (calls[0]['stats']['valid_pairs']==total and all(v['stats']['valid_pairs']==v['stats']['fast']+v['stats']['wide'] for v in calls)and not any(metrics['legacy_calls'].values())):raise RuntimeError('coverage')
        metrics.update(gpu_peak_used_bytes=max(v['stats']['device_used_bytes'] for v in calls),cpu_fallbacks=0,dropped=0,
            pair_count=total,total_legal=sum(map(len,d.rows)),ram_worker_peak_kib=max(metrics['rss_kib'],metrics['child_maxrss_kib']),
            process_job=[panel,arm,w,label],cpu_workers=w,threads_per_blas=1,thread_rss_source="resource_monitor.jsonl",
            n_extra_s10=sum(len(r['extra_s10'])for r in rec),n_continued=sum(len(r['continuation'])for r in rec))
        start_io=time.perf_counter()
        h=publish(d,arm,rec,arr,out,metrics['semantic_sha256'])
        sync(out)
        end=time.perf_counter()
        emit(dest/'timings_p0_v2.jsonl',dict(tag=tag,panel=panel,arm=arm,stage=stage,workers=w,method_id=METHODS[arm],
            output=str(out.relative_to(dest)),bundle_manifest_sha256=h,wall_s=end-(t if i else origin),startup_s=0 if i else setup,
            batch_s=end-t,write_sync_s=end-start_io,**metrics))
        print(tag,stage,round(metrics['matcher_s'],4),round(end-t,4),metrics['semantic_sha256'],flush=True)
def monitored(cmd,env,fd,dest,key):
    import psutil
    peak_rss=peak_threads=peak_cpu=peak_procs=samples=0
    start=now()
    with subprocess.Popen(cmd,env=env,cwd=HERE,pass_fds=(fd,))as proc:
        root=psutil.Process(proc.pid)
        while proc.poll()is None:
            try:
                jobs=[root,*root.children(recursive=True)]
                th=rss=0
                for job in jobs:
                    try:
                        rss+=job.memory_info().rss
                        th+=job.num_threads()
                    except psutil.Error:pass
                samples+=1
                peak_threads=max(peak_threads,th+1)
                peak_rss=max(peak_rss,rss+psutil.Process().memory_info().rss)
                peak_procs=max(peak_procs,len(jobs)+1)
            except psutil.Error:pass
            try:proc.wait(timeout=.10)
            except subprocess.TimeoutExpired:pass
    emit(dest/'resource_monitor.jsonl',dict(process_job=key,root=proc.pid,start=start,end=now(),samples=samples,max_processes=peak_procs,
         peak_tree_rss_bytes=peak_rss,peak_threads_incl_lock_parent=peak_threads,scope='100ms sample, launcher and child tree including CUDA runtime helper threads. RSS conservatively sums shared pages.'))
    return subprocess.CompletedProcess(cmd,proc.returncode)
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
            cmd=[sys.executable,'-B','-u',str(SCRIPT),'--name',args.name,'--child',panel,arm,str(w),label]
            p=monitored(cmd,env,fd,dest,(panel,arm,w,label))
            emit(dest/'children.jsonl',dict(panel=panel,arm=arm,workers=w,label=label,start=stamp,end=now(),wall_s=time.perf_counter()-t,returncode=p.returncode))
            p.check_returncode()
        audit(dest)
def audit(dest):
    rows=[json.loads(v)for v in (dest/'timings_p0_v2.jsonl').read_text().splitlines()]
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
