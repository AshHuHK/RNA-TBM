"""Sequential AB/BA. Fresh interpreters via execve, same parent PID and lock FD.

The driver creates 3 helper threads. A hidden extra coordinator process would
exceed the tree budget, so we replace this process image between trial arms.
"""
import os,sys,json,time,fcntl,traceback,resource
from pathlib import Path
from locked import verify,LOCK,check,HERE,now
clock=time.perf_counter

def trial(tag,workers,arm,phase,rep,pos,t0):
    from support import MANIFEST,CACHE,compare,jsonl,no_gpu
    from integration import Engine4
    from gpu_classify_adapter import _threads
    kind='cpu-exact' if arm=='A'else 'cuda-exact'
    cfg=4 if arm=='A'else workers
    root=HERE/'runs'/tag
    with Engine4(workers=cfg,manifest=MANIFEST,out_dir=root)as api:
        parts=['warmup','warm'] if phase=='warm'else ['cold']
        for measurement in parts:
            utc=now()
            start=clock()
            result=api.search_full(backend=kind)
            end=clock()
            meta=result.manifest
            d=api._dispatch
            if arm=='A':
                no_gpu()
                pids=[pid for pid,c in d.pool.kids]
                count=4
                metrics=[]
            else:
                pids=d.pids
                count=d.n
                metrics=d.work_stats
                assert count==min(workers,3) and len(metrics)==60
                assert sum(r['sp']for r in metrics)==520771024
                assert sum(r['returned']for r in metrics)==11871902
                assert sum(r['count']for r in metrics)==70773
                assert all(not r['audit'] for r in metrics)
            tree=_threads(pids)
            assert meta["resolved_backend"]==kind and meta['cache_source']=='accepted_default'
            assert Path(meta['cache_dir'])==CACHE and len(result.records)==60
            assert set(r['index']for r in result.records)==set(range(60))
            assert len(meta["outputs"])==180 and meta["reuse_q"]
            assert len(pids)==(count if arm=='A' else count-1), (pids,arm,count)
            assert sum(meta['rss_peak_kib'])<64*1024**2
            proof=compare(result.directory,api._session.e.Q,deep=measurement=='warm' and rep==4)
            row=dict(tag=tag,pid=os.getpid(),child_pids=pids,backend=kind,arm=arm,workers=count,rep=rep,
                phase=measurement,pos=pos,start=utc,end_check=now(),run_id=result.directory.name,
                batch_s=end-start,wall_s=end-(t0 if measurement=='cold'else start),inner_s=meta['worker_s'],
                cache=meta['setup']['payload_digest'],ready_s=start-t0 if measurement=='cold'else None,
                init_verify_s=meta['setup']['verify_s'] if measurement=='cold'else None,
                output=meta['output_digest'],rss_sum_kib=sum(meta['rss_peak_kib']),**tree,
                queries=result.records,proof=proof,metrics=metrics)
            print(tag,rep,arm,measurement,"%.4f"%row['wall_s'],tree,flush=True)
            jsonl(tag+'.jsonl',row)
            assert not pids or tree['threads']<=6
    assert all(not Path(f'/proc/{p}').exists()for p in pids)

def schedule():
    return [(a,p,i,j)for p,n in [('cold',3),('warm',5)] for i in range(n)
            for j,a in enumerate('AB' if i%2==0 else 'BA')]

def finish(rec,status):
    rec.update(end=now(),duration_s=clock()-rec['t0'],status=status,exit_code=0 if status=='OK'else 1)
    with open('locks_track4a.jsonl','a')as f:
        print(json.dumps(rec,sort_keys=True),file=f,flush=True)
        os.fsync(f.fileno())
    print(rec['name'],rec['status'],rec['duration_s'],flush=True)

def main():
    check()
    if len(sys.argv)==3:
        tag,workers=sys.argv[1:]
        assert int(workers)in (1,4)and tag.isidentifier()
        assert not Path(tag+'.jsonl').exists() and not Path('runs',tag).exists()
        for gate in ['audit_all','negatives','dispatch_one','dispatch_max']:
            assert Path(gate+'.json').is_file(),gate
        print(now(),'Queued',tag,flush=True)
        fd=os.open(LOCK,os.O_RDONLY)
        fcntl.flock(fd,fcntl.LOCK_EX)
        os.set_inheritable(fd,True)
        os.environ['TRACK4A_FD']=str(fd)
        verify()
        rec=dict(name=tag,command=sys.argv,start=now(),pid=os.getpid(),cpu=sorted(os.sched_getaffinity(0)),
            gpu=0,lock=str(LOCK),inode=os.fstat(fd).st_ino,t0=clock(),cuda_visible_devices='0',workers=int(workers))
        step=0
        print('Acquired',rec,flush=True)
    else:
        rec=json.loads(os.environ['TRACK4A_WINDOW'])
        try:
            verify()
            assert rec['pid']==os.getpid()
            step=int(sys.argv[1])
            trial(rec['name'],rec['workers'],*schedule()[step],float(sys.argv[2]))
            step+=1
        except BaseException:
            finish(rec,'FAILED')
            raise
    if step==len(schedule()):
        finish(rec,'OK')
        return
    os.environ['TRACK4A_WINDOW']=json.dumps(rec)
    # Exact parent PID stays alive through all process-image changes.
    try:os.execv(sys.executable,[sys.executable,'-Bu',__file__,str(step),str(clock()),'arm'])
    except BaseException:
        finish(rec,'FAILED')
        raise
if __name__=='__main__':main()
