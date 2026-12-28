"""Track 1 formal, time-synchronized cold and interleaved warm dev replay."""
from common import *
from collections import Counter
import subprocess
import ref_replay as ref
import native as opt
import std_only as std

def folder(w,k):
    return W/'runs'/str(w)/(k+'2' if k in ('B','C') else k)

def expected_hashes():
    return {k:h for h,k in (row.split(maxsplit=1) for row in (TRACK1/'SHA256SUMS').read_text().splitlines())}
def init(w,keys):
    global engines,cache,setup
    engines={}
    cache={}
    setup={}
    for k in keys:
        folder(w,k).mkdir(exist_ok=True,parents=True)
        if k in ('B','C'):
            e=ref.engine()
            setup[k]=opt.attach(e)
        else:
            # Same baseline engine for all non-B paths (no shared query results).
            e=engines['A'] if 'A' in engines else ref.engine()
            setup[k]=dict(build_s=0.,unit_s=0.,bytes=0,unit_bytes=0)
        engines[k]=e
    return next(iter(engines.values())).Q

def shard(cmd):
    op,w,k,items=cmd
    e=engines[k]
    directory=folder(w,k)
    if op=='flush':
        for row,y in cache.pop(k,{}).items():
            e.serialize(directory/f'{row}.npz',y)
        return len(items)
    rows=[]
    cache[k]={}
    for i in items:
        q=e.Q[i]
        e.stats=Counter()
        if hasattr(e,'counts'):e.counts.fill(0)
        if k in ('S','C'):
            t=now()
            y,stats=std.select(e,q,k=='C')
            stats['seconds']=now()-t
            cache[k][q['row']]=y
        else:
            stats=ref.full(e,q,directory)
        if hasattr(e,'counts'):
            e.stats=dict(zip(('calls','no_edges','no_first','first','no_second','fixed','second'),e.counts.tolist()))
        rows.append(dict(index=i,key=q['key'],row=q['row'],L=q['L'],
                         pairs=q['n_eligible_chains'],uids=q['n_eligible_uids'],
                         cells=q['chain_cells'],nw_cells=q['mode0_cells'],
                         dp=dict(e.stats),**stats))
    return rows

def batch(pool,groups,k,phase,r,n,start=None,sample=False):
    w=pool.n
    stamp=utc()
    t=now()
    res,wall,peaks=pool.run([('run',w,k,ids) for ids in groups])
    done=now()
    if k in ('S','C'):
        # Standard-only contract ends at returned top-8 arrays. Snapshots are for verification.
        pool.run([('flush',w,k,ids) for ids in groups])
    rows=sorted(sum(res,[]),key=lambda x:x['index'])
    assert sample or len(rows)==60
    assert all(x['scanned']==x['pairs'] or k=='C' for x in rows)
    record=dict(phase=phase,kind=k,workers=w,rep=r,order=n,start=stamp,
                batch_s=wall,wall_s=wall if start is None else done-start,
                ready_s=0 if start is None else t-start,rss_upper_kib=sum(peaks),
                rss_kib_by_process=peaks,queries=rows,**setup[k])
    if not sample:
        append('query_times.jsonl',record)
        # Fingerprint actual persisted outputs outside measured intervals.
        directory=folder(w,k)
        files=sorted(p for p in directory.iterdir() if p.suffix in ('.npz','.json'))
        assert len(files)==(180 if k in 'AB' else 60),len(files)
        sigs={p.name:digest(p) for p in files}
        reference='A' if k in 'AB' else 'S'
        expected=expected_hashes()
        bad=[name for name,h in sigs.items() if expected[f'runs/{w}/{reference}/{name}']!=h]
        append('query_hashes.jsonl',dict(phase=phase,kind=k,workers=w,rep=r,hashes=sigs,bad=bad))
        assert not bad,bad[:5]
    print(utc(),phase,w,r,n,k,round(record['wall_s'],3),round(wall,3),
          'tested',sum(z['scanned'] for z in rows),'RSS_MiB<=',round(sum(peaks)/1024),flush=True)
    return record

def groups_for(w,qs):
    # Static assignment identical for all four variants, independent of observed times.
    return partitions(w,[q['chain_cells']+5000*q['n_eligible_chains'] for q in qs])

def trial():
    qs=init(1,'ABSC')
    ids=[0,9,27,38,50,59]
    with Workers(1,shard) as pool:
        for k in 'ABSC':
            r=batch(pool,[ids],k,'trial',0,0,sample=True)
            if k in ('B','C'):print('sample counts',[x['dp']for x in r['queries']])
    from check_native import compare
    print(compare(1,[qs[i]for i in ids])['passed'])

def cold(w,k,r,n,start):
    qs=init(w,[k])
    with Workers(w,shard) as pool:
        batch(pool,groups_for(w,qs),k,'cold',r,n,start)

def warm(w,pair):
    qs=init(w,pair)
    groups=groups_for(w,qs)
    with Workers(w,shard) as pool:
        for n,k in enumerate(pair):batch(pool,groups,k,'warmup',-1,n)
        for r in range(5):
            for n,k in enumerate(pair[::1 if r%2==0 else -1]):
                batch(pool,groups,k,'warm',r,n)

def formal(w,pair):
    assert pair in ('AB','SC')
    verify2()
    # Interleaved fresh processes, same lock for the full paired block.
    with locked('query-'+pair+'-w'+str(w)):
        for r in range(3):
            for n,k in enumerate(pair[::1 if r%2==0 else -1]):
                subprocess.run([sys.executable,'-B',__file__,'cold',str(w),k,str(r),str(n),str(now())],check=True)
        subprocess.run([sys.executable,'-B',__file__,'warm',str(w),pair],check=True)

if __name__=='__main__':
    args=sys.argv[1:]
    if args==['trial']:trial()
    elif args[0]=='cold':cold(int(args[1]),args[2],int(args[3]),int(args[4]),float(args[5]))
    elif args[0]=='warm':warm(int(args[1]),args[2])
    elif args[0]=='formal':
        for w in (4,1):
            for pair in ('AB','SC'):
                if len(args)>1 and f'{w}{pair}' not in args[1:]:continue
                if (W/'query_times.jsonl').is_file():
                    previous=[json.loads(l) for l in (W/'query_times.jsonl').read_text().splitlines()]
                    assert not any(x['workers']==w and x['kind']in pair for x in previous)
                formal(w,pair)
    else:raise SystemExit('trial or formal')

