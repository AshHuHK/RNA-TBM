"""Use successful, unsampled, paired batches and every file in the installed trials."""
from windows import *
import csv,statistics as st
import numpy as np

def rows(name):
    return [json.loads(line) for line in (W/name).read_text().splitlines()]
def tsv(name,data):
    with (W/name).open('w') as f:
        keys=list(dict.fromkeys(k for row in data for k in row))
        w=csv.DictWriter(f,fieldnames=keys,delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(data)
def compare(rs,w):
    x=[v for v in rs if v["workers"]==w and v["ref"]=="A"]
    assert len(x)==14
    result={}
    for arm in ['off','all']:
        grp=[v for v in x if v['arm']==arm]
        cold,=[v for v in grp if v['phase']=='cold']
        warmup,=[v for v in grp if v['phase']=='warmup']
        warm=[v for v in grp if v['phase']=='warm']
        assert [v['rep']for v in warm]==list(range(5))
        assert [v['pos'] for v in warm]==[int(arm=='all')^(i%2) for i in range(5)]
        qs=[r for v in warm for r in v['queries']]
        assert len(qs)==300
        keys=[r['seconds']for r in qs]
        vals=[v['batch_s'] for v in warm]
        result[arm]=dict(cold_s=cold['wall_s'],warmup_s=warmup['batch_s'],warm_s=vals,
             warm_median_s=st.median(vals),key_p95_s=float(np.percentile(keys,95,method='linear')),
             peak_kib=max(v['rss_peak_sum_kib']for v in grp),
             sum_per_batch={k:st.median([sum(r[k]for r in v['queries'])for v in warm])
                               for k in ['classify_s','intermediate_s','pack_s','write_s','seconds']})
    a,b=result['off'],result['all']
    ratio=[y/x for x,y in zip(a['warm_s'],b['warm_s'])]
    d=dict(warm=b['warm_median_s']/a['warm_median_s']-1,paired=st.median(ratio)-1,
           key_p95=b['key_p95_s']/a['key_p95_s']-1,cold=b['cold_s']/a['cold_s']-1)
    return dict(**result,deltas=d,paired=ratio,wins=sum(r<1 for r in ratio),
                passed=max(d['warm'],d['key_p95'])<=.03)


def check_fields(sample,hashes,baseline):
    root=W/'pack_runs'/sample["run"]
    r=hashes[sample["run"]]
    path=baseline/'runs'/str(sample['workers'])/r['ref']
    stats={}
    ledger=0
    for name,h in r['hashes'].items():
        ref=path/name
        test=root/name
        assert test.read_bytes()==ref.read_bytes()
        if test.suffix=='.json':
            ledger+=1
            continue
        with np.load(test,allow_pickle=False) as x,np.load(ref,allow_pickle=False) as y:
            assert x.files==y.files
            for field in x.files:
                a,b=x[field],y[field]
                assert a.dtype==b.dtype and a.shape==b.shape and a.tobytes()==b.tobytes()
                label=("evidence" if '.evidence.' in name else "output")+'/'+field
                z=stats.setdefault(label,dict(elements=0,files=0,bad=0,dtype=a.dtype.str))
                z["elements"]+=a.size
                z["files"]+=1
    count=sum(d['elements']for d in stats.values())
    full=r["ref"]=="A"
    assert (len(stats),count,ledger,len(r['hashes']))==((37,9754681,60,180) if full else (9,540380,0,60))
    return dict(run=sample["run"],fields=len(stats),elements=count,ledgers=ledger,files=len(r['hashes']),bad=0,details=stats)


def audit(rs):
    assert len(rs)==30 and len(set(r['run'] for r in rs))==30
    p1=P/'phase1_exec/track1_cpu_exact'
    frozen={k.removeprefix('./'):h for h,k in (row.split(maxsplit=1)for row in (p1/'SHA256SUMS').read_text().splitlines())}
    keys=read(P/'phase1_exec/audit/frozen_inputs/dev60_manifest.json')['queries']
    results={}
    details={}
    for r in rs:
        uid=r['run']
        directory=W/'pack_runs'/uid
        info=read(directory/'run_manifest.json')
        group=r['ref']
        n=r['workers']
        assert [q['key']for q in r['queries']]==info['query_keys']==[q['key']for q in keys]
        assert all(x['row']==y['row'] for x,y in zip(keys,r['queries']))
        assert info['contract']==('FullEvidenceV1' if group=='A' else 'StandardV1')
        hashes={p.name:digest(p) for p in sorted(directory.iterdir()) if p.name!='run_manifest.json'}
        assert len(hashes)==(180 if group=='A' else 60)
        for file,h in hashes.items():
            assert frozen[f'runs/{n}/{group}/{file}']==h==info['outputs'][file]
            assert (p1/'runs'/str(n)/group/file).read_bytes()==(directory/file).read_bytes()
        results[uid]=dict(run=uid,arm=r['arm'],phase=r['phase'],rep=r['rep'],workers=n,ref=group,hashes=hashes)
        # Explicit dtype, shape and byte comparisons for each distinct output set.
        tag=f"{n}_{r['arm']}_{group}"
        if tag in details:
            assert results[details[tag]['run']]['hashes']==hashes
        else:
            details[tag]=check_fields(r,results,p1)
    assert len(details)==6 and len([r for r in rs if r['ref']=='S'])==2
    assert {d.name for d in (W/'pack_runs').iterdir()}==set(results)
    (W/'pack_hashes.jsonl').write_text(''.join(json.dumps(v,sort_keys=True)+'\n'for v in results.values()))
    count=sum(len(r['hashes']) for r in results.values())
    assert count==5160
    return dict(batches=len(rs),full_batches=28,std_batches=2,files_compared=count,bad=0,details=details)
def run():
    rs=rows('pack_trials.jsonl')
    comparisons={str(n):compare(rs,n) for n in (1,4)}
    tsv('pack_trials.tsv',[{k:v for k,v in r.items()if k!='queries'}for r in rs])
    tsv('pack_keys.tsv',[dict(run=r['run'],workers=r['workers'],arm=r['arm'],phase=r['phase'],rep=r['rep'],**q) for r in rs for q in r['queries']])
    full=read('profile_pack_factorial.json')
    timing=full['ratio']>=1.1 and full['reduction']>=.10
    metrics=dict(workers=comparisons,factorial_speedup=full['ratio'],factorial_reduction=full['reduction'],
           pack_gate=timing,time_gate=timing and all(g['passed']for g in comparisons.values()))
    save("pack_metrics.json",metrics)
    print(metrics,flush=True)
    checks=audit(rs)
    save("pack_parity.json",checks)
    print("byte parity",checks['files_compared'],flush=True)
if __name__=='__main__':
    with locked("pack-validation"):run()
