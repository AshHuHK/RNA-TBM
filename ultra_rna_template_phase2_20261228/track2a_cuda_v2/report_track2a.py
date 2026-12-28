"""Audit timing and saved parity before rendering the final tables."""
from pathlib import Path
import csv
import hashlib
import json
import collections
import numpy as np

ROOT=Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/name).read_text())
def records(name):
    with open(ROOT/name)as f:return [json.loads(line) for line in f]
def filehash(name):
    return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
def digest(a):
    return hashlib.sha256(memoryview(a).cast('B')).hexdigest()
def save(name,obj):
    (ROOT/name).write_text(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
def table(name,data):
    with open(ROOT/name,'w')as f:
        out=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in data for k in row)),
                           delimiter='\t',lineterminator='\n')
        out.writeheader()
        out.writerows(data)
def med(arr):return float(np.median(arr))
def agg(a,k='wall_ms'):return med([v[k] for v in a])
def kv(a,**criteria):
    return [v for v in a if all(v.get(k)==expected for k,expected in criteria.items())]
def summary(cpu,gpu):
    cpu=sorted(cpu,key=lambda v:v['rep'])
    gpu=sorted(gpu,key=lambda v:v['rep'])
    assert len(cpu)==len(gpu)==6
    assert len({v['rep'] for v in cpu})==6
    for a,b in zip(cpu,gpu):
        assert a['rep']==b['rep'] and a['case']==b['case']
        assert (a['end']<=b['begin'] if a['rep']%2==0 else b['end']<=a['begin'])
    x=np.array([v['wall_ms']for v in cpu]);y=np.array([v['wall_ms']for v in gpu])
    return dict(cpu4=med(x),gpu=med(y),ratio=med(x/y),medians_ratio=med(x)/med(y),
                gpu_p95=float(np.percentile(y,95)),wins=int((y<x).sum()),
                kernel=med([v['forward_ms']+v['traceback_ms']for v in gpu]),
                h2d=agg(gpu,'upload_ms'),d2h=agg(gpu,'download_ms'),
                host=agg(gpu,'host_ms'),validity=agg(gpu,'check_ms'),
                exec=agg(gpu,'exec_ms'),device=agg(gpu,'device'),host_capacity=agg(gpu,'host'))
def verify_windows(tags):
    locks=records('locks_track2a.jsonl')
    assert [r['name'] for r in locks]==tags
    all_runs=[]
    previous=''
    for lock in locks:
        assert lock['status']=='OK' and previous<=lock['start']<lock['end']
        previous=lock['end']
        assert lock['cpu']==[*range(32,48),*range(96,112)]
        runs=records(lock['name']+'_timings.jsonl')
        last=lock['start']
        for r in runs:
            assert r['threads']<=6 and r['rss_kib']<64*1024**2
            if r['phase']=='close':continue
            assert r['wall_ms']>0 and last<=r['begin']<=r['end']<=lock['end']
            assert r.get('device',0)<16*2**30
            if r['backend']=='cpu4':assert r['threads']==4
            last=r['end']
        all_runs.extend(runs)
    return all_runs,locks

def dataparity():
    a=read('dp_parity.json')
    assert a['verdict']=='PASS' and a['nonfinite_rejected']==6 and a['closed_rejected']
    assert a['independent_copy'] and a['changed_input_recomputed'] and a['malformed_offsets_rejected']
    for x in a['tests']:
        for check in x['checks']:assert check['uint32_diff']==check['int32_diff']==0
        if x['case']=='full':
            cs=x['checks']
            assert len(cs)==4
            with np.load(ROOT/('dp%d_results.npz'%x['mode']),allow_pickle=False) as z:
                assert z['maps'].dtype==np.int32 and len(z['maps'])==x['map_entries']
                assert z['scores'].dtype==np.float32 and len(z['scores'])==x['pairs']
                assert z['offsets'][0]==0 and z['offsets'][-1]==x['map_entries']
                for r in cs:
                    assert r['score_sha']==digest(z['scores'])
                    if r['trace']:
                        assert r['path_sha']==digest(z['maps']) and r['offset_sha']==digest(z['offsets'])
    return a

def analyze_dp(all_runs,parity):
    raw=[r for r in all_runs if r['backend']!='gpu' and
         (r.get('mode')!=2 or 'sha' not in r) and not (r['phase']=='close' and 'mode' not in r)]
    # Geometry uses cpu4 as well. Its non-close rows have a 'sha' dictionary.
    assert len(raw)==819
    assert len(kv(raw,rep=0))==117
    rows=[r for r in raw if r['rep']!=0]
    assert sorted(set(r['rep'] for r in rows))==list(range(1,7))
    groups=collections.defaultdict(set)
    for r in raw:
        if r['phase']=='close':continue
        k=r['mode'],r['trace'],r['case']
        groups[k].add((r['score_sha'],r['path_sha']))
        if r['backend']!='cpu4':
            if r['phase'] in ('view','copy'):assert r['grows']==0
            assert r['transferred']>=r['bank_bytes']
    assert all(len(v)==1 for v in groups.values())
    for x in parity['tests']:
        if x['case']!='full':continue
        for c in x['checks']:
            assert groups[x['mode'],c['trace'],'full']=={(c['score_sha'],c['path_sha'])}
    life=[];comparisons=[];gates={}
    for mode in (0,1,2):
        for backend in ('page','pinned'):
            d=kv(rows,mode=mode,backend=backend)
            start=kv(d,phase='first');growth=kv(d,phase='growth')
            ends=kv(d,phase='close')
            assert len(start)==len(growth)==len(ends)==6
            life.append(dict(mode=mode,backend=backend,create=agg(start,'init_ms'),
                       register=agg(start,'register_ms'),first=agg(start),
                       first_with_setup=med([r['wall_ms']+r['init_ms']+r['register_ms'] for r in start]),
                       first_alloc=agg(start,'alloc_ms'),first_path=agg(growth),
                       growth_alloc=agg(growth,'alloc_ms'),close=agg(ends,'teardown_ms')))
            for trace in (False,True):
                for name in sorted({r['case']for r in d if r['phase']=='view'}):
                    g=kv(d,phase='view',trace=trace,case=name)
                    c=kv(rows,mode=mode,backend='cpu4',trace=trace,case=name,phase='view')
                    r=dict(mode=mode,trace=trace,backend=backend,case=name,
                           pairs=g[0]['pairs'],cells=g[0]['cells'],**summary(c,g))
                    if name=='full':
                        b=kv(d,phase='copy',trace=trace,case=name)
                        assert len(b)==6
                        r['own_copy']=agg(b)
                        r['own_copy_ratio']=med([u['wall_ms']/v['wall_ms']for u,v in zip(c,b)])
                        if backend=='pinned' and (trace or mode==1):
                            limit=[6.,None,40.][mode];speed=[40.,5.,25.][mode]
                            ok=(limit is None or r['gpu']<=limit) and r['ratio']>=speed
                            gates[f'mode{mode}_'+('trace' if trace else 'score')]='PASS' if ok else 'FAIL'
                    comparisons.append(r)
    table('dp_lifecycle.tsv',life)
    table('dp_paired.tsv',comparisons)
    return gates,life,comparisons

def analyze_geom(all_runs):
    hist=read('geom_parity.json')
    assert hist['pairs']==98388 and hist['dp_calls']==1180656 and hist['dp_cells']==11515133280
    assert hist['step_path_elements']==175130640
    bench=[r for r in all_runs if 'sha' in r]
    assert len(bench)==168
    for backend in ('cpu4','gpu'):
        source=read('geom_'+backend+'.json')
        with np.load(ROOT/f'geom_{backend}.npz',allow_pickle=False) as z:
            for k in z.files:
                assert digest(z[k])==source['output_sha'][k]
            r=z['result']
            assert np.isfinite(r['tm']).all() and np.isfinite(r['pose']).all()
            assert np.array_equal(np.argmax(r['tm'],axis=1),r['best'])
            assert np.array_equal(r['tm'].max(1),z['best_tm'])
            assert np.array_equal(np.argsort(-z['best_tm'].reshape(12,-1),axis=1,kind='stable'),z['order'])
        for row in kv(bench,case='full',backend=backend):
            assert row['sha']==source['output_sha']
    assert all(len({json.dumps(r['sha'],sort_keys=True) for r in kv(bench,case=c)})==1
               for c in {r['case'] for r in bench})
    assert read('geom_cpu4.json')['per_step_path_sha']==read('geom_gpu.json')['per_step_path_sha']
    summaries=[]
    for phase,name in [('first','full'),('warm','full')]+[('warm','Q%02d'%i) for i in range(12)]:
        group=kv(bench,case=name,phase=phase)
        c=kv(group,backend='cpu4')
        g=kv(group,backend='gpu')
        r=dict(phase=phase,case=name,pairs=c[0]['pairs'],queries=c[0]['queries'],
               dp_cells=c[0]['cells']*12,**summary(c,g),gpu_create=agg(g,'init_ms'))
        r['ms_per_query']=r['gpu']/r['queries']
        r['first_incl_setup']=med([x['init_ms']+x['wall_ms']for x in g]) if phase=='first' else None
        summaries.append(r)
    table('geom_paired.tsv',summaries)
    ok=hist['verdict']=='PASS' and summaries[1]['ratio']>=20.
    return {'geometry':'PASS' if ok else 'FAIL'},summaries,hist

def main():
    data,locks=verify_windows(['dp','dp_repeat','geom'])
    dp=dataparity()
    gates,lifecycle,dptab=analyze_dp(data,dp)
    more,g,geom=analyze_geom(data)
    gates.update(more)
    peak=dict(host_rss_kib=max(r['rss_kib']for r in data),
              observed_threads=max(r['threads']for r in data),
              peak_workspace_bytes=max(r.get('device',0) for r in data),
              max_card_bytes_sampled=max(r.get('used',0) for r in data),
              max_output_pool_bytes=max(r.get('host',0) for r in data))
    out=dict(dp=dp,geometry=geom,verdict=gates,
             verification=dict(timing_hash_consistency_pass=True,sha_scope='same workload across backends and repeats',
                               outputs_preserved=['dp0_results.npz','dp1_results.npz','dp2_results.npz',
                                                  'geom_cpu4.npz','geom_gpu.npz']),
             data_counts=dict(total_records=len(data),dp_clean_records=702,dp_retained_but_excluded=117,
                              geom_response_records=168),
             audit=dict(cpu4=read('geom_cpu4.json'),gpu=read('geom_gpu.json')),
             artifact_hashes={name:filehash(name) for name in (
                'dp_timings.jsonl','dp_repeat_timings.jsonl','geom_timings.jsonl','locks_track2a.jsonl',
                'libultra_affine_v2.so','libref_v2.so','librigid_cpu.so','librigid_gpu.so')},
             peaks=peak)
    save('parity_track2a.json',out)
    print(json.dumps(gates))
    print(json.dumps(peak))
    for r in dptab:
        if r['case']=='full' and r['backend']=='pinned':
            print(r['mode'],r['trace'],*[round(r[k],3) for k in ('cpu4','gpu','kernel','ratio','own_copy')])
    for r in g:
        print(r['case'],r['phase'],*[round(r[k],3)for k in ('cpu4','gpu','kernel','ratio')])

if __name__=='__main__':main()
