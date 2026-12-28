"""Recompute the verdict from the raw paired records and the saved bit checks."""
import csv
import json
import hashlib
import datetime as dt
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from ultra_affine import HERE, AUDIT, cases

def med(a):
    return float(np.median(a))

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def audit_saved(parity):
    """Validate on-disk output against its frozen pair order and observed result digests."""
    for m in (0,2):
        batch=next(cases(m))
        record=next(r for r in parity['tests'] if r['mode']==m and r['case']=='full')
        with np.load(HERE/f'mode{m}_outputs.npz',allow_pickle=False) as z:
            expected={'scores':'score_sha256','trace_scores':'trace_score_sha256',
                      'pairs':'pair_sha256','offsets':'offset_sha256','mapping':'path_sha256'}
            assert set(z.files)==set(expected)
            for key,field in expected.items():
                assert hashlib.sha256(memoryview(z[key]).cast('B')).hexdigest()==record[field]
            assert np.array_equal(z['pairs'],batch.pairs)
            assert hashlib.sha256(memoryview(batch.bank).cast('B')).hexdigest()==record['bank_sha256']
            indices=z['offsets']
            assert indices[0]==0 and np.array_equal(np.diff(indices),batch.pairs['n'])
            assert z['scores'].shape==(len(batch.pairs),) and z['scores'].dtype==np.dtype('f4')
            assert np.isfinite(z['scores']).all()
            assert np.array_equal(z['scores'].view('u4'),z['trace_scores'].view('u4'))
            paths=z['mapping']
            assert paths.dtype==np.dtype('i4') and len(paths)==indices[-1]
            # Verify bounds and strict monotonicity of all non-gap positions in bounded tiles.
            for i in range(0,len(batch.pairs),512):
                j=min(i+512,len(batch.pairs))
                p=paths[indices[i]:indices[j]]
                lengths=batch.pairs['n'][i:j]
                assert np.all(p>=-1) and np.all(p<np.repeat(batch.pairs['m'][i:j],lengths))
                rows=np.repeat(np.arange(j-i,dtype='i4'),lengths)
                valid=p>=0
                assert np.all(np.diff(p[valid]+rows[valid]*1024)>0)

def load_and_audit():
    window=json.loads((HERE/'timing_window.json').read_text())
    raw=[json.loads(l) for l in (HERE/'timings.jsonl').read_text().splitlines()]
    parity=json.loads((HERE/'parity_track2.json').read_text())
    assert parity['verdict']=='PASS'
    assert sha(HERE/'libultra_affine.so')==parity['lib_sha256']
    assert sha(AUDIT/'affine_ref.so')==parity['reference_sha256']
    assert all(t['verdict']=='PASS' and not any(v for k,v in t.items() if k.endswith('_diff'))
               for t in parity['tests'])
    audit_saved(parity)
    facts={(m,b.name):b.work() for m in (0,2) for b in cases(m)}
    total_reps=window['reps']
    assert total_reps>=5
    expected={(m,t,case,'warm') for m,case in facts for t in (False,True)}
    expected.update((m,t,'full','cold') for m in (0,2) for t in (False,True))
    groups=defaultdict(dict)
    hashes=defaultdict(set)
    pid_sets=defaultdict(set)
    previous=window['start_utc']
    by_test=defaultdict(list)
    for r in raw:
        m,t,case,phase=r['mode'],r['trace'],r['case'],r['phase']
        assert all(r[k]==v for k,v in facts[m,case].items())
        assert previous <= r['start_utc'] <= r['end_utc'] <= window['end_utc']
        previous=r['end_utc']
        assert r['wall_ms']>0 and r['threads']<=6
        assert r['cpu_list']==list(range(32,48))+list(range(96,112))
        assert r['rss_peak_kib']<64*1024**2
        if r['backend']=='gpu':
            assert r['bytes']<16*2**30
            assert r['forward_ms']>0 and (r['traceback_ms']>0)==t
            assert r['gpu_total']-r['free_allocated']<=16*2**30
        assert r['order']==('AB' if r['rep']%2==0 else 'BA')
        k=(m,t,case,phase)
        ind=(r['rep'],r['backend'])
        assert ind not in groups[k]
        groups[k][ind]=r
        by_test[k,r['rep']].append(r['backend'])
        pid_sets[(m,t,*ind)].add(r['pid'])
        hashes[m,t,case].add((r['score_sha256'],r['path_sha256'],r['cuts_sha256']))
    assert set(groups)==expected
    assert all(len(s)==1 for s in hashes.values())
    assert all(len(s)==1 for s in pid_sets.values())
    assert len(set(r['pid'] for r in raw))==total_reps*3*4
    for m,case in facts:
        a=next(iter(hashes[m,False,case]))
        b=next(iter(hashes[m,True,case]))
        assert a[0]==b[0] and a[1:]==(None,None)
    for t in parity['tests']:
        if (t['mode'],t['case']) in facts:
            got=next(iter(hashes[t['mode'],True,t['case']]))
            assert got==(t['trace_score_sha256'],t['path_sha256'],t['offset_sha256'])
    summaries=[]
    for k,group in groups.items():
        m,t,case,phase=k
        assert len(group)==3*total_reps
        for rep in range(total_reps):
            names=['cpu1','cpu4','gpu']
            assert by_test[k,rep]==(names if rep%2==0 else names[::-1])
        def arr(backend,key):
            return np.array([group[(rep,backend)][key] for rep in range(total_reps)])
        def gpu(key):
            return arr('gpu',key)
        a=arr('cpu1','wall_ms')
        b=arr('cpu4','wall_ms')
        g=gpu('wall_ms')
        r=dict(**facts[m,case],trace=t,phase=phase,n=total_reps,
               cpu1_ms=med(a),cpu4_ms=med(b),gpu_ms=med(g),
               cpu4_p95_ms=float(np.percentile(b,95)),gpu_p95_ms=float(np.percentile(g,95)),
               ratio1=med(a/g),ratio4=med(b/g),ratio4_medians=med(b)/med(g),
               wins4=int((b>g).sum()),kernel_ms=med(gpu('forward_ms')+gpu('traceback_ms')),
               peak_buffer_bytes=int(gpu('bytes').max()))
        if phase=='cold':
            for name in ['cpu1','cpu4','gpu']:
                r[name+'_startup_ms']=med(arr(name,'first_call_with_import_ms'))
        for name in ('pack_ms','alloc_ms','upload_ms','forward_ms','traceback_ms',
                     'launch_sync_ms','download_ms','release_ms'):
            r['gpu_'+name]=med(gpu(name))
        summaries.append(r)
    peak=dict(rss_kib={b:max(r['rss_peak_kib'] for r in raw if r['backend']==b)
                       for b in ('cpu1','cpu4','gpu')},
              device_buffer_bytes=max(r.get('bytes',0) for r in raw),
              card_in_use_bytes=max(r.get('gpu_total',0)-r.get('free_allocated',0) for r in raw),
              max_observed_threads=max(r['threads'] for r in raw))
    return window,parity,raw,summaries,peak

def main():
    window,parity,raw,totals,peak=load_and_audit()
    headers=list(dict.fromkeys(k for r in totals for k in r))
    with (HERE/'paired_results.tsv').open('w',newline='') as fh:
        out=csv.DictWriter(fh,fieldnames=headers,delimiter='\t',lineterminator='\n')
        out.writeheader()
        out.writerows(totals)
    gate={}
    for v in totals:
        if v['phase']=='warm' and v['case']=='full':
            key='mode%d_%s'%(v['mode'],'path' if v['trace'] else 'score')
            gate[key]='PASS' if v['ratio4']>=1.5 and v['ratio4_medians']>=1.5 else 'FAIL'
    assert len(gate)==4
    verdict=dict(gates=gate,peaks=peak,checks=len(raw),all_timed_hashes_agree=True,
                 lock=window,threshold=1.5,raw_sha256=sha(HERE/'timings.jsonl'),
                 parity_sha256=sha(HERE/'parity_track2.json'),
                 paired_results_sha256=sha(HERE/'paired_results.tsv'))
    (HERE/'verdict.json').write_text(json.dumps(verdict,indent=2,sort_keys=True)+'\n')
    print(json.dumps(gate))
    print(json.dumps(peak))
    print('Timed records',len(raw))
    for r in totals:
        if r['case'] in ('full','batch1','batch8','one_pair') or r['ratio4']<1.5:
            print(r['mode'],int(r['trace']),r['case'],r['phase'],*[round(r[k],4) for k in
                  ('cpu1_ms','cpu4_ms','gpu_ms','kernel_ms','ratio4')])

if __name__=='__main__':
    main()
