"""Reduce raw run records. No CUDA import. All measurements are retained."""
import sys, json, csv, os, math, statistics, hashlib, datetime
from pathlib import Path
from locked import HERE,AUDIT,LOCK
from bench import schedule
import statistics as st

def read(f):return json.loads((HERE/f).read_text())
def readrows(f):return [json.loads(s)for s in (HERE/f).read_text().splitlines()]
def digest(f):return hashlib.sha256((HERE/f).read_bytes()).hexdigest()
def now(s):return datetime.datetime.fromisoformat(s).timestamp()
def p95(vals):
    s=sorted(vals)
    j=.95*(len(s)-1)
    k=int(j)
    return s[k]+(j-k)*(s[min(k+1,len(s)-1)]-s[k])
def med(a):return st.median(a)
def write(name,rows):
    with (HERE/name).open('w')as f:
        w=csv.DictWriter(f,list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader();w.writerows(rows)

def windows():
    own=readrows('locks_track4a.jsonl')
    peer=readrows(HERE.parent/'track4b_rfam_and_pack/locks_track4b.jsonl')
    conflicts=[]
    for i,x in enumerate(own):
        assert x['cpu']==[*range(32,48),*range(96,112)]and x['gpu']==0 and x['lock']==str(LOCK)
        assert now(x['start'])<=now(x['end'])
        for y in own[:i]+peer:
            if max(now(x['start']),now(y['start']))<min(now(x['end']),now(y['end'])):
                conflicts.append((x['name'],y.get('stage',y.get('name'))))
    return dict(own=len(own),peer=len(peer),last_peer_end=peer[-1]['end'] if peer else None,
        conflicts=conflicts,failed=[x['name']for x in own if x['status']!='OK'])

def reduce_arm(tag,mode,pairs,keys,batches):
    rows=readrows(tag+'.jsonl')
    assert len(rows)==26
    assert len({x['run_id']for x in rows})==26
    assert len({x['output']for x in rows})==1
    assert len({x['cache']for x in rows})==1
    expected=[]
    for a,p,i,j in schedule():
        if p=='warm':expected.append((a,'warmup',i,j))
        expected.append((a,p,i,j))
    assert [(r['arm'],r['phase'],r['rep'],r['pos'])for r in rows]==expected
    window=next(x for x in readrows('locks_track4a.jsonl')if x['name']==tag)
    assert window['status']=='OK'
    eligible=[]
    for r in rows:
        cpu=r['arm']=='A'
        assert now(window['start'])<=now(r['start'])<=now(r['end_check'])<=now(window['end'])
        assert window['pid']==r['pid'] and r['proof']['files']==180
        assert r['workers']==(4 if cpu else mode)
        assert r['threads']<=6 and max(r['rss_sum_kib'],r['rss_kib'])<=64*1024**2
        assert len(r['queries'])==60 and [q['index']for q in r['queries']]==list(range(60))
        if not cpu:
            ms=r['metrics']
            assert len(ms)==60 and len({m['pid']for m in ms})==mode
            assert {m['key']for m in ms}=={q['key']for q in r['queries']}
            assert all(m['parts']>=1 and m['assets']<.7*2**30 and m['dev']<=4*2**30 and
                m['slot_used']<=2**31 and not m['audit']for m in ms)
            for k,v in dict(uid_pairs=19728,count=70773,cells=603032992,sp=520771024,returned=11871902).items():
                assert sum(m[k]for m in ms)==v
            eligible+=ms
        base={k:r[k]for k in ('tag','run_id','arm','backend','workers','phase','rep','pos')}
        for q in r['queries']:
            keys.append(dict(**base,**{k:q[k]for k in ('index','key','row','L','seconds','classify_s',
                'intermediate_s','pack_s','write_s','scanned','n_nom')}))
        batch=dict(**base,**{k:r[k]for k in ('wall_s','batch_s','inner_s','threads','rss_kib','rss_sum_kib','output')})
        for k in ('h2d','compute','d2h','service_s','prep_s','pre_u_s','wait_service_s','finish_audit_s','sp','meta','returned'):
            batch[k]=sum(m[k]for m in r['metrics'])if not cpu else None
        batches.append(batch)
    times={}
    for phase,n in [('cold',3),('warm',5)]:
        group=[x for x in rows if x['phase']==phase]
        measures=[]
        for i in range(n):
            pair=[x for x in group if x['rep']==i]
            c,g=sorted(pair,key=lambda x:x['arm'])
            speed=c['wall_s']/g['wall_s']
            line=dict(tag=tag,phase=phase,rep=i,order=''.join(x['arm']for x in pair),cpu4_s=c['wall_s'],
                 cuda_s=g['wall_s'],ratio=speed,cpu_id=c['run_id'],cuda_id=g['run_id'])
            pairs.append(line);measures.append(line)
        ratio=[m['ratio']for m in measures]
        arm_med=[med(m[k]for m in measures)for k in ('cpu4_s','cuda_s')]
        d=dict(cpu_s=arm_med[0],gpu_s=arm_med[1],paired_speedup=med(ratio),wins=sum(v>1 for v in ratio),
               ratios=ratio,ratio_of_medians=arm_med[0]/arm_med[1])
        samples=[[q['seconds']for r in group if r['arm']==side for q in r['queries']]for side in ('A','B')]
        assert all(len(lst)==n*60 for lst in samples)
        d.update(cpu_key_p95_s=p95(samples[0]),gpu_key_p95_s=p95(samples[1]),keys_per_arm=len(samples[0]))
        d['key_ratio']=d['gpu_key_p95_s']/d['cpu_key_p95_s']
        if phase=='warm':
            gpu_batches=[r for r in batches if r['tag']==tag and r['phase']=='warm' and r['arm']=='B']
            d['gpu_sums_median']={k:med(r[k]for r in gpu_batches)for k in ('h2d','compute','d2h','service_s',
                  'prep_s','pre_u_s','wait_service_s','finish_audit_s','sp','meta','returned')}
        times[phase]=d
    h=times['warm'];c=times['cold']
    gates=dict(paired_speed=h['paired_speedup']>=1.25,hot_wins=h['wins']>=4,
        cold=c['gpu_s']<=c['cpu_s'],key_p95=h['gpu_key_p95_s']<=h['cpu_key_p95_s'],four_workers=mode==4)
    return dict(gpu_workers=mode,cpu_workers=4,timing=times,gates=gates,
        proof_runs=len(rows),proof_files=180*len(rows),output_digest=rows[0]['output'],cache_payload=rows[0]['cache'],
        high=dict(threads=max(r['threads']for r in rows),gpu_threads=max(r['threads']for r in rows if r['arm']=='B'),
        sum_peak_rss_kib=max(r['rss_sum_kib']for r in rows),
        **{k:max(m[k]for m in eligible)for k in ('assets','slot_used','dev','hi')}))

def main():
    peer=windows()
    assert not peer['conflicts']
    assert (HERE/'preflight.log').read_text().count(': OK\n')==27
    audit=read('audit_all.json')
    probes=read('negatives.json')
    assert audit['audit_differences']==0 and audit['steps']==[70773,69152,54017] and sum(audit['steps'])==193942
    assert audit['wave_cells']==[603032992,584487916,502256327] and sum(audit['wave_cells'])==1689777235
    assert audit['stops']==[1380,241,11,15124,54017] and sum(audit['stops'])==70773
    assert audit['files']==dict(files=180,fields=37,keys=60,elements=9754681,paths=5935951,deep=True)
    assert probes['zero_differences'] and probes['split_parts']>=2 and len(probes['rejected'])>=12
    assert len(readrows('audit_all.jsonl'))==60
    for name in ('dispatch_one','dispatch_max'):
        r=read(name+'.json')
        assert len(r)==2 and r[0]['check']==audit['files'] and r[1]['check']['files']==18
    facade=read('package_check.json')
    assert all(facade[k] for k in ('relative_import','missing_rejected','changed_library_rejected',
                                  'lookup','wrong_identity_rejected','cleanup'))
    assert [s['form'] for s in facade['reference_matches']]==['index','key','record']
    assert all(s['fields']==10 and s['map_elements']>0 for s in facade['reference_matches'])
    assert facade['threads']['threads']<=6
    pairs=[];keys=[];batches=[]
    one=reduce_arm('paired_one_ok',1,pairs,keys,batches)
    maximum=reduce_arm('paired_max',3,pairs,keys,batches)
    assert one['output_digest']==maximum['output_digest']
    assert one['cache_payload']==maximum['cache_payload']
    write('pairs.tsv',pairs);write('batches.tsv',batches);write('per_key.tsv',keys)
    release='PROMOTE_AUTO' if all(maximum['gates'].values())else 'EXPLICIT_EXPERIMENTAL_ONLY'
    data=dict(track='4A',contract='FullEvidenceV1',mode='exact',backend='cuda-exact',
        frozen_manifest_sha256=digest(AUDIT/'PHASE4_FROZEN_MANIFEST.json'),
        adapter_sha256=digest('gpu_classify_adapter.py'),lib4_sha256=digest('lib4.sha256'),
        raw_hashes={k:digest(k)for k in ('audit_all.jsonl','paired_one_ok.jsonl','paired_max.jsonl')},
        proofs=dict(inputs=25,audit=audit,probes=probes,facade=facade,contracts='PASS'),
        comparison=dict(one=one,maximum=maximum),locks=peer,decision=release,
        reference='frozen P3 integrated package, cpu-exact, default mmap, P3 pack, dynamic 4 workers',
        limits='GPU parent plus 3 CUDA helper threads and <=2 single-thread CPU producers',
        warmup='one full preheat per independent hot-arm interpreter before its measured batch',
        cold='pre-execve until search_full returned, includes validation and manifest publication',
        hashes_verified_during_trials=180*len(batches),p95='linear across 300 per arm, timed at reference.full')
    (HERE/'parity_track4a.json').write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(release,peer)
    for mode in (one,maximum):print(mode['gpu_workers'],mode['timing'],mode['gates'],mode['high'])
if __name__=='__main__':main()
