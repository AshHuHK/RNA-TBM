"""After the timed window, check sealed blind bundles and publish a read-only input index for AGY.
This module has no reference to a ground truth loader or target coordinates."""
from runner import HERE,WORK,AUDIT,BASE,emit,sync
from pathlib import Path
import os,json,time,hashlib,statistics
from collections import Counter,defaultdict
import numpy as np
from common import require,sha,source
from blind import METHODS,PANELS,canon,read
def lines(p):
    return [json.loads(z)for z in p.read_text().splitlines()]
def store(name,rows,jsonl=False):
    dest=WORK/name
    with dest.open('x')as f:
        if jsonl:
            for row in rows:f.write(json.dumps(row,allow_nan=False,sort_keys=True)+'\n')
        else:json.dump(rows,f,sort_keys=True,allow_nan=False,ensure_ascii=False,indent=2);f.write('\n')
        f.flush();os.fsync(f.fileno())
def audit_series(dest):
    locks=lines(dest/'locks_p0_v2.jsonl')
    require(len(locks)==1 and locks[0]['ok'],'formal lock')
    w=locks[0]
    require(w['lock']==str(AUDIT/'TIMING_LOCK')and w['cpu_affinity']==list(range(32,48))+list(range(96,112))and w['gpu_visible']=='0','reservation')
    timing=lines(dest/'timings_p0_v2.jsonl')
    children=lines(dest/'children.jsonl')
    resources=lines(dest/'resource_monitor.jsonl')
    require(len(children)==len(resources)==104 and len(timing)==len({x['tag']for x in timing})==182,'jobs')
    jobset={};end=w['start']
    for ch,resource in zip(children,resources):
        job=tuple(ch[k] for k in ('panel','arm','workers','label'))
        require(job not in jobset and ch['returncode']==0 and list(job)==resource['process_job'],'child job',job)
        require(end<=ch['start']<=resource['start']<=resource['end']<=ch['end']<=w['end'],'lock chronology',job)
        end=ch['end']
        require(resource['peak_tree_rss_bytes']<=64*2**30 and resource['samples']>0,'host memory')
        jobset[job]=dict(child=ch,sample=resource)
    outputs=defaultdict(list)
    expected={}
    for panel in PANELS:
        legal=read(source('legal_rows_by_query.json' if panel=='post22' else 'legal_rows_'+panel+'.json'))['queries']
        expected[panel]=sum(min(128,v['n_legal'])for v in legal.values())
    for r in timing:
        p,arm,n=r['panel'],r['arm'],r['workers']
        proc=jobset[tuple(r['process_job'])]
        r['monitor']=proc['sample'];r['child_process_record']=proc['child']
        r['output_root']=str(dest)
        r['sampled_peak_tree_rss_bytes']=proc['sample']['peak_tree_rss_bytes']
        r['sampled_peak_threads']=proc['sample']['peak_threads_incl_lock_parent']
        require(arm in METHODS and p in PANELS and n in (1,4)and (arm!='R3'or p=='post22'),'route')
        require(r['gpu_peak_used_bytes']<=12*2**30 and not (any(r['legacy_calls'].values())or r['cpu_fallbacks']or r['dropped']),'limits')
        require(r['total_legal']==PANELS[p][1]and r['pair_count']==(20*PANELS[p][0]if arm=='R3'else PANELS[p][1]),'coverage')
        calls=r['gpu_calls'];nt=Counter()
        for x in calls:
            z=x['stats']
            require(z['valid_pairs']==z['fast']+z['wide']and z['trace_bytes']<=8*2**30,'routing')
            nt[x['step']]+=z['valid_pairs']
        require(nt['full_screen']==r['pair_count']and nt['continuation']==r['n_continued']and nt['missing_S10']==r['n_extra_s10'],'extra accounting')
        require(nt[dict(G0='G0_top4',R3='R3_fixed20').get(arm,'joint_shortlist')]==dict(G0=4*PANELS[p][0],R3=20*PANELS[p][0]).get(arm,expected[p]),'supply size',p,arm,nt)
        require(len(r['queries'])==PANELS[p][0],'queries')
        r['multimodal_worker_sum_s']=sum(x['pairridge_s']for x in r['queries'])
        r['rebuild_worker_sum_s']=sum(x['rebuild_s']for x in r['queries'])
        r['gpu_extra_s10_s']=sum(x['s']for x in calls if x['step']=='missing_S10')
        r['continuation_native_s']=sum(x['s']for x in calls if x['step']=='continuation')
        path=dest/r['output']
        require(sha(path/'bundle_manifest.json')==r['bundle_manifest_sha256'],'raw manifest')
        m=read(path/'bundle_manifest.json')
        require(m['extra_meta']['arm_semantic_sha256']==r['semantic_sha256']and m['method_id']==METHODS[arm]and m['n_queries']==PANELS[p][0]and len(m['coord_files'])==PANELS[p][0],'bundle shape')
        require(sha(path/'predictions.jsonl')==m['predictions_jsonl_sha256']and all(sha(path/k)==v for k,v in m['coord_files'].items()),'bundle file integrity')
        outputs[p,arm].append(r)
    require(len(outputs)==13,'routes')
    metrics=[]
    for (p,arm),vals in sorted(outputs.items()):
        require(len(vals)==14 and len({r['semantic_sha256']for r in vals})==1,'drift',p,arm)
        for wcount in (1,4):
            for stage,n in [('warmup',1),('cold',3),('warm',3)]:
                group=[r for r in vals if r['stage']==stage and r['workers']==wcount]
                require(len(group)==n,'count',p,arm,wcount)
                med={k:statistics.median(z[k]for z in group)for k in ('wall_s','startup_s','batch_s','matcher_s','native_s','matching_process_s','sequence_s','rerank_rebuild_s','write_sync_s','gpu_extra_s10_s','continuation_native_s','multimodal_worker_sum_s','rebuild_worker_sum_s')}
                metrics.append(dict(panel=p,arm=arm,workers=wcount,stage=stage,repetitions=n,median=med))
    return timing,outputs,metrics,locks
def inspect_primary(dest,outputs):
    primary=[]
    for (panel,arm),values in sorted(outputs.items()):
        x,=[r for r in values if r['output'].startswith('bundles/')]
        p=dest/x['output'];manifest=p/'bundle_manifest.json';m=read(manifest)
        require(x['workers']==4 and x['stage']=='cold'and x['tag'].endswith('cold1_0'),'primary')
        qfile=source('post22_47_blind_queries.json'if panel=='post22'else 'val39_blind_queries.json')
        lfile=source('legal_rows_by_query.json'if panel=='post22'else 'legal_rows_'+panel+'.json')
        qs=read(qfile);legal=read(lfile)['queries']
        preds=lines(p/'predictions.jsonl')
        require(len(qs)==len(preds)==PANELS[panel][0],'count')
        valid=slots=0;reasons=Counter();extras=0
        for q,r in zip(qs,preds):
            k=q['tid'];l=legal[k]
            require(k==r['tid']and q['q_idx']==r['q_idx']and r['legal_rows_sha256']==l['legal_rows_sha256']and r['n_legal']==l['n_legal'],'pair')
            require(len(r['slots'])==4 and len(r['candidate_ids'])==r['n_candidates']==(4 if arm[0]=='G'else 20),'slot count')
            require(len({u['tpl_uid']for u in r['slots']})==len({u['tpl_pdb_id'] for u in r['slots']})==4,'dedup')
            extras+=len(r['extra_s10'])
            with np.load(p/'coords'/(k+'.npz'),allow_pickle=False)as z:
                for j,u in enumerate(r['slots']):
                    slots+=1
                    require(u['slot_idx']==j and u['tpl_row_id']in l['legal_rows']and u['tpl_tid']in r['candidate_ids']and np.isfinite(u['score']),'slot')
                    require(not u['is_fallback']and not u['is_synthetic_fill'],'unexpected fill')
                    mp=np.asarray(u['mapping'],int).reshape(-1,2)
                    require((mp>=0).all()and (np.diff(mp,axis=0)>0).all()and len(mp)==u['n_aligned'],'mapping')
                    if not u['valid_hit']:
                        reasons[u['fail_reason']]+=1
                        require(u['coord_key']is None,'failure coords')
                        continue
                    name=u['coord_key'];a=z[name];mk=z[name+'_direct_c1']
                    require(a.shape==(q['length'],3,3)and np.isfinite(a).all()and hashlib.sha256(a.tobytes()).hexdigest()==u['pred_sha256'] and mk.dtype==np.bool_ and int(mk.sum())==u['n_direct_c1']>=3,'coords')
                    valid+=1
        require(extras==x['n_extra_s10'],'extras')
        primary.append(dict(panel=panel,arm=arm,method_id=METHODS[arm],bundle_dir=str(p),bundle_manifest=str(manifest),
             bundle_manifest_sha256=sha(manifest),predictions_jsonl_sha256=m['predictions_jsonl_sha256'],semantic_sha256=x['semantic_sha256'],
             template_pkl_sha256=m['pool_sha256'],legal_pools_sha256=sha(lfile),queries_sha256=sha(qfile),n_queries=len(qs),
             n_legal_pairs=PANELS[panel][1],n_screen=x['pair_count'],n_slots=slots,valid_slots=valid,invalid_slot_reasons=dict(reasons),
             extra_s10=extras,continuation=x['n_continued'],screen_fast=x['gpu_calls'][0]['stats']['fast'],screen_wide=x['gpu_calls'][0]['stats']['wide']))
    return primary

def main():
    dest=Path(os.environ['DEST']).resolve()
    timing,outputs,metrics,locks=audit_series(dest)
    primary=inspect_primary(dest,outputs)
    x,=lines(dest/'parity_lock/locks_p0_v2.jsonl')
    require(x['ok']and x['start']>=locks[0]['end'],'separate non-timing audit')
    locks[0].update(stage='official blind trials',directory=str(dest),launched_children=104)
    x.update(stage='untimed G0 historical replay',directory=str(dest/'parity_lock'),launched_children=1)
    parity,=lines(dest/'g0_historical_parity.jsonl')
    require(parity['status']=='PASS','historical audit')
    locks.append(x)
    summary=dict(peak_gpu_used_bytes=max(v['gpu_peak_used_bytes']for v in timing),
       peak_cpu_threads=max(v['sampled_peak_threads']for v in timing),peak_tree_rss_bytes=max(v['sampled_peak_tree_rss_bytes']for v in timing),
       cpu_workers=[1,4],blas_threads=1,threads_scope='100ms parent + workers + CUDA helpers. Shared pages counted in each process RSS. Warm repeats share a single process monitor record.',
       gpu_scope='cudaMemGetInfo device total used including background memory. Sampled before/after allocation and after final device sync. Fixed allocations.',
       background_before=dict(gpu0_used_mib=2456,gpu1_used_mib=2456),
       workloads=len(outputs),trial_records=len(timing),measured=sum(r['stage']!='warmup'for r in timing),warmups=sum(r['stage']=='warmup'for r in timing),
       legacy_calls=0,cpu_fallbacks=0,dropped=0)
    store('timings_p0_v2.jsonl',timing,True)
    store('locks_p0_v2.jsonl',locks,True)
    store('timing_summary_p0_v2.json',dict(scope='Recorded full-resolution seconds. Medians over each group independently. No outlier removal.',resources=summary,measurements=metrics))
    store('blind_bundles_manifest.json',dict(schema='Wave1CB-1',primary='4w first cold, all semantic hashes identical in 14 repetitions per panel and arm',
        precomputed_inputs='Shared v0.5.0 predicted 3D and, in R arms, verified P1 first-pass feature snapshots. Fresh model inference not timed.',
        panels={p:[a for k,a in outputs if k==p]for p in PANELS},bundles=primary,n_bundles=len(primary),n_slots=sum(x['n_slots']for x in primary),
        valid_slots=sum(x['valid_slots']for x in primary),timing_sha256=sha(WORK/'timings_p0_v2.jsonl'),locks_sha256=sha(WORK/'locks_p0_v2.jsonl'),
        timings=str(WORK/'timings_p0_v2.jsonl'),locks=str(WORK/'locks_p0_v2.jsonl'),historical_parity=str(dest/'g0_historical_parity.jsonl'),
        fingerprint_sha256=sha(WORK/'WAVE1CA_CODEX1.sha256'),resources=summary))
    print('VERIFIED',summary)
    for m in metrics:
        if m['workers']==4 and m['stage']=='warm':
            print(m['panel'],m['arm'],*[round(m['median'][name],6)for name in ('native_s','matcher_s','sequence_s','rerank_rebuild_s','wall_s')])
if __name__=='__main__':main()
