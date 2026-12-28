from mcommon import *
from collections import Counter
from itertools import combinations
man=load('m2_manifest.json');samples=man['samples'];Q={r['key']:r for r in man['entries']}
refit=load('REFIT_QC.json');tier=load('TIER_QC.json');qc=load('BUILD_QC.json')['totals']
R=Path('reranker_refit');dev=load(R/'dev_queries.json')
def metrics(rows):
 hits=[h for q in rows for h in q['hits']]
 def tier_stats(lab):
  hs=[h for h in hits if h['tier']==lab]
  return dict(hits=len(hs),pdb=len(set(h['pdb']for h in hs)),median_c1=float(np.median([h['coverage']for h in hs])),n_low_direct=sum(h['coverage']<.5 for h in hs),align_lt_half=sum(h['align_coverage']<.5 for h in hs),n_aligned_lt5=sum(h['n_aligned']<5 for h in hs),exact_id=sum(h['n_match']==h['n_aligned']for h in hs),exact_canonical=sum(q['seq_sha256']==h['tpl_seq_sha256']for q in rows for h in q['hits']if h['tier']==lab))
 return dict(keys=len(rows),empty=sum(not r['K']for r in rows),std_full=sum(r['n_std']==8 for r in rows),any_std=sum(r['n_std']>0 for r in rows),any_high=sum(r['n_high']>0 for r in rows),std_counts=dict(Counter(r['n_std']for r in rows)),high_counts=dict(Counter(r['n_high']for r in rows)),standard=tier_stats('std_le95'),high=tier_stats('high_id'))
allstats=metrics(list(Q.values()));stats={};pd={}
for split in dict.fromkeys(s['split']for s in samples):
 group=[s for s in samples if s['split']==split]
 rr=[c for s in group for c in s['copies']]
 rows=[Q[k]for k in sorted(set(c['key'] for c in rr))]
 pd[split]={h['pdb']for r in rows for h in r['hits']}
 stats[split]=dict(samples=len(group),copies=len(rr),**metrics(rows))
assert len(set(s['target_pdb']for s in samples))==721
counts=load('meta/classify.json')
compact=sum(q['size']for q in Q.values())
runs={p.name[:-9]:load(p)for p in Path('logs').glob('*_run.json')if p.stem not in ['summary_run','release_run']}
assert all(x['rc']==0 for x in runs.values())
maxmem=max(sum(r['max_rss_bytes']for r in runs.values()if r['t0']<=t<=r['t1'])for t in [r['t0']for r in runs.values()])
gpu=[load(p)for p in ['prior/ri_run.json','prior/mono_target.json','prior/mono_dev.json']]
st0=int(Path('logs/epoch').read_text())
elapsed=max(r['t1']for r in runs.values())-st0
z=dict(elapsed_s=elapsed,max_concurrent_stage_rss_bound=maxmem,peak_alloc=max(r['peak_gpu_bytes'] for r in gpu),peak_reserved=max(r['reserved_gpu_bytes']for r in gpu),durations={k:round(v['duration'],2)for k,v in runs.items()})
pairs={a+' | '+b:len(pd[a]&pd[b])for a,b in combinations(stats,2)}
short=[dict(key=k,n_std=q['n_std'],n_high=q['n_high'],counts=q['counts'])for k,q in Q.items()if q['n_std']<8]
save('STEP1_COUNTS.json',dict(summary=allstats,by_group=stats,shared_template_pdb=pairs,underfilled=short,measurements=z,npz_bytes=compact))
for k,v in stats.items():print(k,v['samples'],v['copies'],v['keys'],v['std_full'],v['standard']['hits'],v['any_high'],v['high']['hits'])
print(allstats,z,compact)
