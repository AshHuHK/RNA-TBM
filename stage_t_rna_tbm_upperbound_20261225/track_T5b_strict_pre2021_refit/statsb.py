"""Compare exact coefficient swap and independent grid rerun. Keep whole PDBs in paired resampling."""
from commonb import *
verify('BLIND_T5B.sha256');verify('LOCKED.sha256')
cfg=load('LOCKED_T5B_PRE2021.json')
u=load('UNLOCK.json')
assert u['lock']==digest('LOCKED_T5B_PRE2021.json')and u['blind']==digest('BLIND_T5B.sha256')and u['utc']>cfg['utc']
R={p.stem:load(p)for p in sorted(Path('scores').glob('*.json'))}
assert len(R)==86
C=cfg['cohorts']
data={n:[]for n in C}
flats=[]
for k,r0 in R.items():
 meta=r0['meta']
 if meta['region']=='VAL39':
  gs=[C[7]]
 else:
  sc=meta['n_chains_manifest']==1
  gs=[C[0]]+([C[1],C[3]if meta['novel']else C[2]]if sc else [C[4]])
  if not meta['exact']:
   gs.append(C[5])
   if sc:gs.append(C[6])
 for c in gs:data[c].append(k)
 for b,d in r0['results'].items():
  for s,h in d.items():
   for mode,v in h.items():flats.append(dict(**meta,groups=','.join(gs),budget=b,stage=s,readout=mode,**v))
assert list(map(len,data.values()))==[47,29,12,17,18,42,26,39]
tsv('t5b_per_query.tsv',flats)
branches=['baseline','swap_only','grid_branch']
metrics=['rmsd_3bead','rmsd_mapped_3bead','tm_c1','lddt_c1','coverage']
orient=np.array([-1,-1,1,1,1])
names=list(next(iter(R.values()))['results']['20'])
tests=[]
for m in ('Reranker','Dual_Ridge','Pair_Ridge','SeqOnly_PairRidge','Gate'):
 for n0,n1 in [('baseline','swap_only'),('baseline','grid_branch'),('swap_only','grid_branch')]:tests.append((n0+'.'+m,n1+'.'+m))
for v in branches:
 tests.extend([(v+'.NW',v+'.Reranker'),('Protenix',v+'.Reranker'),(v+'.PairC2F',v+'.DualGeom'),(v+'.Dual_Ridge',v+'.Reranker'),(v+'.Reranker',v+'.Gate')])
tests.append(('baseline.NW','grid_branch.Reranker'))
out={};ledger=[];means=[]
def meta(k):return R[k]['meta']
for c,items in data.items():
 n=len(items)
 pdbs=sorted(set(meta(k)['pdb']for k in items));m=len(pdbs)
 assert m==(35 if c==C[-1] else n)
 pidx=[pdbs.index(meta(k)['pdb'])for k in items]
 draws=np.random.default_rng(163).integers(m,size=(10000,m))
 w=np.zeros((10000,m));np.add.at(w,(np.arange(10000)[:,None],draws),1)
 w=w[:,pidx];w/=w.sum(1,keepdims=True)
 stats=out[c]=dict(n=n,pdb=m,qids=items,budgets={})
 for budget in ['20','40']:
  res=stats['budgets'][budget]={}
  for h in ('rank1','best'):
   def get(k,s):return R[k]['results'][budget][s][h]
   def arr(s):return np.array([[get(k,s)[i]for i in metrics]for k in items],float)
   X={s:arr(s)for s in names}
   assert all(np.isfinite(x).all()for x in X.values())
   scores={};paired={}
   for s,x in X.items():
    scores[s]={key:dict(mean=float(v.mean()),median=float(np.median(v)))for key,v in zip(metrics,x.T)}
    means.append(dict(group=c,budget=budget,readout=h,method=s,**{k+'_'+a:v for k,p in scores[s].items()for a,v in p.items()}))
   for s0,s1 in tests:
    target=s0+'->'+s1
    diff=(X[s1]-X[s0])*orient;ci=np.percentile(w@diff,[2.5,97.5],axis=0)
    keep=sum(get(k,s0)['tid']==get(k,s1)['tid']for k in items)
    q=paired[target]=dict(same_tid=keep)
    for j,(name,v)in enumerate(zip(metrics,diff.T)):
     obj=q[name]=dict(delta=float(v.mean()),lo=float(ci[0,j]),hi=float(ci[1,j]),W=int((v>0).sum()),T=int((v==0).sum()),L=int((v<0).sum()))
     ledger.append(dict(group=c,budget=budget,readout=h,test=target,metric=name,same_tid=keep,**obj))
   res[h]=dict(scores=scores,paired=paired)
  if budget=='20':
   print(c,n,m,*[s+':'+','.join(str(round(res[h]['scores'][s][metrics[0]]['mean'],4))for h in ('rank1','best'))for s in ['baseline.NW','baseline.Reranker','swap_only.Reranker','grid_branch.Reranker']])
tsv('t5b_contrasts.tsv',ledger);tsv('t5b_aggregate.tsv',means)
save('t5b_strict_pre2021_summary.json',dict(locked=cfg,unlocked=u,cohorts=out,coefficient_stability=load('coefficients.json'),exposure=load('EXPOSURE_QC.json'),blind_sha256=digest('BLIND_T5B.sha256'),unique_tbm_maps=sum(r['unique_tbm_maps']for r in R.values()),notes='20 and 40 before mosaic. PDB bootstrap paired on query-weighted means, positive = improvement. Best by same full 3-bead RMSD winner across metrics. Historical baseline and weight-only control retain T3 alignment choices. Grid branch repeats T3 selection on early PDBs.'))
