"""Derive paired summaries from sealed scores only. Never opens ground-truth structures."""
from common import *
import numpy as np,subprocess
from core3 import digest
P=load('PLAN.json');ex=load('exposure.json');o=load('input/overlap.json')
qc=load('BLIND_QC.json');unlock=load('UNLOCK.json')
assert digest('BLIND_POST22.sha256')==unlock['blind_sha256']
subprocess.run(['sha256sum','-c','--quiet','BLIND_POST22.sha256'],check=True)
B=P['bootstrap'];d=B['direction'];metrics=list(d);main=metrics[0]
assert main=='rmsd_3bead'
budgets=['20','40']
stages=list(P['stages'])+['Protenix','Gate','Oracle']
keys={'rank1':stages,'best':stages,'matched':P['pipeline'][:5]}
cohorts=list(P['cohorts'])
db={};flat=[];raw=[];matched={b:[]for b in budgets}
def vector(z):return np.asarray([z[k]for k in metrics],float)
def meanrow(xs):return dict(zip(metrics,np.nanmean([vector(z)for z in xs],axis=0)))
def win(xs):return min(xs,key=lambda z:z[main])
for meta in queries():
 k=meta['id'];z=load('evaluation/'+k+'.json');m=z['meta'];p=load('blind/'+k+'.json')['pool']
 assert z['blind_hash']==unlock['blind_sha256'] and k==m['qid']
 m['gate_rank1_sample']=m.pop('sample')
 single=m['n_chains_manifest']==1
 g=[cohorts[0]]+([cohorts[1],cohorts[3 if m['strictly_novel_vs_pre2021']else 2]]if single else [cohorts[4]])
 if k in ex['no_dev_pdb']:g.append(cohorts[5])
 if k in ex['no_dev_pdb_or_exact_seq']:g.append(cohorts[6])
 m.update(cohorts=','.join(g),exact_in_pool=int(bool(o['exact_seq_matches'][k])),pdb_in_dev_candidates=int(m['pdb']in ex['any']['pdb_hits']),seq_in_dev=int(m['pdb']in ex['any']['sequence_hits']))
 item=db[k]=dict(groups=g,meta=m,n_unique=z['n_unique'])
 for b in budgets:
  bb=p['budget'][b]
  rr=item[b]=dict(rank1={},best={},matched={})
  def prediction(t,i,rank):return dict(z['templates'][t][i],tid=t,rank=rank,source='TBM')
  for s,(order,i)in P['stages'].items():
   v=[prediction(t,i,r+1) for r,t in enumerate(bb[order])]
   rr['rank1'][s]=v[0];rr['best'][s]=win(v[:4])
   if order=='dual':rr['matched'][s]=meanrow(v)
  for i,j in zip(range(4),range(1,5)):
   matched[b].append((k,i,[z['templates'][t][i][main]-z['templates'][t][j][main]for t in bb['dual']]))
  for h in ('rank1','best'):
   row=rr[h]
   pts=[dict(c,tid='sample_'+str(c['sample']),rank=ix+1,source='Protenix')for ix,c in enumerate(z['protenix'])]
   row['Protenix']=pts[0]if h=='rank1'else win(pts)
   row['Gate']=row[m['route']]
   row['Oracle']=win([row['Reranker'],row['Protenix']])
   for s in stages:
    result=row[s]
    limit=1 if h=='rank1'else 5 if result['source']=='Protenix'else 4
    flat.append(dict(**m,budget=int(b),stage=s,readout=h,top_k=limit,**result))
    assert all(np.isfinite(vector(result))) and result['rank']<=limit
  raw.extend(dict(qid=k,budget=int(b),stage=s,**a)for s,a in rr['matched'].items())
tsv('t5_post22_per_query.tsv',flat);tsv('t5_matched_means.tsv',raw)
print('scored',len(db),'distinct alignments',sum(r['n_unique']for r in db.values()),'readouts',len(flat))
def stat(y):
 ok=np.isfinite(y)
 if not ok.any():return dict(n=0,mean=None,median=None)
 return dict(n=int(ok.sum()),mean=float(y[ok].mean()),median=float(np.median(y[ok])))
def summary(x):return {m:stat(y) for m,y in zip(metrics,x.T)}
def pair(ref,new):
 y=(new-ref)*np.array(list(d.values()))
 if np.isfinite(y).all():boot=weights@y/len(y)
 else:
  den=weights@np.isfinite(y).astype(float)
  boot=np.divide(weights@np.nan_to_num(y),den,out=np.full_like(den,np.nan),where=den>0)
 bounds=np.nanpercentile(boot,[2.5,97.5],axis=0)
 return {m:dict(**stat(v),ci95=bounds[:,i].tolist(),wins=int((v>1e-8).sum()),ties=int((abs(v)<=1e-8).sum()),losses=int((v< -1e-8).sum()))for i,(m,v)in enumerate(zip(metrics,y.T))}
output={};tables=[];effects=[]
for name,n in P['cohorts'].items():
 ids=sorted(k for k,r in db.items()if name in r['groups'])
 assert len(ids)==len(set(db[k]['meta']['pdb']for k in ids))==n
 rng=np.random.default_rng(B['seed'])
 samples=rng.integers(n,size=(B['n'],n))
 weights=np.zeros((B['n'],n))
 np.add.at(weights,(np.arange(B['n'])[:,None],samples),1)
 assert np.all(weights.sum(1)==n)
 picks=np.array([db[k]['meta']['route']=='Protenix'for k in ids])
 entry=output[name]=dict(n=n,ids=ids,gate_protenix=int(picks.sum()),gate_tbm=int(n-picks.sum()),budget={},cross_budget={})
 def mat(b,h,s):return np.stack([vector(db[k][b][h][s])for k in ids])
 for b in budgets:
  totals={};contrasts={};extra={}
  for h,available in keys.items():
   maps={s:mat(b,h,s)for s in available}
   totals[h]={s:summary(a)for s,a in maps.items()}
   contrasts[h]={}
   for s,a in totals[h].items():
    line=dict(cohort=name,budget=b,readout=h,stage=s)
    for key,sub in a.items():
     for field,v in sub.items():line[key+'_'+field]=v
    tables.append(line)
   for a,c in P['paired_ref_to_new']:
    if a not in available or c not in available:continue
    test=a+'->'+c
    diffs=contrasts[h][test]=pair(maps[a],maps[c])
    if h=='matched':
     cand=np.array([v for k,i,v in matched[b] if k in ids and P['pipeline'][i]==a])
     assert cand.shape==(n,int(b))
     assert np.allclose(cand.mean(1),maps[a][:,0]-maps[c][:,0])
     diffs[main].update(candidate_wtl=[int((cand>0).sum()),int((cand==0).sum()),int((cand<0).sum())])
    for key,x in diffs.items():
     entry0=dict(cohort=name,budget=b,readout=h,comparison=test,metric=key)
     effects.append(dict(**entry0,**{f:y for f,y in x.items() if f!='ci95'},low=x['ci95'][0],high=x['ci95'][1]))
   if h!='matched':
    gain=maps['Reranker'][:,0]-maps['Protenix'][:,0]
    gap=maps['Gate'][:,0]-maps['Oracle'][:,0]
    assert np.all(gap>=0)
    extra[h]=dict(oracle_protenix=int((gain>0).sum()),oracle_ties=int((gain==0).sum()),oracle_tbm=int((gain<0).sum()),gate_optimal=int((gap==0).sum()),gate_misses_tbm_win=int(((gain<0)&picks).sum()),gate_misses_pt_win=int(((gain>0)&~picks).sum()),gate_regret_A=float(gap.mean()))
  entry['budget'][b]=dict(scores=totals,contrasts=contrasts,routing=extra)
 for h in ('rank1','best'):
  entry['cross_budget'][h]={s:pair(mat('20',h,s),mat('40',h,s))for s in ['SeqOnly_PairRidge','Reranker','Gate']}
 print(name,n,'gate',picks.sum(),end=' ')
 for s in ['A_NW','SeqOnly_PairRidge','Reranker','Protenix','Gate','Oracle']:
  print(s,*[round(mat('20',h,s)[:,0].mean(),4)for h in ['rank1','best']],end=' ')
 print()
tsv('t5_aggregate.tsv',tables);tsv('t5_contrasts.tsv',effects)
dump('t5_post22_summary.json',dict(plan=P,lock=qc,unlock=unlock,overlap=o,dev_exposure=ex,cohorts=output,unique_maps=sum(r['n_unique']for r in db.values()),raw_readouts=len(flat),cross_budget_direction='20->40. Positive favors 40.',stage_readouts='rank1, best (4 TBM or 5 Protenix, router chooses a source), matched (per-query candidate means on fixed lists)'))
