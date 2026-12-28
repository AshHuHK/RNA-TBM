"""Independent ledger replay using flat score rows and direct bootstrap indexing, no label access."""
from common import *
import subprocess,math
import numpy as np
from core3 import digest
subprocess.run(['sha256sum','-c','--quiet','BLIND_POST22.sha256'],check=True)
s=load('t5_post22_summary.json')
assert digest('BLIND_POST22.sha256')==s['unlock']['blind_sha256'] and s['lock']['utc']<s['unlock']['utc']
data=readtsv('t5_post22_per_query.tsv')
r={(v['qid'],v['budget'],v['readout'],v['stage']):v for v in data}
assert len(r)==len(data)==47*2*2*(len(set(s['plan']['stages'])|{'Gate','Oracle','Protenix'}))
n=0;intervals=0
for (k,b,h,a),v in r.items():
 get=lambda x:r[k,b,h,x]
 er=lambda row:float(row['rmsd_3bead'])
 if a=='Gate':assert v['tid']==get(v['route'])['tid']
 if a=='Oracle':assert er(v)==min(er(get('Protenix')),er(get('Reranker')))
 if h=='best':assert er(v)<=er(r[k,b,'rank1',a])
 if a=='Reranker':
  with np.load(Path('t5_best_pure_tbm_preds' if b=='20'else 't5_budget40_preds')/(k+'.npz'))as f:
   i=int(v['rank'])-1
   assert f['tid'][i]==v['tid']and round(float(f['mapped_mask'][i].mean()),4)==float(v['coverage'])
for c,co in s['cohorts'].items():
 ids=co['ids'];ns=len(ids)
 assert len({r[k,'20','rank1','Gate']['pdb']for k in ids})==ns
 j=np.random.default_rng(161).integers(ns,size=(10000,ns))
 for b in ('20','40'):
  for h in ('rank1','best'):
   def vector(a,key='rmsd_3bead'):return np.array([float(r[k,b,h,a][key]) for k in ids])
   for a,metrics in co['budget'][b]['scores'][h].items():
    for key,d in metrics.items():
     x=vector(a,key);assert abs(x.mean()-d['mean'])<1e-9 and abs(np.median(x)-d['median'])<1e-9
     n+=1
   for names,result in co['budget'][b]['contrasts'][h].items():
    x,y=names.split('->')
    z=vector(x)-vector(y)
    ci=np.percentile(z[j].mean(1),[2.5,97.5])
    t=result['rmsd_3bead']
    assert np.max(abs(ci-np.array(t['ci95'])))<1e-9 and abs(z.mean()-t['mean'])<1e-9
    intervals+=1
dump('REPLAY_QC.json',dict(rows=len(r),metric_mean_median_pairs=n,rmsd_intervals=intervals,CI_check='10,000 direct paired PDB resamples per stratum in flat-table order sorted by qid. Absolute error under 1e-9.',all_pass=True))
print('verified',len(r),n,intervals)
