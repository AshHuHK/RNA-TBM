"""Exploratory post-score checks. No selection or fitting."""
from common import *
import numpy as np
S=load('t5_post22_summary.json');co=S['cohorts']
seq={a['id']:a['sequence_sha256']for a in queries()}
rows=readtsv('t5_post22_per_query.tsv')
by={(a['qid'],a['stage']):a for a in rows if a['budget']=='20' and a['readout']=='rank1'}
def info(k):return by[k,'Reranker']
def metric(k,s):return float(by[k,s]['rmsd_3bead'])
def diag(keys,byseq=False):
 keys=sorted(keys)
 groups=sorted({seq[k]for k in keys})if byseq else keys
 def select(k):return groups.index(seq[k]if byseq else k)
 u=np.array([select(k)for k in keys]);counts=np.bincount(u)
 m=len(groups);ix=np.random.default_rng(161).integers(m,size=(10000,m))
 out=dict(n=len(keys),n_single=sum(info(k)['n_chains_manifest']=='1'for k in keys),n_dev=sum(int(info(k)['pdb_in_dev_candidates'])for k in keys),n_exact=sum(int(info(k)['exact_in_pool'])for k in keys),unique_sequences=len({seq[k]for k in keys}),mean_length=float(np.mean([int(info(k)['length'])for k in keys])),ids=keys)
 for start,end in [('A_NW','Reranker'),('A_PairC2F','A_DualGeom'),('Protenix','Reranker')]:
  val=np.array([metric(k,start)-metric(k,end)for k in keys])
  sums=np.bincount(u,val)
  boot=sums[ix].sum(1)/counts[ix].sum(1)
  ind=sums/counts
  out[start+'->'+end]=dict(delta=float(val.mean()),CI=np.percentile(boot,[2.5,97.5]).tolist(),equal_group=float(ind.mean()),equal_group_ci=np.percentile(ind[ix].mean(1),[2.5,97.5]).tolist(),range_leave_one_group_out=[float(v)for v in (np.min((sums.sum()-sums)/(len(keys)-counts)),np.max((sums.sum()-sums)/(len(keys)-counts)))])
 return out
seqcheck={c:diag(g['ids'],True)for c,g in co.items()}
tab={c:diag([k for k in g['ids']if not int(info(k)['pdb_in_dev_candidates'])])for c,g in list(co.items())[:5]}
dump('sensitivity5.json',dict(note='Post hoc inference sensitivity only. No weights changed. 10,000 bootstrap samples, seed 161. Positive = improvement in Rank-1 compact RMSD.',by_exact_sequence=seqcheck,excluding_dev_by_group=tab))
for d in (seqcheck,tab):
 for k,g in d.items():
  print(k,g['n'],g['n_single'],g['n_dev'],g['unique_sequences'],g['A_NW->Reranker'])
