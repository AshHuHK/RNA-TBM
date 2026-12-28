"""Read-only phase-1 inputs, without any oracle scores or target structures."""
from pathlib import Path
import json
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parent
@lru_cache(1)
def index():
 return json.loads((ROOT/'rinalmo_train_per_nt/index.json').read_text())
@lru_cache(1)
def template_keys():
 return {tid:key for key,record in index().items()for tid in record['tids']}
@lru_cache(3)
def shard(name):
 return np.load(ROOT/'rinalmo_train_per_nt'/name,mmap_mode='r')
def template(tid):
 row=index()[template_keys()[tid]]
 return shard(row['shard'])[row['start']:row['stop']]
@lru_cache(1)
def val():
 with np.load(ROOT/'rinalmo_val39.npz')as z:
  return dict(zip(z['qid'],np.split(z['per_nt'],z['offsets'][1:-1])))
def query(qid):
 return val()[qid]
def residue_cosine(qid,tid):
 def unit(x):
  x=x.astype('f')
  return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1.e-12)
 return unit(query(qid))@unit(template(tid)).T
@lru_cache(1)
def db():
 return json.loads((ROOT/'rfam_soft_pp_anchors.json').read_text())
def anchors(qid,tid):
 """Return (query index, template index, query PP, template PP, Rfam accession, consensus column). Indices start at zero."""
 key=template_keys()[tid]
 out=[]
 for q in db()['queries'][qid]:
  f=q['accession']
  cm={col:(q['lo']+k,q['pp'][k]) for k,col in enumerate(q['match_col']) if col>=0}
  for t in db()['train'][f]:
   if key!=t['seq_sha1']:continue
   for k,col in enumerate(t['match_col']):
    if col in cm:
     i,p=cm[col]
     out.append((i,t['lo']+k,p,t['pp'][k],f,col))
 return out
