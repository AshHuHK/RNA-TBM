"""Unseal validation labels for independent scoring only after all predictions, mappings and controls are locked."""
from common import *
import numpy as np
sys.path.insert(0,str(tbm/'scripts'))
import tbm_metrics as mt
from collections import defaultdict
def restricted(event,args):
 if event=='open'and isinstance(args[0],(bytes,str)):
  s=os.fsdecode(args[0])
  if s.endswith('val_queries_39.pkl') and os.path.abspath(s)==str(corpus/'val_queries_39.pkl'):return
 block(event,args)
sys.addaudithook(restricted)
def val():
 assert active() and Path('UNLOCK.json').exists()
 assert load('UNLOCK.json')['lock']==sha('BLIND.sha256')
 verify('BLIND.sha256')
 check(tbm/'scripts/tbm_metrics.py',load('input/source.json')['hashes'][str(tbm/'scripts/tbm_metrics.py')])
 check(corpus/'val_queries_39.pkl',load('UNLOCK.json')['val_after_lock_sha256'])
 data=load_corpus('val_queries_39')
 D={r['tid']:r for r in data}
 assert len(D)==len(data)==39
 for q in queries():
  x=D[q['id']]
  assert x['seq'].replace('X','N').replace('T','U')==q['seq']and x['length']==q['L']and x['release_date']==q['release']
  assert x['v961_ref']['qid']==q['id']
 return D
def strata(rows):
 return dict(all=rows,low=[r for r in rows if r['v961_ident']<.55],high=[r for r in rows if r['v961_ident']>=.55],long=[r for r in rows if r['L']>=250],short=[r for r in rows if r['L']<=60])
def average(rows,key):
 a=[float(r[key])for r in rows if r.get(key)is not None]
 return float(np.mean(a)) if a else None
def means(rows,keys):return {k:average(rows,k)for k in keys}
def delta(rows,key,base):
 groups=defaultdict(list)
 for r in rows:groups[r['pdb']].append(float(r[key])-float(r[base]))
 v=list(groups.values());M=len(v);z=np.array([sum(a)for a in v]);n=np.array([len(a)for a in v])
 rng=np.random.default_rng(20261225);a=rng.integers(M,size=(10000,M))
 b=z[a].sum(1)/n[a].sum(1)
 return dict(delta=float(z.sum()/n.sum()),ci95=np.quantile(b,[.025,.975]).tolist(),pdb_clusters=M,bootstrap=10000)
def reference(r):
 return dict(id=r['tid'],pdb=r['pdb_id'],L=r['length'],**r['v961_ref'])
def pack(row,pred,prefix):
 for metric,k in [('rmsd_3bead','rmsd'),('tm_c1','tm'),('lddt_c1','lddt'),('chain_id','chain')]:row[prefix+'_'+k]=pred[metric]
def unlock():
 assert active() and not Path('UNLOCK.json').exists()
 verify('BLIND.sha256')
 for k in ('RETRIEVAL','PRED2D','PRED3D','INPUT','INDEX'):verify(k+'.sha256')
 f=corpus/'val_queries_39.pkl'
 dump('UNLOCK.json',dict(utc=now(),lock=sha('BLIND.sha256'),val_after_lock_sha256=sha(f),authorization='§152 scoring only. Unpickled validation input earlier solely to project sequence, ID, length and release. No validation coordinates in any retrieval, register, ranking, or feature inputs.'))
 log('locked evaluation opened',sha('BLIND.sha256'))
if __name__=='__main__':unlock()
