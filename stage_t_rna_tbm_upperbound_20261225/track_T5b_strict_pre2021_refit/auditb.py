"""Independently audit the cutoff, split, grid and fit candidate sets."""
from core3 import *
from commonb import *
d=load('train_dev.json')
dev=[r['tid']for r in d['dev']]
assert len(set(r['component']for r in d['dev']))==len(dev)==len(set(r['pdb_id']for r in d['dev']))==60
def dated(tids):
 t=[A[idx[k]]for k in sorted(set(tids))]
 assert t and max(a['release_date']for a in t)<='2021-09-30'
 p=set(a['pdb_id']for a in t);s=set(a['seq']for a in t)
 out=dict(n=len(t),pdb=len(p),n_seq=len(s),latest=max(a['release_date']for a in t))
 for name,q in panels.items():
  h=sorted({v['pdb']for v in q}&p);assert not h
  hits=sorted(v['id']for v in q if v['seq'].replace('N','X') in s)
  out[name]=dict(pdb_hits=h,seq_hits=hits)
 return out
def lcs(s,t):
 vals={c:sum(1<<i for i,b in enumerate(t)if b==c)for c in set(t)}
 R=0
 for c in s:
  x=R|vals.get(c,0);R=x&~(x-((R<<1)|1))
 return R.bit_count()
def splitcheck():
 assert set(d['kept'])|set(d['excluded'])==set(ids)and not set(d['kept'])&set(d['excluded'])
 assert set(dev)<=set(d['excluded'])
 kept=[A[idx[k]]for k in d['kept']]
 assert not set(r['pdb_id']for r in d['dev'])&set(a['pdb_id']for a in kept)
 seq=set(a['seq']for a in kept)
 high=0.;tested=0
 for r in d['dev']:
  s=r['seq']
  for t in seq:
   n,m=sorted((len(s),len(t)))
   if n*100<m*85:continue
   h=lcs(s,t)/n;high=max(high,h);tested+=1
   assert h<.85
 return dict(n_pairs=tested,max_lcs=high,components=d['num_components'],excluded=len(d['excluded']),kept=len(kept),dev=dated(dev),kept_audit=dated(d['kept']),inference=dated(ids))
if __name__=='__main__':
 if '--split'in sys.argv:
  z=splitcheck();save('SPLIT_QC.json',z);print(z);sys.exit()
 from devfit import RET,select1,getdev
 out=load('SPLIT_QC.json')
 grid=set();fit=set();fixed=set();audit={}
 for a in d['dev']:
  k=a['tid'];q=getdev(a);z=np.load('dev1d/'+k+'.npz')
  trial=[[ids[j]for j in select1(z,q,p,12)]for p in RET]
  for row in trial:grid.update(row)
  for folder,p,acc in [('devwork',load('dev_grid.json')['choice'],fit),('devfixed',load('cv_fixed.json')['p'],fixed)]:
   rec=load(folder+'/'+k+'_features.json')
   assert [ids[j]for j in select1(z,q,p,32)]==rec['tids']
   acc.update(rec['tids'])
  audit[k]=trial
 for name,ts in [('grid',grid),('grid_fit',fit),('fixed_fit',fixed)]:
  assert ts<=set(d['kept'])
  out[name]=dated(ts)
 save('grid_candidates.json',audit)
 save('EXPOSURE_QC.json',out)
 print({k:(v['n'],v['pdb'],v['latest'])for k,v in out.items()if isinstance(v,dict)})
