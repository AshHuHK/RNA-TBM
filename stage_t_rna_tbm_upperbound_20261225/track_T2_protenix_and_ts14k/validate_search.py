"""Cross-check every coordinate bundle against its 0-based mapping and independent training lookup."""
from common import *
guard()
import numpy as np
assert active();verify('RETRIEVAL.sha256')
D={r['tid']:r for r in load_corpus('train_templates')}
Q={q['id']:q for q in queries()}
results=load('protenix3d_fold_search_top20.json')['queries']
assert len(results)==39
rows=[]
for r in results:
 q=Q[r['id']];n=q['L']
 for scope in ('prior','cut2021'):
  pool=r[scope];d=pool['released_before'];assert d==(q['release']if scope=='prior'else '2021-10-01')
  assert pool['records']==sum(x['release_date']<d and x['length']*2>=n and x['length']<=2*n for x in D.values())
  check(pool['coords'],pool['coords_hash'])
  arrays=dict(np.load(pool['coords']))
  for name,key in [('geom','top20'),('raw_geom','top20_without_dedup'),('same_nw','top20'),('nw','nw_top20')]:
   z=pool[key];g='geom'in name
   assert len(z)==20 and len({h['tid'] for h in z})==20
   if name!='raw_geom':assert len({D[h['tid']]['seq'].replace('X','N')for h in z})==20
   if name!='same_nw':assert (np.diff([h['score'if g else'nw_score']for h in z])<=1e-10).all()
   besterr=0.
   for j,h in enumerate(z):
    t=D[h['tid']];assert t['tid']==arrays[name+'_tid'][j] and t['release_date']==h['date']<d and t['pdb_id']!=q['pdb']
    a,b=np.asarray(h['mapping'if g else'nw_mapping']).T
    assert a.min()>=0 and a.max()<n and b.min()>=0 and b.max()<t['length'] and (np.diff(a)>0).all()and (np.diff(b)>0).all()
    y=np.full((n,3,3),np.nan);y[a]=t['coords_3bead'][b]
    if g:
     R=np.array(h['R']);assert np.allclose(R.T@R,np.eye(3))and np.linalg.det(R)>.999999
     y=y@R+np.array(h['t'])
    x=arrays[name+'_direct'][j];assert np.array_equal(np.isfinite(x),np.isfinite(y))
    besterr=max(besterr,float(np.nanmax(abs(x-y))))
    assert np.array_equal(arrays[name+'_mask'][j],np.isfinite(x).any((1,2)))
   assert besterr<.0001
   rows.append(dict(id=q['id'],scope=scope,arm=name,n=20,max_coord_err=besterr))
tsv('CHECK_GEOMETRY.tsv',rows);log('mapping checks',len(rows)*20,max(z['max_coord_err']for z in rows))
