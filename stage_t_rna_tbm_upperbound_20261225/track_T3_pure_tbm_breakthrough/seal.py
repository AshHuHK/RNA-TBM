from predict import *
from collections import Counter
cfg=locked()
assert os.environ.get('T3_MODE','blind')=='blind'
preds=[metadata2(x)for x in load(T2/'input/query.json')]
assert len(preds)==39
stats=Counter();checks=[];S=Path('BLIND.sha256')
assert not S.exists()
def assemble(mo,compact):
 c=mo['cut']
 left,m=coords(idx[mo['left']],np.array(mo['left_map']),compact)
 right,n=coords(idx[mo['right']],np.array(mo['right_map']),compact)
 R=np.array(mo['R']);t=np.array(mo['t'])
 assert abs(np.linalg.det(R)-1)<1.e-6
 return np.vstack([left,right@R+t]).astype('f'),np.r_[m,n]
for q in preds:
 k=q['tid'];L=q['length']
 info=load('blind/'+k+'.json')
 stats['gate']+=int(info['gate'])
 assert info['gate']==(info['plddt']>=50 and info['ptm']>=.33)
 for sc,obj in info['pools'].items():
  legal=keepdate(q,sc)
  rows=obj['rows'];B=obj['budget']
  assert B['20']['dual']==B['40']['dual'][:20]
  for key,z in rows.items():
   j=idx[key];assert legal[j]
   for m in z['maps']:
    a=np.array(m);y=a[a>=0]
    assert a.size==L and len(y)>=3 and np.all(np.diff(y)>0)and y[-1]<lens[j]
    stats['paths']+=1
   if not info['gate']:assert z['maps'][3]==z['maps'][4]and not z['override']
  for budget,bl in B.items():
   n=int(budget)
   for field in ['seq','dual']:
    jj=[idx[t] for t in bl[field]]
    assert len(set(units[jj]))==len(set(A[j]['pdb_id']for j in jj))==len(jj)==n
   assert all(rows[t]['retrieval']=='seq'for t in bl['dual'][::2])
   assert all(rows[t]['retrieval']=='fold'for t in bl['dual'][1::2])
   assert set(bl['dual'])==set(bl['combo'])==set(bl['ridge'])==set(bl['pair'])
   assert set(bl['seq'])==set(bl['pure'])
   if not info['gate']:assert bl['ridge']==bl['combo']
   mo=bl['mosaic']
   if mo.get('left'):
    a,b=idx[mo['left']],idx[mo['right']]
    assert legal[a]and legal[b]and A[a]['pdb_id']!=A[b]['pdb_id']and units[a]!=units[b]
   if mo['accepted']:
    assert 5.5<=mo['seam_c1']<=6.2 and 4.5<=mo['seam_c4']<=7.
    assert mo['sat']>=mo['old_sat']-1.e-7 and mo['min_c1']>=3.5 and mo['min_bead']>=2.
   stats['pool_budgets']+=1
   stats['mosaic_trigger']+=mo['cut']is not None
   stats['mosaic_pass']+=int(mo['accepted'])
  bl=B['40'];mo=bl['mosaic']
  path=Path('t3_best_pure_tbm_preds' if sc=='prior' else 'cut2021_preds')/(k+'.npz')
  with np.load(path) as z:
   x=z['coords_3bead'];m=z['mapped_mask'];f=z['per_res_confidence']
   assert x.shape==(4,L,3,3)and m.shape==f.shape==(4,L)and np.isfinite(x).all() and np.isfinite(f).all()
   assert np.all((f>=0)&(f<=1))and np.all(f[~m]==0)
   assert z['rerank_score'].shape==(4,)and np.all(np.diff(z['rerank_score'])<=0)
   for i,t in enumerate(bl['combo'][:4]):
    if i==0 and mo['accepted']:
     pred,mask=assemble(mo,True);tag=mo['left']+'+'+mo['right']
    else:
     pred,mask=coords(idx[t],np.array(rows[t]['maps'][4]),True);tag=t
    assert np.array_equal(pred,x[i])and np.array_equal(mask,m[i])and z['tid'][i]==tag
    stats['replayed_template_only']+=1
  stats['archives']+=1
  checks.append([k,sc,int(info['gate']),len(obj['backfill']),int(mo['accepted'])])
files=[Path('LOCKED_T3_CONFIG.json'),Path('LOCKED.sha256'),Path('seal.py')]+[p for sub in ['blind','t3_best_pure_tbm_preds','cut2021_preds']for p in sorted(Path(sub).glob('*'))]
assert len(files)==120
save('blind_qc.json',dict(utc=now(),stats=dict(stats),order=['qid','scope','gate','backfill','mosaic_pass40'],queries=checks))
files.append(Path('blind_qc.json'))
with S.open('x')as h:
 for p in files:h.write(digest(p)+'  '+str(p)+'\n')
print(now(),dict(stats),digest(S))
