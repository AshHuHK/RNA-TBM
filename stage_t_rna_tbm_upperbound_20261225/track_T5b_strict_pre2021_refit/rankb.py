"""Rerank sealed T3/T5 cut2021 lists and independently apply the early-only alignment grid."""
from commonb import *
from fold import *
import fold
def choose(x,z):return [x[int(i)]for i in np.argsort(-np.array(z),kind='stable')]
def zn(x):return (x-x.mean())/max(1.e-8,float(x.std()))
def rerank(pool,b,model,f,check=False):
 r=pool['budget'][b];rows=pool['rows'];js=r['dual'];seq=r['seq']
 assert len(set(js))==len(set(seq))==int(b)
 for keys in [js,seq]:
  assert len({units[idx[t]]for t in keys})==len({A[idx[t]]['pdb_id']for t in keys})==int(b)
 def calc(tids,field,md):
  return np.array([feature_score(model,dict(rows[t][field],medoid_tm=v))for t,v in zip(tids,r[md])])
 ridge=calc(js,'features','medoid_dual')
 pair=calc(js,'pairfeatures','medoid_pair')
 pure=calc(seq,'pairfeatures','medoid_pure')
 agr=np.array([rows[t]['features']['agreement']for t in js])
 w=f['blend'];combo=zn(ridge)*(1-w)+zn(agr)*w if w>0 else zn(ridge)
 out={}
 for name,values in [('combo',combo),('pure',pure),('pair',pair),('ridge',ridge)]:
  rank=choose(seq if name=='pure'else js,values)
  if check:
   assert np.allclose(r[name+'_scores'],values,atol=1e-10,rtol=0) and rank==r[name],name
  out[name]=rank
  out[name+'_scores']=values.tolist()
 return out
def strict(qdata,region,src,f,raw,p):
 k=qdata['id'];n=qdata['L'];s=qdata['seq'].replace('N','X')
 query=dict(tid=k,length=n,seq=s,pdb_id=qdata['pdb'],release_date=qdata['release'])
 if region=='POST22':
  z=np.load(T5/'features'/(k+'.npz'))
  q=makeq(query,np.load(T5/'features'/(k+'_ri.npy')),z['ts'],z['vienna'],rfpost,p['alpha'])
 else:
  d=T2/'ts14k_val39_2d'/k
  q=makeq(query,P.query(k),np.load(d/'p_cww.npy'),np.load(d/'rnafold_bpp.npy'),rfval,p['alpha'])
 v=valid_range(n)
 a,sim=score1d(s,q['raw'],v);vals=retrieval(a,sim,q['fam'],n,p['pool'],p['family'])
 order0=order(vals,v)
 rank,known,extra=shortlist(q,f,raw,v,order0)
 seqonly=unique(order0,40);lookup={}
 for j in dict.fromkeys(rank+seqonly):lookup[j]=one_template(q,f,j,p,a[j],known.get(j),j in rank)
 rows={ids[j]:dict(maps=[m.tolist()for m in r['maps']],features=r['features'],pairfeatures=r['pairfeatures'])for j,r in lookup.items()}
 block=dict(rows=rows,budget={})
 for b in (20,40):
  js=rank[:b];ss=seqonly[:b];dual=[lookup[t]for t in js];seq=[lookup[t]for t in ss]
  block['budget'][str(b)]=dict(seq=[ids[j]for j in ss],dual=[ids[j]for j in js],medoid_pure=medoid([r['pair_coords']for r in seq]).tolist(),medoid_pair=medoid([r['pair_coords']for r in dual]).tolist(),medoid_dual=medoid([r['coords']for r in dual]).tolist())
 return block
def run(item):
 region,meta=item;k=meta['id'];n=meta['L'];s=meta['seq']
 dest=Path('blindb')/(k+'.json')
 if dest.exists():return k,'done'
 active()
 root=T5 if region=='POST22'else T3
 bl=load(root/'blind'/(k+'.json'))
 pool=bl['pool'] if region=='POST22'else bl['pools']['cut2021']
 assert all(t in idx for t in pool['rows'])
 fold.T2=T5 if region=='POST22'else T2
 src=geom_inputs(k,s);f=localfold(src,0,n,dict(gate_plddt=50.,gate_ptm=.33))
 assert f['blend']==bl['blend']and bl['gate']==f['gate'] and f['best']==bl['sample']
 if eq:same=pool
 else:
  raw=pool['search']if region=='POST22'else rawval[k]
  same=strict(meta,region,src,f,raw,D['grid_branch']['align'])
 assert all(t in idx for t in same['rows'])
 record=dict(id=k,panel=region,pdb=meta['pdb'],length=n,gate=bl['gate'],sample=bl['sample'],budgets={},grid_rows=None if eq else same['rows'])
 for b in ['20','40']:
  R=pool['budget'][b];G=same['budget'][b]
  old=rerank(pool,b,D['baseline']['ridge'],f,True)
  new=rerank(pool,b,D['swap_only']['ridge'],f)
  grid=rerank(same,b,D['grid_branch']['ridge'],f)
  if eq:assert new==grid
  record['budgets'][b]=dict(baseline=old,swap_only=new,grid_branch=grid,grid_dual=G['dual'],grid_seq=G['seq'],dual=R['dual'],seq=R['seq'])
  if b=='20':
   for stage,rank,bb in [('swap',new,pool),('strict',grid,same)]:
    tids=rank['combo'][:4];masks=[];ys=[];cs=[]
    for tid in tids:
     a=np.array(bb['rows'][tid]['maps'][4]);y,u=coords(idx[tid],a,True)
     conf=np.zeros(n,'f');ii=np.flatnonzero(a>=0)
     h=np.load(T5/'features'/(k+'_ri.npy'))if region=='POST22'else P.query(k)
     c=(unit(h)[ii]*unit(P.template(tid))[a[ii]]).sum(-1)
     conf[ii]=np.clip(.5*(c+1),0,1);conf*=u
     assert np.isfinite(y).all()and np.isfinite(conf).all()
     ys.append(y);masks.append(u);cs.append(conf)
    np.savez(Path(stage+'_preds')/(k+'.npz'),qid=k,coords_3bead=np.stack(ys),mapped_mask=np.stack(masks),tid=tids,per_res_confidence=np.stack(cs),rerank_score=np.sort(rank['combo_scores'])[::-1][:4])
 save(dest,record)
 return k,len(set(R['dual'])&set(G['dual']))
if __name__=='__main__':
 active()
 assert not Path('BLIND_T5B.sha256').exists()
 verify('LOCKED.sha256');verify('DEVELOPMENT.sha256')
 D=load('LOCKED_T5B_PRE2021.json');eq=D['swap_only']['align']==D['grid_branch']['align']
 for f in ['blindb','swap_preds','strict_preds']:Path(f).mkdir(exist_ok=True)
 todo=[(name,q)for name,qs in panels.items()for q in qs]
 assert len({r['id']for s,r in todo})==86
 if not eq:
  rfpost=load(T5/'rf5_pp.json')
  rfval=P.db()
  for hits in rfval['train'].values():
   for entry in hits:entry['tids']=[k for k in entry['tids']if k in idx]
  path=T2/'protenix3d_fold_search_top20.json'
  assert digest(path)=='6070c786f3923c1556b535c2e5f8019f99bc4d8c70be0c68bc4cc357faf52b76'
  rawval={q['id']:dict(top20=q['cut2021']['top20'])for q in load(path)['queries']}
  assert len(rawval)==39
  pooled();contours();P.val()
 print('start rerank',now(),'same alignment',eq)
 with mp.get_context('fork').Pool(4)as ps:
  for val in ps.imap_unordered(run,sorted(todo,key=lambda x:-x[1]['L'])):print(now(),*val)
 assert len(list(Path('blindb').glob('*.json')))==86
 out=[Path(x)for x in ['LOCKED_T5B_PRE2021.json','LOCKED.sha256','DEVELOPMENT.sha256','rankb.py']]
 for folder in ['blindb','swap_preds','strict_preds']:out+=list(Path(folder).glob('*'))
 seal('BLIND_T5B.sha256',out)
