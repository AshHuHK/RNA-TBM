from engine import *
from itertools import product
dev=load(R/'dev_queries.json')
active()
RET=[dict(pool=x,family=y)for x,y in product([.2,.65,1.2],[.2,.6])]
RI=[1.5,4.,8.,12.]
PP=[.6,2.,5.]
PAIR=[dict(alpha=a,stem=b,pair=c)for a in [.25,.65,.9]for (b,c) in [(.6,1.),(1.5,2.4)]]

def loss(xs):
 return float(.5*np.log1p(xs[0])+.3*np.log1p(min(xs[:4]))+.2*np.mean(np.log1p(xs)))
def refs(js):
 return [dict(row=j,pdb=A[j]['pdb'],template_id=A[j]['template_id'],release_date=A[j]['release_date'])for j in js]
def select(q,p,n):
 js=shortlist(q['js'],retrieve(q,p),n)
 assert len(js)==n and not q['reasons'][js].any()
 return js
@lru_cache(16)
def prepped(i):return prep(dev[i],True)
def screen(i):
 q=prepped(i);a=dev[i];tg=a['row']
 lists=[select(q,p,12)for p in RET]
 cd={};hh={}
 for j in sorted(set(sum(lists,[]))):
  h=pre(q,j)
  cd[j]=dev_loss(j,align(h['base']),tg)
  hh[j]=[dev_loss(j,align(h['base']+ri*h['center']),tg)for ri in RI]
 return dict(key=q['key'],lists=[refs(js)for js in lists],scores=[loss([cd[j]for j in js])for js in lists],ri=[[loss([hh[j][k]for j in js])for k in range(len(RI))]for js in lists])
def pp_pair(x):
 i,p=x;q=prepped(i);a=dev[i];tg=a['row']
 js=select(q,p,12);tests=[];npair=0
 qf=[{**q,'e':pair2d(q['ts'],q['v'],v['alpha'])}for v in PAIR]
 for j in js:
  h=pre(q,j);sr=h['base']+p['ri']*h['center']
  npair+=int(h['pp'].max()>0)
  if 'pp'not in p:
   tests.append([dev_loss(j,align(sr+pp*h['pp']),tg)for pp in PP] if h['pp'].max()>0 else [dev_loss(j,align(sr),tg)]*len(PP))
  else:
   sp=sr+p['pp']*h['pp'];vals=[]
   for z,pair in zip(qf,PAIR):
    c,sk,ad=corridor(z,j,h)
    vals.append(dev_loss(j,pairmap(z,j,sp,c,ad,pair['stem'],pair['pair']),tg))
   tests.append(vals)
 return [loss(row)for row in np.array(tests).T],npair
def fitrow(x):
 i,p=x;q=prepped(i);a=dev[i];tg=a['row']
 q={**q,'e':pair2d(q['ts'],q['v'],p['alpha'])}
 js=select(q,p,32);pp=[];feat=[];errs=[]
 for j in js:
  ms,h,sk,ad=views(q,j,p);m=ms[-1]
  f,co=features(q,j,m,h,sk,ad)
  pp.append(co);feat.append(f)
  errs.append([dev_loss(j,v,tg)for v in ms])
 for f,v in zip(feat,medoid(pp)):f['medoid_tm']=float(v)
 return dict(key=q['key'],fold=a['fold'],candidates=refs(js),features=feat,rmsd=errs)
def train(p,feat):
 keys=list(feat[0]['features'][0])
 assert len(keys)==15
 xx=np.array([[[f[k] for k in keys]for f in rec['features']] for rec in feat])
 y0=np.array([rec['rmsd']for rec in feat]);err=y0[:,:,-1]
 x=xx-xx.mean(axis=1,keepdims=True)
 y=-np.log1p(err);y-=y.mean(axis=1,keepdims=True)
 fold=np.array([q['fold']for q in dev])
 def ridge(train,reg):
  sd=x[train].reshape(-1,len(keys)).std(axis=0).clip(min=.025)
  D=x[train].reshape(-1,len(keys))/sd
  beta=np.linalg.solve(D.T@D/len(D)+np.eye(len(keys))*reg,(D.T@y[train].ravel())/len(D))
  return sd,beta
 cv=[]
 for rho in [.003,.03,.3,3.]:
  pred=np.zeros_like(y)
  for j in range(5):
   sd,beta=ridge(fold!=j,rho)
   pred[fold==j]=x[fold==j]/sd@beta
  rank=np.argsort(-pred,axis=1,kind='stable')
  z=np.take_along_axis(err,rank,axis=1)
  cv.append(dict(rho=rho,rank1=float(z[:,0].mean()),best4=float(z[:,:4].min(1).mean()),objective=float(np.mean(np.log1p(z[:,0])+.5*np.log1p(z[:,:4].min(1)))),per_query=z[:,:4].tolist()))
 c=min(cv,key=lambda z:z['objective'])
 sd,beta=ridge(np.ones(len(y),bool),c['rho'])
 model=dict(keys=keys,std=sd.tolist(),coef=beta.tolist(),rho=c['rho'],target='within-query centered -log1p(coverage-penalized direct RMSD), within-query centered features, loss equal to pairwise full quadratic with ridge')

 assert np.isfinite(xx).all()and np.isfinite(y0).all()and np.isfinite(beta).all()
 save(R/'pairridge.json',model)
 save(R/'cv.json',dict(cv=cv,dev_rank1_nw_ri_pp_pair=y0[:,0,:].mean(0).tolist(),dev_best4_nw_ri_pp_pair=y0[:,:4].min(1).mean(0).tolist(),n=60,fold=fold.tolist(),p=p))
 print('train done',p,c['rho'],c['rank1'],c['best4'],now())
def certify(rows,feat):
 gr=[dict(query=x['key'],lists=x['lists'])for x in rows]
 fr=[dict(query=x['key'],candidates=x['candidates'])for x in feat]
 save(R/'grid_candidates.json',gr);save(R/'fit_candidates.json',fr);save(R/'fit_data.json',feat)
 dp={a['pdb']for a in dev}
 gp={c['pdb']for g in gr for cand in g['lists']for c in cand}
 fp={c['pdb']for x in fr for c in x['candidates']}
 assert not dp&(gp|fp)
 groups=den['targets']|dict(GLOBAL_RNA_DENY=den['GLOBAL_RNA_DENY'])
 o={}
 for key,pdb in [('dev_queries',dp),('grid_candidates',gp),('fit_candidates',fp)]:
  intersections={n:sorted(pdb&set(v))for n,v in groups.items()}
  assert not any(intersections.values())
  o[key]=dict(n_pdb=len(pdb),sha256=digest(R/(key+'.json')),intersection=intersections)
 for a,r,t in zip(dev,gr,fr):
  assert a['template_id']==r['query']==t['query']
  reasons0=reasons(a,True)
  for c in r['lists']+[t['candidates']]:
   assert len(set(x['pdb']for x in c))==len(c)
   assert all(x['release_date']<=a['query_cutoff']and not reasons0[x['row']]for x in c)
 save(R/'overlap_audit.json',o)
 print('PDB counts',len(dp),len(gp),len(fp))
if __name__=='__main__':
 family()
 with mp.get_context('fork').Pool(5)as pool:
  xs=pool.map(screen,range(len(dev)),1)
  a=np.mean([z['scores']for z in xs],axis=0);i=int(a.argmin())
  b=np.mean([z['ri'][i]for z in xs],axis=0)
  p={**RET[i],'ri':RI[int(b.argmin())]}
  print('retrieval,ri',p,now())
  tasks=[(r,p)for r in range(len(dev))]
  rs=pool.map(pp_pair,tasks,1);nf=sum(k for _,k in rs)
  c=np.mean([x for x,_ in rs],axis=0);p['pp']=PP[int(c.argmin())]
  print('pp',p,nf,now())
  rs2=pool.map(pp_pair,tasks,1)
  z=np.mean([x for x,_ in rs2],axis=0);p.update(PAIR[int(z.argmin())])
  save(R/'grid.json',dict(retrieval=RET,obj_ret=a.tolist(),ri=RI,obj_ri=b.tolist(),pp=PP,obj_pp=c.tolist(),pair=PAIR,obj_pair=z.tolist(),pairs_with_pp=nf,choice=p,criterion='fixed 12, 0.5*log1p(rank1) + 0.3*log1p(best4) + 0.2*mean(log1p(direct penalized RMSD))',ret_by_query=[x['scores']for x in xs],ri_by_query=[x['ri']for x in xs],pp_by_query=rs,pair_by_query=rs2))
  print('full grid',p,now())
  feat=pool.map(fitrow,tasks,1)
 certify(xs,feat)
 train(p,feat)
 files=list(R.glob('*.json'))+[R/'cluster_edges.tsv']+list(map(Path,['engine.py','refit.py','mcommon.py','split_m2.py','lcs85.cpp','affine.cpp','affine.so','prior/ri.npy','prior/ri_pool.npz','prior/rfam_pp.json','prior/mono_dev.json','pool/observed.npy','pool/registry.json','meta/input_pool.json','meta/deny.json','meta/tpl_dates.json','meta/sequences.json']))
 save(R/'LOCKED.json',dict(locked_at=now(),model='PairRidge15',cutoff='2021-09-30',grid_choice=p,inference=dict(pool=20,std_le95=8,high_id=4),sha256={str(f):digest(f)for f in files if f.name!='LOCKED.json'}))
 print('lock',digest(R/'LOCKED.json'))
