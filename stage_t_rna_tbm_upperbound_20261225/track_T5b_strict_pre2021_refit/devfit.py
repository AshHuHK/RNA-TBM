from omni import *
from itertools import product
d=Path('devwork');d.mkdir(exist_ok=True)
R=devset()['dev']
RET=[dict(pool=x,family=y)for x,y in product([.2,.65,1.2],[.2,.6])]
RI=[1.5,4.,8.,12.]
PP=[.6,2.,5.]
PAIR=[dict(alpha=a,stem=b,pair=c)for a in [.25,.65,.9]for (b,c) in [(.6,1.),(1.5,2.4)]]
def select1(z,q,p,n):
 v=retrieval(z['nw'],z['pool'],q['fam'],len(q['seq']),p['pool'],p['family'])
 return unique(order(v,z['valid']),n)
def score(js,q):
 # Dev-only selection target. Smaller values are better. No validation assets.
 return .5*np.log1p(js[0])+.3*np.log1p(min(js[:4]))+.2*np.mean(np.log1p(js))
def screen(a):
 q=getdev(a);k=q['key'];z=np.load('dev1d/'+k+'.npz');tg=idx[k]
 path=d/(k+'_grid.json')
 if path.exists():return load(path)
 lists=[select1(z,q,p,12)for p in RET]
 cd={};hh={}
 for j in sorted(set(sum(lists,[]))):
  assert trainok()[j]
  _,m=nw(q['seq'],A[j]['seq'],True)
  cd[j]=compact_score(coords(j,m)[0],tg)
  h=pre(q,j)
  hh[j]=[compact_score(coords(j,align(h['base']+ri*h['center']))[0],tg)for ri in RI]
 res=dict(qid=k,scores=[float(score([cd[j]for j in js],q))for js in lists],ri=[[float(score([hh[j][x]for j in js],q)) for x in range(len(RI))]for js in lists])
 save(path,res);return res
def pp_pair(x):
 a,p=x;q=getdev(a);k=q['key'];z=np.load('dev1d/'+k+'.npz');tg=idx[k]
 js=select1(z,q,p,12)
 tests=[];npair=0
 qf=[{**q,'e':pair2d(q['ts'],q['v'],v['alpha'])}for v in PAIR]
 for j in js:
  h=pre(q,j)
  sr=h['base']+p['ri']*h['center']
  npair+=int(h['pp'].max()>0)
  def measure(m):return compact_score(coords(j,m)[0],tg)
  if 'pp'not in p:
   tests.append([measure(align(sr+pp*h['pp']))for pp in PP] if h['pp'].max()>0 else [measure(align(sr))]*len(PP))
  else:
   sp=sr+p['pp']*h['pp'];vals=[]
   for z0,pair in zip(qf,PAIR):
    c,sk,ad=corridor(z0,j,h)
    vals.append(measure(pairmap(z0,j,sp,c,ad,pair['stem'],pair['pair'])))
   tests.append(vals)
 return [float(score(row,q))for row in np.array(tests).T],npair
def fitrow(x):
 a,p=x;q=getdev(a,p['alpha']);k=q['key'];z=np.load('dev1d/'+k+'.npz');tg=idx[k]
 path=d/(k+'_features.json')
 if path.exists():return load(path)
 js=select1(z,q,p,32)
 assert len(js)==32 and all(trainok()[j]for j in js)
 pp=[];feat=[];errs=[]
 for j in js:
  ms,h,sk,ad=views(q,j,p);m=ms[-1]
  co,mask=coords(j,m)
  assert np.isfinite(co).all()
  f=features(q,j,m,h,sk,ad,z['nw'][j],co,mask)
  pp.append(co);feat.append(f)
  errs.append([compact_score(coords(j,v)[0],tg)for v in ms[:3]]+[compact_score(co,tg)])
 med=medoid(pp)
 for f,v in zip(feat,med):f['medoid_tm']=float(v)
 out=dict(key=k,fold=a['fold'],tids=[ids[j]for j in js],features=feat,rmsd=errs)
 save(path,out);return out
def train(p):
 g=load('dev_grid.json')
 with mp.get_context('fork').Pool(4) as pool:feat=pool.map(fitrow,[(a,p)for a in R],1)
 keys=list(feat[0]['features'][0])
 keys.remove('log_length');keys.remove('paired_stem_mean')
 xx=np.array([[[f[k] for k in keys]for f in rec['features']] for rec in feat])
 y0=np.array([rec['rmsd']for rec in feat]);err=y0[:,:,-1]
 x=xx-xx.mean(axis=1,keepdims=True)
 y=-np.log1p(err);y-=y.mean(axis=1,keepdims=True)
 fold=np.array([q['fold']for q in R])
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
 model=dict(keys=keys,std=sd.tolist(),coef=beta.tolist(),rho=c['rho'],target='within-query centered -log1p(compact RMSD), within-query centered features, loss equal to pairwise full quadratic with ridge')
 save('ridge.json',model)
 save('cv.json',dict(cv=cv,dev_rank1_nw_ri_pp_pair=y0[:,0,:].mean(0).tolist(),dev_best4_nw_ri_pp_pair=y0[:,:4].min(1).mean(0).tolist(),n=60,fold=fold.tolist(),p=p))
 print('train done',p,c['rho'],c['rank1'],c['best4'],now())
if __name__=='__main__':
 if Path('dev_grid.json').exists():p=load('dev_grid.json')['choice']
 else:
  with mp.get_context('fork').Pool(4)as pool:
   xs=pool.map(screen,R,1)
   a=np.mean([z['scores']for z in xs],axis=0);i=int(a.argmin())
   b=np.mean([z['ri'][i]for z in xs],axis=0)
   p={**RET[i],'ri':RI[int(b.argmin())]}
   print('retrieval,ri',p,now())
   results=pool.map(pp_pair,[(r,p)for r in R],1)
   nf=sum(k for _,k in results)
   c=np.mean([x for x,_ in results],axis=0);p['pp']=PP[int(c.argmin())]
   print('pp',p,nf,now())
   results=pool.map(pp_pair,[(r,p)for r in R],1)
   z=np.mean([x for x,_ in results],axis=0);p.update(PAIR[int(z.argmin())])
   save('dev_grid.json',dict(retrieval=RET,obj_ret=a.tolist(),ri=RI,obj_ri=b.tolist(),pp=PP,obj_pp=c.tolist(),pair=PAIR,obj_pair=z.tolist(),pairs_with_pp=nf,choice=p,criterion='fixed 12, 0.5*log1p(rank1) + 0.3*log1p(best4) + 0.2*mean(log1p(RMSD))'))
   print('full grid',p,now())
 train(p)
