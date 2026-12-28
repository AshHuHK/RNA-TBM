from omni import *
def fit_many(X,Y,w=None):
 # (batch, points, 3), optional (batch, points) weights
 if w is None:
  a=X.mean(1,keepdims=True);b=Y.mean(1,keepdims=True)
  C=(X-a).transpose(0,2,1)@(Y-b)
 else:
  w=w[:,:,None];ww=w.sum(1,keepdims=True)
  a=(X*w).sum(1,keepdims=True)/ww;b=(Y*w).sum(1,keepdims=True)/ww
  C=((X-a)*w).transpose(0,2,1)@(Y-b)
 u,_,v=np.linalg.svd(C)
 u[:,:,-1]*=np.sign(np.linalg.det(u@v))[:,None]
 R=u@v
 return R,b-a@R
def calc_tm(P,Q,L):
 n=len(P)
 if n<3:return 0.
 d=M.rna_tm_d0(L)
 xp=P.astype(float);yp=Q.astype(float)
 pp=[];qq=[]
 for w in sorted({n,max(4,n//2),max(4,n//4),min(n,8)},reverse=True):
  starts=list(range(0,max(1,n-w+1),max(1,w//2)))
  if n-w>=0 and n-w not in starts:starts.append(n-w)
  ix=np.array(starts)[:,None]+np.arange(min(w,n))
  R,t=fit_many(xp[ix],yp[ix]);pp.append(R);qq.append(t)
 R=np.concatenate(pp);t=np.concatenate(qq);best=0.
 for step in range(4):
  sq=((xp@R+t-yp)**2).sum(-1)
  best=max(best,float((1/(1+sq/(d*d))).sum(1).max()/L))
  if step==3:break
  mask=sq<=max(4.5,d)**2
  small=np.flatnonzero(mask.sum(1)<3)
  if len(small):
   j=np.argsort(sq[small],axis=1)[:,:min(n,6)]
   mask[small]=False;mask[small[:,None],j]=True
  R2,t2=fit_many(xp[None],yp[None],mask)
  keep=~(np.isclose(R,R2,atol=1e-4).all((1,2))&np.isclose(t,t2,atol=1e-3).all((1,2)))
  if not keep.any():break
  R,t=R2[keep],t2[keep]
 return best

# Coordinates from these five arrays are used solely to score or place templates.
def geom_inputs(k,s):
 z=np.load(T2/'protenix_v05_preds'/k/'coords.npz')
 assert str(z['sequence'])==s.replace('X','N')
 pts=z['coords_3bead'].astype('d')
 assert pts.shape==(5,len(s),3,3)and np.isfinite(pts).all()
 return dict(C=pts,pl=z['plddt'].astype(float),pt=z['ptm'].astype(float),best=int(z['ranking_score'].argmax()))
def localfold(src,a,b,config):
 f={**src,'C':src['C'][:,a:b]};n=b-a;i=f['best']
 f['gate']=bool(f['pl'][i]>=config['gate_plddt']and f['pt'][i]>=config['gate_ptm'])
 f['blend']=float(np.clip(np.sqrt(np.clip(f['pl'][i]/100*f['pt'][i],0.,1.)),0.,1.)) if f['gate']else 0.
 f['t']=f['C'][:,:,2];f['x']=f['t'][i];f['descr']=distance_features(f['x'])
 f['ij']=np.triu_indices(n,2)
 f['dd']=np.array([dmat(x)[f['ij']]for x in f['t']])
 f['mean_d']=np.average(f['dd'],axis=0,weights=f['pl'])
 f['cor']=unit(f['dd']-f['dd'].mean(1,keepdims=True))
 f['short']=[np.where(d<15.)[0]for d in f['dd']]
 return f
def agree(p,f):
 x=p[:,2].astype('d');n=len(x)
 d=dmat(x)[f['ij']];z=unit(d-d.mean())
 tm=[calc_tm(x,t,n)for t in f['t']]
 ld=[]
 for r,ix in zip(f['dd'],f['short']):
  e=np.abs(d[ix]-r[ix])
  ld.append(float(np.mean(e[:,None]<np.array([.5,1.,2.,4.])))if len(ix)else 0.)
 cc=(f['cor']@z).clip(-1.,1.)
 a=np.average(np.array([tm,ld,cc]),axis=1,weights=f['pl'])
 return dict(pred_tm=float(a[0]),pred_lddt=float(a[1]),pred_dist_corr=float(a[2]),agreement=float((a[0]+a[1]+.5*(1+a[2]))/3),plddt_x_tm=float(a[0]*f['pl'][f['best']]/100),plddt_x_lddt=float(a[1]*f['pl'][f['best']]/100),plddt_x_corr=float(a[2]*f['pl'][f['best']]/100))
def direct_geom(f,j):
 t=A[j]['coords_3bead'][:,2]
 ok=np.flatnonzero(np.isfinite(t).all(1));y=t[ok].astype('d')
 x=f['x'];B=distance_features(y)
 try:
  val,a,b,*_=geom(x,y,f['descr'],B)
 except (RuntimeError,ValueError,AssertionError,TypeError):
  a,b=descriptor_seed(f['descr'],B)
  if len(a)<3:
   m=min(len(x),len(y));a=np.linspace(0,len(x)-1,m).round().astype(int);b=np.linspace(0,len(y)-1,m).round().astype(int)
  R,u=fit(y[b],x[a]);val=float(np.sum(1/(1+sq(y[b]@R+u,x[a])/max(4.,M.rna_tm_d0(len(x)))**2))/len(x))
 m=np.full(len(x),-1,dtype='i4');m[a]=ok[b]
 return val,m
def unpack(k,n,item):
 j=idx[item['tid']]
 ii,jj=np.array(item['mapping'],int).T
 assert np.all(np.diff(ii)>0) and np.all(np.diff(jj)>0)and ii[-1]<n and jj[-1]<lens[j]
 m=np.full(n,-1,dtype='i4');m[ii]=jj
 return j,m
@lru_cache(1)
def contours():
 return np.array([screenfeat(a['coords_3bead'][:,2])for a in A])
def backfill(f,legal,used,needed):
 x=f['x'];a,b=screenfeat(x)
 F=contours()
 err=np.sqrt(((F[:,0]-a)**2).mean(1))+.35*np.sqrt(((F[:,1]-b)**2).mean(1))+.125*abs(np.log(lens/len(x)))+.06*np.array([1-r['c1_cov']for r in A])
 picks=unique(order(-err,legal),max(32,needed*3),(used[0].copy(),used[1].copy()))
 vals={j:direct_geom(f,j)for j in picks}
 js=unique(sorted(picks,key=lambda j:-vals[j][0]),needed,used)
 return js,{j:vals[j][1]for j in js}
def shortlist(q,f,raw,legal,seqorder):
 k=q['key'];n=len(q['seq']);gmaps={}
 for x in raw['top20']:
  j,m=unpack(k,n,x)
  assert legal[j];gmaps[j]=m
 used=(set(),set());seq=[];geo=[];fill=[];route=[]
 for t in range(2):
  sj=unique(seqorder,10,used)
  gj=unique(gmaps.keys(),10,used)
  if len(gj)<10:
   extra,maps0=backfill(f,legal,used,10-len(gj));gj+=extra;fill+=extra;gmaps.update(maps0)
  assert len(sj)==len(gj)==10
  seq+=sj;geo+=gj
  route+=list(sum(zip(sj,gj),()))
 assert len(used[0])==len(used[1])==40
 return route,gmaps,fill
def one_template(q,f,j,param,nw0,provided=None,compute_geom=True):
 ms,h,sk,adj=views(q,j,param)
 pair=ms[3];c,m=coords(j,pair)
 assert np.isfinite(c).all()and int(m.sum())>=3
 feat=features(q,j,pair,h,sk,adj,nw0,c,m)
 pin=agree(c,f)if compute_geom else {}
 usegeo=False;gscore=None;candidate=None
 if compute_geom and f['gate']:
  candidate=provided if provided is not None else direct_geom(f,j)[1]
  if (candidate>=0).sum()>=3:
   x,b=coords(j,candidate)
   y=agree(x,f)
   gscore=y['agreement']
   usegeo=bool(gscore>pin['agreement'])
 if usegeo:
  dual=candidate;df=features(q,j,dual,h,sk,adj,nw0,x,b);dco=x;mk=b
 else:
  dual=pair;df=feat.copy();dco=c;mk=m;y=pin
 ii=np.flatnonzero(dual>=0)
 lc=np.zeros(len(dual),'f');lc[ii]=h['cos'][ii,dual[ii]]
 conf=np.clip(.5*(lc+1.),0.,1.)*mk
 return dict(j=j,maps=ms+[dual],pair_coords=c,coords=dco,mask=mk,pairfeatures=feat,features={**df,**y},override=usegeo,cos=lc,conf=conf,pair_agree=pin.get('agreement'),geo_agree=gscore)
def rate(cands,model,f,usepair=False):
 pr='pair_coords'if usepair else 'coords'
 ft='pairfeatures'if usepair else 'features'
 med=medoid([row[pr]for row in cands])
 base=np.array([feature_score(model,{**row[ft],'medoid_tm':v})for row,v in zip(cands,med)])
 def z(x):return (x-x.mean())/max(1e-8,float(x.std()))
 if usepair:return base,base.copy(),med
 geo=np.array([row[ft]['agreement']for row in cands])
 w=f['blend']
 combined=z(base)*(1.-w)+z(geo)*w if w>0. else z(base)
 return base,combined,med
