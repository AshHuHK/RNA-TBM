from rank import *
from functools import lru_cache
def fit(X,Y,w=None):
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
  R,t=fit(xp[ix],yp[ix]);pp.append(R);qq.append(t)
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
  R2,t2=fit(xp[None],yp[None],mask)
  keep=~(np.isclose(R,R2,atol=1e-4).all((1,2))&np.isclose(t,t2,atol=1e-3).all((1,2)))
  if not keep.any():break
  R,t=R2[keep],t2[keep]
 return best
def evaluate(pred,q,mask):
 # Match the shared evaluator's rounding and first-tie rule before scoring selected chain.
 p=pred.reshape(-1,3);best=np.inf
 for ch in q['all_chains']:
  g=ch['coords_3bead'].reshape(-1,3)
  ok=np.isfinite(p).all(1)&np.isfinite(g).all(1)
  if ok.sum()<3:continue
  r=round(M.kabsch_rmsd(p[ok],g[ok]),4)
  if r<best:best=r;chosen=ch
 assert np.isfinite(best)
 x=pred[:,2,:];y=chosen['coords_3bead'][:,2,:]
 vv=np.isfinite(y).all(1);ii=vv&np.isfinite(x).all(1)
 tm=calc_tm(x[ii],y[ii],int(vv.sum()))
 return dict(chain_id=chosen['chain_id'],rmsd_3bead=best,tm_c1=round(tm,4),lddt_c1=round(M.lddt_c1(x,y),4),coverage=round(float(mask.mean()),4),n_c1_eval=int(ii.sum()))
def transfer(a,map1):
 return M.coords_from_alignment(len(map1),a['coords_3bead'],list(zip(np.flatnonzero(map1>=0),map1[map1>=0])))
def resolved(a):
 y=a['coords_3bead'][:,2,:]
 ii=np.where(np.isfinite(y).all(1))[0]
 return ii,y[ii].astype('d')
def forward_windows(x,w,n):
 # Local distances and short-range context. Sample along the entire resolved strand.
 a=np.unique(sample(np.arange(len(x)-w+1),min(n,len(x)-w+1)))
 pp=x[a[:,None]+np.arange(w)]
 ctx=np.clip(a[:,None]+(w//2)+np.array([-24,-14,-8,0,8,14,24]),0,len(x)-1)
 return a,pp,distw(pp),distw(x[ctx])
def seeds(x,y):
 n,m=len(x),len(y)
 w=min(8,n,m)
 aa,pp,f,c=forward_windows(x,w,27)
 bb,qq,g,d=forward_windows(y,w,128)
 D=lambda a,b:np.maximum(0,((a*a).sum(-1)[:,None]+(b*b).sum(-1)[None]-2*a@b.T)/a.shape[1])
 l=D(f,g);r=D(c,d)
 shift=np.abs((aa[:,None]+w*.5)/n-(bb[None]+w*.5)/m)
 combos=[l+.06*r+4*shift,l+.02*r,l,r+.25*l]
 ranks=[]
 for z in combos:
  for u in np.argsort(z,axis=None)[:48]:
   i,j=divmod(int(u),len(bb))
   if all(abs(aa[i]-aa[ii])+abs(bb[j]-bb[jj])>=min(8,max(2,min(n,m)//4)) for ii,jj in ranks):
    ranks.append((i,j));break
 out=[(sample(y,min(m,n)),sample(x,min(m,n)))]
 out.extend((qq[j],pp[i])for i,j in ranks)
 if len(out)==1:out.append((y[:w],x[:w]))
 return out
def structural(q,a):
 qi,x=resolved(q);tj,y=resolved(a)
 n=len(x);m=len(y)
 d0=M.rna_tm_d0(n)
 x0=np.ascontiguousarray(x,dtype='f')
 out=np.empty(n,np.int32)
 best=-1.;ans=None
 starts=seeds(x,y)
 for seed,(p,g) in enumerate(starts):
  R,t,_=M.kabsch_fit(p,g)
  for k,(d,gap) in enumerate([(max(4.5,d0),.35),(max(3,d0),.28),(max(2,d0),.22),(d0,.14),(d0,.055)]):
   yy=np.ascontiguousarray(y@R+t,dtype='f')
   lib.realign(x0.ctypes.data,n,yy.ctypes.data,m,d*d,gap,out.ctypes.data)
   ok=out>=0
   if ok.sum()<3:continue
   p=y[out[ok]];g=x[ok]
   r2=((p@R+t-g)**2).sum(1)
   tm=float((1./(1.+r2/(d0*d0))).sum()/n)
   if tm>best:
    best=tm;ans=out.copy()
   # soft Kabsch refit with decreasing search radius
   scale=max(d0,5.-k)
   w=1./(1.+r2/scale**2)**2
   w/=w.sum()
   u=w@p;v=w@g
   U1,_,V=np.linalg.svd(((p-u)*w[:,None]).T@(g-v))
   R=U1@V
   if np.linalg.det(R)<0:
    U1[:,-1]*=-1;R=U1@V
   t=v-u@R
   tm=float((1./(1.+((p@R+t-g)**2).sum(1)/(d0*d0))).sum()/n)
   if tm>best:
    best=tm;ans=out.copy()
 assert ans is not None
 j=np.where(ans>=0)[0]
 outfull=np.full(q['length'],-1,np.int32)
 outfull[qi[j]]=tj[ans[j]]
 return outfull,best,len(starts)
def check(m,r):
 for z in m:
  if isinstance(m[z],str): assert r[z]==m[z],(m,r)
  else:assert abs(m[z]-r[z])<.00011,(m,r)
def measure(q,a,m,verify=False):
 p,mask=transfer(a,m)
 d=evaluate(p,q,mask)
 if verify:
  exact=M.evaluate_prediction_against_query(p,q,mask)
  check(d,exact)
  return {k:exact[k] for k in d}
 return d
def both(i,j,verify=False):
 q=Q[i];a=A[j]
 z,score=NW(q['seq'],a['seq'])
 nw=measure(q,a,z,verify)
 ix=np.flatnonzero(z>=0)
 ident=sum(q['seq'][k]==a['seq'][z[k]]!='X' for k in ix)/len(ix)
 m,tm,n=structural(q,a)
 st=measure(q,a,m,verify)
 return dict(j=int(j),tid=a['tid'],nw=nw,seq_id=round(ident,6),nw_score=score,struct=st,dp_tm=round(tm,6),starts=n,verified=verify),z,m
