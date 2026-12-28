"""Prediction-to-template comparison with no query labels. C1' positions in angstroms."""
from common import *
import numpy as np,ctypes as ct
sys.path.insert(0,str(tbm/'scripts'))
import tbm_metrics as mt
dp=ct.CDLL(str(H/'tmp/affine.so')).affine
dp.argtypes=[ct.c_int]*3+[ct.c_char_p]*2+[ct.c_void_p]*2+[ct.c_float]*3+[ct.c_void_p]
dp.restype=ct.c_float
def cseq(s):return s.upper().replace('T','U').replace('X','N')
def nw(a,b,trace=True):
 a=cseq(a);b=cseq(b)
 p=np.empty(len(a),'i4')if trace else None
 sc=dp(0,len(a),len(b),a.encode(),b.encode(),None,None,0,4,.5,p.ctypes.data if trace else None)
 # Normalization by the sum of sequence lengths makes exact match = 1.
 return sc/(len(a)+len(b)),p
def arr(x):return np.ascontiguousarray(x,dtype='f4')
def traceback(A,B=None,scale=1.):
 A=arr(A);n=len(A);p=np.empty(n,'i4')
 if B is None:
  dp(1,n,A.shape[1],None,None,A.ctypes.data,None,1.,.45,.02,p.ctypes.data)
 else:
  B=arr(B);assert A.shape[1]==B.shape[1]==3
  dp(2,n,len(B),None,None,A.ctypes.data,B.ctypes.data,1./scale**2,.42,.015,p.ctypes.data)
 u=np.where(p>=0)[0]
 return u,p[u]
def dmat(x):
 diff=x[:,None,:]-x[None,:,:]
 return np.sqrt(np.einsum('ijk,ijk->ij',diff,diff))
def screenfeat(coords):
 # Gaps are interpolated only for this descriptor. 28 x 28 contour map.
 valid=np.where(np.isfinite(coords).all(-1))[0];assert len(valid)>=3
 z=np.linspace(0,len(coords)-1,28)
 xx=np.array([np.interp(z,valid,coords[valid,k])for k in range(3)]).T
 dd=dmat(xx)[np.triu_indices(28,2)]
 return np.log1p(dd/10),1/(1+(dd/16)**4)
def distance_features(X):
 # Invariant distances at signed contour offsets; nearest non-local neighbours.
 n=len(X);i=np.arange(n)
 offsets=np.array([-18,-10,-6,-4,-2,2,4,6,10,18])
 jj=(i[:,None]+offsets).clip(0,n-1)
 local=np.linalg.norm(X[:,None]-X[jj],axis=2)
 d=dmat(X);d[np.abs(i[:,None]-i)<=4]=96.
 nn=np.partition(d,[0,3,min(n-1,7)])[:,[0,3,min(n-1,7)]].clip(0,36)
 return arr(np.log1p(np.column_stack([local,nn])/6.))
def descriptor_seed(A,B):
 d=(A*A).sum(1)[:,None]+(B*B).sum(1)[None,:]-2*A@B.T
 p=np.linspace(0,1,len(A));q=np.linspace(0,1,len(B))
 score=1/(1+d.clip(min=0)/.34)-.28-.4*np.abs(p[:,None]-q[None,:])
 return traceback(score)
def fit(X,Y,w=None):
 if w is None:w=np.ones(len(X))
 w=w[:,None]/w.sum();cx=(w*X).sum(0);cy=(w*Y).sum(0)
 U,S,V=np.linalg.svd(((X-cx)*w).T@(Y-cy));R=U@V
 if np.linalg.det(R)<0:U[:,-1]*=-1;R=U@V
 return R,cy-cx@R
def sq(X,Y):
 D=X-Y
 return np.einsum('ij,ij->i',D,D)
def geom(Q,T,A,B):
 """Only finite coordinates. No identities, sequence scores or external annotations."""
 n,m=len(Q),len(T);d0=mt.rna_tm_d0(n);d1=max(4.,d0)
 k=min(n,m)
 seeds=[descriptor_seed(A,B)]
 for frac in (0.,.5,1.):
  p=np.arange(k)
  seeds.append((p+round((n-k)*frac),p+round((m-k)*frac)))
 if n!=m:seeds.append((np.linspace(0,n-1,k).round().astype(int),np.linspace(0,m-1,k).round().astype(int)))
 # A first refinement from each seed, followed by two longer refinements.
 pool=[];seen=set()
 for i,j in seeds:
  if len(i)<3:continue
  sig=(i.astype('i4').tobytes(),j.astype('i4').tobytes())
  if sig in seen:continue
  seen.add(sig)
  r,t=fit(T[j],Q[i])
  a,b=traceback(Q,T@r+t,max(7.,d1))
  if len(a)<3:continue
  D=sq(T[b]@r+t,Q[a])
  r,t=fit(T[b],Q[a],1/(1+D/64))
  s=(1/(1+sq(T[b]@r+t,Q[a])/d1**2)).sum()
  pool.append((s,a,b,r,t))
 best=None
 for _,a,b,r,t in sorted(pool,key=lambda x:-x[0])[:2]:
  for step in range(6):
   scale=max(d1,6.-.7*step)
   x,y=traceback(Q,T@r+t,scale)
   if len(x)<3:break
   stable=np.array_equal(a,x) and np.array_equal(b,y)
   a,b=x,y
   D=sq(T[b]@r+t,Q[a])
   r,t=fit(T[b],Q[a],1/(1+D/scale**2)**1.6)
   D=sq(T[b]@r+t,Q[a])
   v=float((1/(1+D/d0**2)).sum()/n);s=float((1/(1+D/d1**2)).sum()/n)
   score=.58*v+.42*s
   if best is None or score>best[0]:best=(score,a,b,r,t,v,s)
   if stable and step>=3:break
 if best is None:raise RuntimeError((n,m))
 _,a,b,r,t,v,s=best
 # Keep a tighter fit only if the predeclared combined objective improves.
 for scale in (max(d0,2.),d0):
  r,t=fit(T[b],Q[a],1/(1+sq(T[b]@r+t,Q[a])/scale**2)**1.7)
  D=sq(T[b]@r+t,Q[a])
  v=float((1/(1+D/d0**2)).sum()/n);s=float((1/(1+D/d1**2)).sum()/n)
  score=.58*v+.42*s
  if score>best[0]:best=(score,a,b,r,t,v,s)
 return best
def check_align():
 # Independent quadratic recurrence tests affine scores and the traceback.
 rng=np.random.default_rng(20261225)
 for n in (2,12,22,62):
  for m in (3,9,12,33,77):
   a,b=(''.join(rng.choice(list('AUGC'),size=z))for z in [n,m])
   sc,mp=nw(a,b)
   z=np.full((n+1,m+1),-np.inf);h=z.copy();w=z.copy()
   z[0,0]=0;z[1:,0]=-4-np.arange(n)*.5;z[0,1:]=-4-np.arange(m)*.5
   for i in range(1,n+1):
    for j in range(1,m+1):
     h[i,j]=max(z[i-1,j]-4,h[i-1,j]-.5);w[i,j]=max(z[i,j-1]-4,w[i,j-1]-.5)
     z[i,j]=max(h[i,j],w[i,j],z[i-1,j-1]+(2 if a[i-1]==b[j-1]else -1))
   assert sc==z[n,m]/(n+m)==nw(a,b,False)[0]
   ii=np.where(mp>=0)[0];jj=mp[ii]
   cost=sum(2 if a[i]==b[j]else -1 for i,j in zip(ii,jj))
   for ix,size in [(ii,n),(jj,m)]:
    for g in np.diff(np.r_[-1,ix,size])-1:
     if g:cost-=4+(g-1)*.5
   assert cost==z[n,m]
 Q=np.cumsum(rng.normal(size=(65,3))*5,axis=0)
 T=Q[:,[2,0,1]]+8
 for omit in ([],[16,17,18]):
  X=np.delete(T,omit,axis=0)
  score,i,j,R,t,v,s=geom(Q,X,distance_features(Q),distance_features(X))
  assert np.array_equal(i,np.delete(np.arange(len(Q)),omit))and np.allclose(X[j]@R+t,Q[i])and abs(v-len(X)/len(Q))<1e-8
 log('20 NW references and two rigid geometry tests including deletion passed')
if __name__=='__main__':guard();check_align()
