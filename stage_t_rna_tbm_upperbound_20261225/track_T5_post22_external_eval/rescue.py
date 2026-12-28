from align3 import *
def fragment_rescue(Q,T,A,B):
 # Only if the global seeds give <3 matches in all refinements.
 # Start from 9 distributed 16-residue descriptor windows. Same DP and objective.
 n=len(Q);m=len(T);s=mt.rna_tm_d0(n);soft=max(4.,s)
 i,j=descriptor_seed(A,B)
 if len(i)<3:
  c=min(n,m);i=np.linspace(0,n-1,c).round().astype(int);j=np.linspace(0,m-1,c).round().astype(int)
 w=min(16,len(i));best=None
 for start in np.unique(np.linspace(0,len(i)-w,9).round().astype(int)):
  a=i[start:start+w];b=j[start:start+w];R,t=fit(T[b],Q[a])
  for rnd in range(7):
   d=sq(T[b]@R+t,Q[a]);v=float((1/(1+d/s**2)).sum()/n);u=float((1/(1+d/soft**2)).sum()/n)
   score=.58*v+.42*u
   if best is None or score>best[0]:best=(score,a,b,R,t,v,u)
   x,y=traceback(Q,T@R+t,max(soft,7. if rnd==0 else 4.))
   if len(x)<3:break
   d=sq(T[y]@R+t,Q[x])
   a,b=x,y;R,t=fit(T[b],Q[a],1/(1+d/soft**2)**1.6)
 assert best is not None
 return best
