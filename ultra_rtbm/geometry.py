"""FP64 template-by-row cache. Do not replace the original FP32 d2/exp."""
import numpy as np
from .assets import now

def bonus(x,adj,v):
    d2=((x[v,None]-x[None])**2).sum(-1)
    y=.62*adj[v]+.38*np.exp(-((np.sqrt(d2)-10.5)/3.5)**2)-.22*(d2>18**2)
    return np.nan_to_num(y,nan=0.)

def table_for(x,adj):
    ans=bonus(x,adj,np.arange(len(x)))
    assert ans.dtype==np.float64
    ans.flags.writeable=False
    return ans

def adjacency(n,b):
    a=np.zeros((n,n),bool)
    if len(b):
        a[b[:,0],b[:,1]]=True
        a|=a.T
    return a

def build(items):
    begin=now()
    tab={j:table_for(x,adj) for j,x,adj in items}
    size=sum(a.nbytes for a in tab.values())
    assert size<=1024**3
    return tab,dict(build_s=now()-begin,rows=len(tab),bytes=size)
