"""FP64 template-by-row cache. Do not replace the original FP32 d2/exp."""
from common import np, now, M, load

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

def panel():
    obs=np.load(M/'pool/observed.npy',mmap_mode='r',allow_pickle=False)
    reg=sorted((r for r in load(M/'pool/registry.json') if not r['reject']),key=lambda r:r['row'])
    assert len(reg)==8205 and obs.shape==(593756,6,3)
    end=[r['offset'] for r in reg[1:]]+[len(obs)]
    parts=[]
    for r,stop in zip(reg,end):
        x=obs[r['offset']:stop,2,:]
        b=np.array(r['bp_cww'],dtype='i4').reshape(-1,2)
        mask=np.isfinite(x).all(1)
        va=np.flatnonzero(mask)
        vb=np.r_[b[:,0],b[:,1]].astype(np.intp)
        vb=vb[mask[vb]]
        assert len(va)==r['n_direct']
        parts.append((r['row'],x,adjacency(len(x),b),va,vb))
    return parts

def build(items):
    begin=now()
    tab={j:table_for(x,adj) for j,x,adj in items}
    size=sum(a.nbytes for a in tab.values())
    assert size<=1024**3
    return tab,dict(build_s=now()-begin,rows=len(tab),bytes=size)
