"""Full-evidence implementation B. All other replay functions are unchanged."""
from common import np, now
from ref_replay import definitions
import geometry

def directed(q):
    if 'directed' not in q:
        ii,kk,ww=q['e'][:3]
        q['directed']=(np.r_[ii,kk],np.r_[kk,ii],np.r_[ww,ww])
    return q['directed']

def supported(m,b,x):
    ids=m[b]
    valid=(ids>=0)&np.isfinite(x[ids]).all(1)
    return valid,ids[valid]

def update(align,orig,edges,x,table,wp,counters):
    """Skip the last DP only if its entire ordered additive input is unchanged."""
    m=align(orig)
    counters['calls']+=1
    a,b,w=edges
    if not len(b):
        counters['no_edges']+=1
        return m
    valid,v=supported(m,b,x)
    if not len(v):
        counters['no_first']+=1
        return m
    counters['first']+=1
    for rep in range(2):
        u=a[valid]
        sc=orig.copy()
        np.add.at(sc,u,(wp*w[valid,None]*table[v]).astype('f'))
        m=align(sc)
        if rep:return m
        mask,next_v=supported(m,b,x)
        if not len(next_v):
            counters['no_second']+=1
            return m
        if np.array_equal(mask,valid) and np.array_equal(next_v,v):
            counters['fixed']+=1
            return m
        counters['second']+=1
        valid,v=mask,next_v
    raise AssertionError('unreachable')

def attach(e):
    # Build only from the fixed dev split. Geometry never shares an ID across chains.
    def inputs():
        for j in e.rows:
            a=e.A[j]
            yield j,a['coords_3bead'][:,2,:],geometry.adjacency(a['length'],a['bp_cww'])
    table,meta=geometry.build(inputs())
    t=now()
    e.normalized={u:e.unit(e.H[u]) for u in np.unique(e.units[e.rows])}
    for v in e.normalized.values():v.flags.writeable=False
    meta.update(unit_s=now()-t,unit_bytes=sum(x.nbytes for x in e.normalized.values()))
    definitions(e.__dict__,'M2/engine.py','pre_u',replace=[('unit(H[u]).T','normalized[u].T')])
    def pairmap(q,j,start,c,adj,wc,wp):
        x=e.A[j]['coords_3bead'][:,2,:]
        return update(e.align,start+wc*c,directed(q),x,table[j],wp,e.stats)
    e.pairmap=pairmap
    return meta

