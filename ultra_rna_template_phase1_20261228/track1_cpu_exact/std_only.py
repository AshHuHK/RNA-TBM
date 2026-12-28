"""Standard-tier retrieval only. No high-tier or exhaustive ledger is returned."""
from common import np
from ref_replay import *

def qualifies(seen_p,seen_s,pdb,uid,tier,usable):
    if tier!=1 or usable<2 or pdb in seen_p or uid in seen_s:
        return False
    seen_p.add(pdb)
    seen_s.add(uid)
    return True

def tier_of(aligned,matches,equal):
    if not aligned:return 0
    return 1 if matches*20<=19*aligned and not equal else 2

def lazy(e,a):
    p=e.params
    q=e.prep(a,True,p['alpha'])
    s=q['seq']
    qry=np.frombuffer(s.encode('ascii'),'u1')
    js=q['js']
    scores=e.retrieve(q,p)
    tier=np.zeros(len(js),'u1')
    usable=np.zeros(len(js),'i2')
    # Sparse lookup. The ranker only indexes nominated maps.
    maps={}
    used=set()
    seqs=set()
    memo={}
    tested=0
    for pos in np.argsort(-scores,kind='stable'):
        j=int(js[pos])
        u=e.units[j]
        ts=e.S[u]
        if u not in memo:
            h=e.pre_u(q,u)
            sp=h['base']+p['ri']*h['center']+p['pp']*h['pp']
            memo[u]=h,sp,np.frombuffer(ts.encode('ascii'),'u1')
        h,sp,tbytes=memo[u]
        cor,sk,adj=e.corridor(q,j,h)
        m=e.pairmap(q,j,sp,cor,adj,p['stem'],p['pair'])
        tested+=1
        ii=np.flatnonzero(m>=0)
        if not len(ii):continue
        z=m[ii]
        direct=np.isfinite(e.A[j]['xyz'][z,2,0])
        ma=int(((qry[ii]==tbytes[z])&(qry[ii]!=78)).sum())
        usable[pos]=(direct&(qry[ii]!=78)&(tbytes[z]!=78)&(h['cos'][ii,z]>-1)).sum()
        tier[pos]=tier_of(len(ii),ma,ts==s)
        if qualifies(used,seqs,e.A[j]['pdb'],u,tier[pos],usable[pos]):
            maps[pos]=m.astype('i2')
            if len(maps)==20:break
    return q,dict(eligible_rows=js,retrieval=scores,tier=tier,n_usable=usable,pair_map=maps),tested

def select(e,a,quick):
    if quick:q,z,nt=lazy(e,a)
    else:
        q,z=e.alignall(a)
        nt=len(q['js'])
    n=len(q['js'])
    z.update(decision=np.ones(n,'u1'),retrieval_rank=np.zeros(n,'i4'))
    rows=e.rank(q,z,1,set())
    chosen=e.chosen(rows,z)
    L=len(a['seq'])
    y=dict(nominated_rows=np.array([r['j']for r in rows],'i4'),
           nominated_tier=np.array([r['tier']for r in rows],'u1'),
           nominated_rank=np.array([r['tier_rank']for r in rows],'i4'),
           feature_values=np.array([[r['features'][k]for k in e.model['keys']]for r in rows],'f8').reshape(len(rows),15),
           scores=np.array([r['score']for r in rows],'f8'),
           four_maps=np.array([r['ms']for r in rows],'i2').reshape(len(rows),4,L),
           raw_cos=np.array([r['cos']for r in rows],'f4').reshape(len(rows),L),
           selected_rows=np.array([r['j']for r in chosen],'i4'),
           retrieval_rank=z['retrieval_rank'][[r['ix']for r in rows]].copy())
    return y,dict(scanned=nt,n_nom=len(rows),n_std=len(chosen),
                  zero_edge=not len(q['e'][0]),edges=len(q['e'][0]))

def from_full(z):
    mask=z['nominated_tier']==1
    keys=['nominated_rows','nominated_tier','nominated_rank','feature_values','scores','four_maps','raw_cos']
    y={k:z[k][mask] for k in keys}
    y['selected_rows']=z['selected_rows'][:min(8,int(mask.sum()))]
    y['retrieval_rank']=z['retrieval_rank'][np.searchsorted(z['retrieval_rows'],y['nominated_rows'])]
    return y

