"""Audit ranking using independent affine DP, source priors and chain observations."""
from __future__ import annotations
import ctypes as ct
import math, subprocess, tempfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from audit_step1_pack import must, digest

class Align:
    def __init__(self):
        with tempfile.TemporaryDirectory(prefix='verifydp_')as d:
            lib=Path(d)/'verify.so'
            subprocess.run(['cc','-O3','-fno-fast-math','-ffp-contract=off','-shared','-fPIC','-o',str(lib),
                            str(Path(__file__).with_name('audit_align.c'))],check=True)
            self.f=ct.CDLL(str(lib)).verify_align
        self.f.argtypes=[ct.c_char_p,ct.c_char_p,ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p]
        self.f.restype=ct.c_float
    def nw(self,q,t):
        return self.f(q,t,len(q),len(t),None,None)/(len(q)+len(t))
    def path(self,scores):
        a=np.ascontiguousarray(scores,dtype='f4')
        n,m=a.shape
        out=np.empty(n,dtype='i4')
        v=self.f(None,None,n,m,a.ctypes.data,out.ctypes.data)
        must(np.isfinite(v),'affine score nonfinite')
        return out

def evidence_pp(q,t,db,mat=None):
    score=0.
    for a in db.get(str(q),[]):
        qmap={col:(a['lo']+i,a['pp'][i]) for i,col in enumerate(a['match_col'])if col>=0}
        for b in db.get(str(t),[]):
            if b['accession']!=a['accession']:
                continue
            n=0
            for i,col in enumerate(b['match_col']):
                if col in qmap:
                    pos,prob=qmap[col]
                    bprob=b['pp'][i]
                    if prob>=.7 and bprob>=.7:
                        n+=1
                        if mat is not None:
                            j=b['lo']+i
                            mat[pos,j]=max(mat[pos,j],(prob*bprob)**2)
            score=max(score,min(1.,n/max(1,len(qmap))))
    return score

def stems(triples):
    occupied=set()
    pairs=[]
    for i,j,s in sorted(triples,key=lambda t:-t[2]):
        if s>=.3 and i+4<=j and i not in occupied and j not in occupied:
            occupied.update((i,j))
            pairs.append((int(i),int(j),float(s)))
    left=sorted(pairs)
    blocks=[]
    while left:
        chain=[left.pop(0)]
        for hit in tuple(left):
            a,b,_=chain[-1]
            gap=(hit[0]-a,b-hit[1])
            if gap in ((1,1),(1,2),(2,1)):
                chain.append(hit)
                left.remove(hit)
        if len(chain)>=3:
            blocks.append(chain)
    return blocks

def corridor(q,t,n,m):
    field=np.zeros((n,m),'f')
    def similarity(a,b):
        return min(a,b)/max(a,b)
    def mean(a):
        return float(np.mean([p[2] for p in a]))
    dp={(i,0):(0.,[])for i in range(len(q)+1)}
    dp.update({(0,j):(0.,[])for j in range(1,len(t)+1)})
    for i,a in enumerate(q,1):
        u,v,_=a[0]
        for j,b in enumerate(t,1):
            x,y,_=b[0]
            s=(.45*similarity(len(a),len(b))+.3*similarity(v-u,y-x)+.25*max(0.,1-abs((u+v)/n-(x+y)/m)))
            s*=mean(a)*min(len(a),len(b))
            options=[dp[i-1,j],dp[i,j-1]]
            if s>1.:
                d,match=dp[i-1,j-1]
                options.insert(0,(d+s,match+[(a,b)]))
            dp[i,j]=max(options,key=lambda x:x[0])
    aligned=dp[len(q),len(t)][1]
    count=0
    for a,b in aligned:
        count+=min(len(a),len(b))
        for pos,(i,j,p)in enumerate(a):
            x,y,_=b[round(pos*(len(b)-1)/(len(a)-1))]
            for row,center in ((i,x),(j,y)):
                for k in range(max(0,center-2),min(m,center+3)):
                    field[row,k]=max(field[row,k],min(1.,mean(a))*p*math.exp(-.5*((k-center)/1.1)**2))
    return field,round(count/max(1,sum(map(len,q))),4)

def recompute_views(dp,params,qseq,tseq,qemb,temb,pp,edges,blocks,c1,bps):
    n,m=len(qseq),len(tseq)
    qa=np.frombuffer(qseq,dtype='u1')
    ta=np.frombuffer(tseq,dtype='u1')
    nw=np.where((qa[:,None]==ta[None])&(qa[:,None]!=78),2.,-1.5).astype('f')
    co=qemb@temb.T
    ri=nw+params['ri']*(co-.5*(co.mean(0)[None,:]+co.mean(1)[:,None]))
    soft=ri+params['pp']*pp
    mat,sk=corridor(blocks,stems([(a,b,1.)for a,b in bps]),n,m)
    direct=soft+params['stem']*mat
    adj=np.zeros((m,m),bool)
    for a,b in bps:
        adj[a,b]=adj[b,a]=True
    sel=dp.path(direct)
    i,j,w=edges
    a,b,wt=np.r_[i,j],np.r_[j,i],np.r_[w,w]
    for _ in range(2):
        mask=(sel[b]>=0)&np.isfinite(c1[sel[b]]).all(1)
        if not np.any(mask):
            break
        partners=sel[b[mask]]
        delta=c1[partners,None,:]-c1[None,:,:]
        sq=np.sum(delta*delta,axis=2)
        allowance=.62*adj[partners]+.38*np.exp(-((np.sqrt(sq)-10.5)/3.5)**2)-.22*(sq>324)
        table=direct.copy()
        np.add.at(table,a[mask],(params['pair']*wt[mask,None]*np.nan_to_num(allowance)).astype('f'))
        sel=dp.path(table)
    return np.stack([dp.path(x)for x in (nw,ri,soft)]+[sel]),co,sk,adj

def medoids(x):
    n,L,_=x.shape
    if n<2:
        return np.zeros(n)
    scale=max(.7,.6*np.sqrt(L-.5)-2.5) if L>=30 else [.3,.4,.5,.6,.7][sum(L>=u for u in [12,16,20,24])]
    a,b=np.triu_indices(n,1)
    sims=np.zeros((n,n))
    for start in range(0,len(a),96):
        i=a[start:start+96]
        j=b[start:start+96]
        valid=np.isfinite(x[i,:,0])&np.isfinite(x[j,:,0])
        P,Q=np.nan_to_num(x[i]),np.nan_to_num(x[j])
        best=np.zeros(len(i))
        for init in (np.ones(L,bool),np.arange(L)<=L//2,np.arange(L)>=L//2):
            weights=(valid&init).astype(float)
            for step in range(4):
                w=weights[...,None]/np.maximum(weights.sum(1)[:,None,None],1e-20)
                p=P-(P*w).sum(axis=1,keepdims=True)
                q=Q-(Q*w).sum(axis=1,keepdims=True)
                u,_,vt=np.linalg.svd((w*p).transpose(0,2,1)@q)
                u[:,:,2]*=np.sign(np.linalg.det(u@vt))[:,None]
                dev=p@(u@vt)-q
                r2=np.sum(dev*dev,axis=2)
                best=np.maximum(best,(valid/(1+r2/scale**2)).mean(1))
                weights=valid/(1+r2/max(scale,5-step)**2)**2
        sims[i,j]=sims[j,i]=np.where(valid.sum(1)>=3,best,0.)
    return sims.mean(axis=0)*n/(n-1)

