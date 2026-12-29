"""TM1 coarse / G1_tm1. Legal row identifiers are original integer template indices."""
import numpy as np
from common import require
from search3d_v2_tm1 import Batch,PAIR,d0,compact,restore,perf_counter

def distinct(order,keys,count,occupied=()):
    pdb=set();uid=set();out=[]
    for j in occupied:
        p,u=keys[j]
        pdb.add(p);uid.add(u)
    for j in order:
        p,u=keys[j]
        if p in pdb or u in uid:continue
        out.append(j)
        pdb.add(p);uid.add(u)
        if len(out)==count:break
    return out

def shortlist(order,keys,raw=False):
    if raw:return order[:128]
    head=order[:64]
    add=distinct(order[64:],keys,64,head)
    keep=set(head+add)
    return head+add+[j for j in order if j not in keep][:128-len(keep)]

class Bank:
    def __init__(self,templates):
        self.keys=[(r['pdb_id'].lower(),int(r['uid_idx']))for r in templates]
        self.ids=[r['tid']for r in templates]
        self.length=[int(r['length'])for r in templates]
        self.data=[]
        for i,r in enumerate(templates):
            require(r['row_id']==i,'row',i)
            a,ix,inv=compact(r['coords_3bead'][:,2])
            require(np.array_equal(inv>=0,r['c1_finite_mask'])and len(inv)==self.length[i],'mask',i)
            self.data.append((a,ix,inv))
        self.m=np.array([len(t[0])for t in self.data],np.int32)
    def batch(self,q,rows):
        # One host copy of q. Native code retains strict q,t axis identity.
        x,ix,_=q;n=len(x);k=len(rows)
        m=self.m[rows]
        end=n+int(m.sum(dtype=np.int64))
        if end>2**31-1:raise OverflowError('RESOURCE_EXHAUSTED: split packed bank')
        pairs=np.zeros(k,PAIR)
        pairs['target']=n+np.r_[0,np.cumsum(m[:-1],dtype=np.int64)]
        pairs['m']=m;pairs['n']=n;pairs['scale']=1./d0(n)**2
        xyz=np.concatenate([x]+[self.data[j][0]for j in rows])
        pos=np.concatenate([ix]+[self.data[j][1]for j in rows])
        return Batch(xyz,pairs,pos,n*np.arange(k+1,dtype='i8'))

class Search:
    def __init__(self,engine,bank,xyz,legal):
        start=perf_counter()
        self.engine=engine;self.bank=bank;self.q=compact(xyz)
        self.rows=list(map(int,legal))
        self.legal=set(self.rows)
        require(self.rows and len(self.rows)==len(self.legal)and min(self.rows)>=0 and max(self.rows)<len(bank.data),'legal set')
        self.logs=[]
        s=self._call(self.rows,'coarse_scores',scores=True)
        self.scores=dict(zip(self.rows,s['scores'].tolist()))
        self.order=sorted(self.rows,key=lambda j:(-self.scores[j],j))
        self.coarse_s=perf_counter()-start
    def _call(self,rows,tag,*,scores=False,fine=False):
        t=perf_counter()
        require(rows and len(set(rows))==len(rows)and self.legal.issuperset(rows),'candidate scope')
        b=self.bank.batch(self.q,rows)
        d=self.engine.run(b,scores_only=scores,fine=fine,pose_group=4)
        if not scores:
            expect=np.asarray([self.scores[j]for j in rows],dtype='<f8')
            require(expect.tobytes()==d['scores'].tobytes(),'score replay',tag)
        self.logs.append(dict(tag=tag,count=len(rows),wall_s=perf_counter()-t,native_s=d['wall_s'],stats=d['stats']))
        return d
    def replay(self,rows,tag,fine=True):
        d=self._call(rows,tag,fine=fine)
        co=d['coarse'];w=d['winner'].reshape(len(rows),-1)
        if fine:
            f=d['fine'];fm=d['fine_winner'].reshape(len(rows),-1)
            kept=f['best']==-1
            require(np.array_equal(fm[kept],w[kept]) and f['pose'][kept].tobytes()==co['pose'][kept].tobytes() and np.array_equal(kept,f['tm']==d['scores']),'incumbent retention')
            require(np.all(f['best']==np.argmax(np.column_stack([d['scores'],f['values']]),axis=1)-1),'tie order')
            return {j:(float(f[i]['tm']),fm[i],f[i],int(co['best'][i]))for i,j in enumerate(rows)}
        return {j:(self.scores[j],w[i],None,int(co['best'][i]))for i,j in enumerate(rows)}
    def mapping(self,j,record):
        return restore(record[1],self.q[1],self.bank.data[j][1],len(self.q[2]))
    def coarse_top4(self):
        ids=distinct(self.order,self.bank.keys,4)
        return ids,self.replay(ids,'coarse_winners',False)
    def refine(self,arm='G1',raw=False,occupied=()):
        require(arm in ('G1','R1','R2'),'arm')
        require((arm=='R2' and len(occupied)==10)or (arm!='R2' and not occupied),'S10')
        n={'G1':4,'R1':20,'R2':10}[arm]
        first=shortlist(self.order,self.bank.keys,raw)
        pool={};ids=first;extra=[]
        while ids:
            pool.update(self.replay(ids,arm+('_continuation' if pool else '_initial')))
            ranked=sorted(pool,key=lambda j:(-pool[j][0],j))
            top=distinct(ranked,self.bank.keys,n,occupied)
            if len(top)==n:break
            ids=[j for j in self.order if j not in pool][:128]
            extra.extend(ids)
        # Each invocation owns its own stream. Sequence-only additions are separate.
        return dict(top=top,pool=pool,shortlist=first,continuation=extra,exhausted=len(pool)==len(self.rows))
    def G1(self,raw=False):return self.refine(raw=raw)
