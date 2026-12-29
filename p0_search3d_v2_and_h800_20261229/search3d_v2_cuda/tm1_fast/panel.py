"""Multi-query engine. A single GPU owner handles each whole panel."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.append(str(ROOT.parent))
from search3d_v2_tm1_fast import Engine,Batch,PAIR,d0,compact,restore,perf_counter
from geometry import Bank,shortlist,distinct
from common import require,np
class Multi:
    def __init__(self,bank,query_xyz,legal):
        self.bank=bank
        self.q=[compact(x)for x in query_xyz]
        self.rows=[list(map(int,z)) for z in legal]
        require(len(self.rows)==len(self.q)and all(len(z)==len(set(z))and z and min(z)>=0 and max(z)<len(bank.ids)for z in self.rows),'legal')
        self.starts=np.cumsum([0]+[len(z)for z in self.rows],dtype='i8')
        self.size=int(self.starts[-1])
        self.row_indices=[{j:int(self.starts[i])+k for k,j in enumerate(rows)}for i,rows in enumerate(self.rows)]
        xyz=[x[0]for x in self.q]+[x[0]for x in bank.data]
        ix=[x[1]for x in self.q]+[x[1]for x in bank.data]
        base=np.cumsum([0]+[len(t)for t in xyz],dtype='i8')
        require(base[-1]<2**31,'bank overflow')
        pts=np.concatenate(xyz);positions=np.concatenate(ix)
        pairs=np.zeros(self.size,PAIR)
        for i,rows in enumerate(self.rows):
            sub=pairs[self.starts[i]:self.starts[i+1]]
            n=len(self.q[i][0])
            sub['query']=base[i];sub['target']=base[len(self.q)+np.array(rows)]
            sub['n']=n;sub['m']=bank.m[rows];sub['scale']=1./d0(n)**2
        self.b=Batch(pts,pairs,positions,np.r_[0,np.cumsum(pairs['n'],dtype='i8')])
        self.logs=[]
    def screen(self,engine,group=6,save=True):
        self.engine=engine
        if save:d=engine.run(self.b,save_state=True,scores_only=True,pose_group=group)
        else:
            from search3d_v2 import Batch as Legacy
            d=engine.run(Legacy(self.b.points,self.b.pairs,self.b.original,self.b.offsets),scores_only=True,pose_group=group)
        self.scores=d['scores']
        self.logs.append(dict(step='full_screen',s=d['wall_s'],stats=d['stats']))
        self.orders=[]
        for i,rows in enumerate(self.rows):
            x=self.scores[self.starts[i]:self.starts[i+1]]
            idx=np.asarray(rows)
            self.orders.append(idx[np.lexsort((idx,-x))].tolist())
    def initial(self,raw=False):
        return [shortlist(order,self.bank.keys,raw)for order in self.orders]
    def gather(self,lists):
        require(len(lists)==len(self.rows)and all(len(z)==len(set(z))for z in lists),'panel rows')
        ids=np.array([self.row_indices[i][j]for i,rows in enumerate(lists)for j in rows],'i4')
        p=self.b.pairs[ids]
        return ids,Batch(self.b.points,p,self.b.original,np.r_[0,np.cumsum(p['n'],dtype='i8')])
    def run(self,lists,tag,group=12,legacy=False):
        idx,sub=self.gather(lists)
        if not len(idx):return [{}for _ in self.q]
        if legacy:
            import search3d_v2 as previous
            d=self.engine.run(previous.Batch(sub.points,sub.pairs,sub.original,sub.offsets),pose_group=group)
        else:d=self.engine.run(sub,pose_group=group,fine=True,cache_index=idx)
        self.logs.append(dict(step=tag,s=d['wall_s'],stats=d['stats']))
        require(d['scores'].tobytes()==self.scores[idx].tobytes(),'coarse cache mismatch')
        if not legacy:
            require(np.all(d['fine']['tm']>=d['scores']) and np.array_equal(d['fine']['best']==-1,d['fine']['tm']==d['scores']),'incumbent')
        self.last=d
        out=[];k=0
        for rows in lists:
            pool={}
            for j in rows:
                a,b=sub.offsets[k:k+2]
                if legacy:val,m,f=d['scores'][k],d['winner'][a:b],None
                else:f=d['fine'][k];val=f['tm'];m=d['fine_winner'][a:b]
                pool[j]=(float(val),m,f,int(d['coarse']['best'][k]));k+=1
            out.append(pool)
        return out
    def mapping(self,i,j,item):
        return restore(item[1],self.q[i][1],self.bank.data[j][1],len(self.q[i][2]))
    def select(self,pools,k,occupied=None):
        if occupied is None:occupied=[[]for _ in self.q]
        return [distinct(sorted(pool,key=lambda j:(-pool[j][0],j)),self.bank.keys,k,used)for pool,used in zip(pools,occupied)]
    def continue_until(self,base,k,occupied=None,group=12):
        pools=[p.copy()for p in base]
        additional=[[]for _ in self.q]
        while True:
            top=self.select(pools,k,occupied)
            next_batch=[[j for j in order if j not in p][:128]if len(z)<k else []for z,p,order in zip(top,pools,self.orders)]
            if not any(next_batch):break
            more=self.run(next_batch,'continuation',group)
            for i,r in enumerate(more):
                pools[i].update(r);additional[i].extend(r)
        require(all(len(z)==k for z in top),'legal pool exhausted')
        return top,pools,additional
    def mix(self,base,sequence,group=12):
        s=[distinct(o,self.bank.keys,10)for o in sequence]
        require(len(s)==len(base)and all(len(z)==10 for z in s),'S10')
        g,pools,extra=self.continue_until(base,10,s,group)
        need=[[j for j in rows if j not in p]for rows,p in zip(s,pools)]
        add=self.run(need,'missing_S10',group)
        merged=[]
        for i,(seq,geom)in enumerate(zip(s,g)):
            js=[j for xy in zip(seq,geom)for j in xy]
            require(distinct(js,self.bank.keys,20)==js,'G10 after S10')
            pools[i].update(add[i]);merged.append(js)
        return merged,pools,extra,need
