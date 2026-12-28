"""CPU-only, validated dev-panel search. C++ objects are owned by their runtime."""
from __future__ import annotations
from collections import Counter
from pathlib import Path
from multiprocessing.connection import wait
from typing import NamedTuple, Sequence
import hashlib
from . import cache, native, reference, standard
from .assets import Assets, Config, digest, now, signature
from .pool import Workers, partitions, rss

class Task(NamedTuple):
    slot:int
    kind:str
    indices:list[int]
    output:Path

class Session:
    def __init__(self,config:Config,assets:Assets,backend:str):
        self.config=config
        self.assets=assets
        self.fast=backend=="cpu-exact"
        self.backend=backend
        t=now()
        assets.search(self.fast)
        self.e=reference.engine(assets)
        self.keys={q['key']:i for i,q in enumerate(self.e.Q)}
        t1=now()
        if config.cache_dir is not None:
            if not self.fast:raise ValueError("cache requires cpu-exact")
            self.setup=cache.attach(self.e,config.cache_dir)
        elif self.fast:
            self.setup=native.attach(self.e)
        else:
            self.setup={}
        from .pack_opt_adapter import parse, PackAdapter
        self.parts=parse(config.pack_options) if self.fast else ()
        self.packer=PackAdapter(self.e) if self.parts else None
        self.setup.update(init_s=t1-t,ready_s=now()-t)
    def indices(self,keys:Sequence[str] | None):
        if keys is None:return list(range(len(self.keys)))
        if isinstance(keys,(bytes,str)) or not keys or not all(type(k) is str and k in self.keys for k in keys):
            raise ValueError("select known keys from the frozen dev60 manifest")
        if len(set(keys))!=len(keys):
            raise ValueError("duplicate keys")
        return [self.keys[k] for k in keys]
    def shard(self,task):
        e=self.e
        rows=[]
        for i in task.indices:
            a=e.Q[i]
            e.stats=Counter()
            if self.fast:e.counts.fill(0)
            result=None
            if task.kind=="full_evidence":
                if self.packer is not None:
                    stats=self.packer.full(a,task.output,self.config.reuse_q,self.parts)
                else:
                    stats=reference.full(e,a,task.output,self.config.reuse_q)
                if stats["scanned"]!=a["n_eligible_chains"]:
                    raise ValueError("incomplete evidence")
            elif task.kind=="std_only":
                t=now()
                result,stats=standard.select(e,a,self.fast)
                stats["seconds"]=now()-t
            else:
                raise ValueError("invalid contract")
            row=dict(index=i,key=a["key"],row=a["row"],L=a["L"],**stats)
            rows.append((row,result))
        return rows

class Dispatch:
    """A bounded, single-threaded dispatcher for one or more immutable runtimes."""
    def __init__(self,workers,sessions):
        self.n=workers
        self.sessions=sessions
        self.pool=Workers(workers,self.shard)
        self.closed=False
    def shard(self,task):
        return self.sessions[task.slot].shard(task)
    def run(self,slot,kind,ids,out):
        if self.closed:raise RuntimeError("dispatcher closed")
        qs=self.sessions[slot].e.Q
        weights=[qs[i]["chain_cells"]+5000*qs[i]["n_eligible_chains"] for i in ids]
        if self.n==1 or kind=="std_only":
            groups=partitions(self.n,weights)
            chunks=[Task(slot,kind,[ids[i] for i in g],out) for g in groups]
            res,wall,mem=self.pool.run(chunks)
            return sum(res,[]),wall,mem
        ordered=sorted(range(len(ids)),key=lambda i:-weights[i])
        todo=iter(ids[i] for i in ordered)
        t=now()
        mem=[0]*self.n
        active={}
        rows=[]
        def send(i):
            j=next(todo,None)
            if j is None:return
            c=self.pool.kids[i][1]
            c.send(Task(slot,kind,[j],out))
            active[c]=i
        for i in range(self.n):send(i)
        try:
            while active:
                for c in wait(list(active)):
                    i=active.pop(c)
                    ok,r,high=c.recv()
                    if not ok:raise RuntimeError(r)
                    rows.extend(r)
                    mem[i]=max(mem[i],high)
                    send(i)
        except BaseException:
            for c in active:
                try:c.recv()
                except OSError:pass
            raise
        return rows,now()-t,mem+[rss()]
    def close(self):
        if not self.closed:
            self.closed=True
            self.pool.__exit__()

def array_summary(data):
    import numpy as np
    meta={}
    for k,x in data.items():
        if isinstance(x,np.ndarray):
            if x.dtype.hasobject:raise ValueError("object output not allowed")
            meta[k]=dict(dtype=x.dtype.str,shape=list(x.shape),sha256=hashlib.sha256(x.tobytes()).hexdigest())
    return meta

def finalize(session,indices,kind,rows,directory,export):
    by_id={row["index"]:(row,result) for row,result in rows}
    if len(rows)!=len(indices) or set(by_id)!=set(indices):raise RuntimeError("query count mismatch")
    records=[]
    arrays={}
    hashes={}
    for i in indices:
        row,data=by_id[i]
        records.append(row)
        base=str(row["row"])
        if kind=="std_only":
            if len(data)!=9 or len(data["selected_rows"])>8:raise ValueError("invalid std result")
            arrays[row["key"]]=data
            hashes[row["key"]]=signature(array_summary(data))
            if export:
                path=directory/(base+".npz")
                session.e.serialize(path,data)
                hashes[path.name]=digest(path)
        else:
            for ext in (".npz",".evidence.npz",".json"):
                path=directory/(base+ext)
                hashes[path.name]=digest(path)
    return records,arrays,hashes

