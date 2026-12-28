"""Single-threaded supervisor. No executor or queue support threads."""
import os, traceback, resource
from multiprocessing.connection import Pipe, wait
from .assets import now

def rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

class Workers:
    """Persistent single-threaded workers without pool/queue support threads."""
    def __init__(self,n,fn):
        if n not in (1,4): raise ValueError("workers must be 1 or 4")
        self.fn=fn
        self.n=n
        self.kids=[]
        if n==1:return
        for i in range(n):
            a,b=Pipe()
            pid=os.fork()
            if not pid:
                a.close()
                for _,c in self.kids:c.close()
                try:
                    while True:
                        task=b.recv()
                        if task is None:break
                        try:
                            ans=fn(task)
                            b.send((True,ans,rss()))
                        except BaseException:
                            b.send((False,traceback.format_exc(),rss()))
                except EOFError:pass
                finally:os._exit(0)
            b.close()
            self.kids.append((pid,a))
    def run(self,cmds):
        assert len(cmds)==self.n
        t=now()
        if self.n==1:
            out=[self.fn(cmds[0])]
            peaks=[rss()]
        else:
            for (_,a),arg in zip(self.kids,cmds):a.send(arg)
            res=[c.recv() for _,c in self.kids]
            for ok,r,_ in res:
                if not ok:raise RuntimeError(r)
            out=[v for _,v,_ in res]
            peaks=[x for _,_,x in res]+[rss()]
        return out,now()-t,peaks
    def __enter__(self):return self
    def __exit__(self,*args):
        for _,c in self.kids:
            try:c.send(None)
            except OSError:pass
        for pid,c in self.kids:
            c.close()
            _,rc=os.waitpid(pid,0)
            assert rc==0,rc

def partitions(n,weights):
    """LPT, deterministic ties by input position and worker."""
    v=[[] for _ in range(n)]
    sums=[0]*n
    for i in sorted(range(len(weights)),key=lambda k:-weights[k]):
        w=min(range(n),key=sums.__getitem__)
        v[w].append(i)
        sums[w]+=weights[i]
    return v
