"""Separate 4-worker Op-A/B follow-up. Same visits, same full FP64 table.
Four producers fill disjoint rows in one anonymous shared mapping. Includes
all allocations, fork/join, and partitioning in the measured build cost.
The original serial-build logs and full-query B are left intact.
"""
from common import *
import mmap
import geometry as g
import bench_ops as base
import subprocess

def fill_rows(ids):
    for i in ids:
        j,x,a,_,_=parts[i]
        base.tab[j][:]=g.bonus(x,a,np.arange(len(x)))
    return len(ids)

def parallel_build():
    nbytes=sum(len(x)**2*8 for _,x,*_ in parts)
    assert nbytes==685287088 and nbytes<=2**30
    block=mmap.mmap(-1,nbytes,flags=mmap.MAP_SHARED,prot=mmap.PROT_READ|mmap.PROT_WRITE)
    offset=0
    base.tab={}
    for j,x,a,_,_ in parts:
        m=len(x)
        base.tab[j]=np.ndarray((m,m),dtype='d',buffer=block,offset=offset)
        offset+=m*m*8
    assert offset==nbytes
    groups=partitions(4,[len(x)**2 for _,x,*_ in parts])
    with Workers(4,fill_rows) as pool:
        count,sec,peaks=pool.run(groups)
        assert sum(count)==8205
    for array in base.tab.values():array.flags.writeable=False
    return dict(bytes=nbytes,rows=len(parts),fill_s=sec,build_rss_upper_kib=sum(peaks))

def audit(op):
    h=hashlib.sha256()
    diff=n=0
    for j,x,a,v in base.jobs:
        y=base.tab[j][v]
        original=g.bonus(x,a,v)
        assert y.dtype==original.dtype==np.float64 and y.shape==original.shape
        diff+=int(np.count_nonzero(y.view('u8')!=original.view('u8')))
        h.update(y.tobytes())
        n+=y.size
    ref=next(r for r in load(W/'parity_ops.json')['panels'] if r['op']==op)
    passed=not diff and h.hexdigest()==ref['sha256'] and n==ref['elements']
    save(W/f'parity_shared_{op}.json',dict(op=op,passed=passed,sha256=h.hexdigest(),elements=n,uint64_diff=diff))
    assert passed

def run(op,kind=None,rep=0,order=0,start=None):
    global parts
    parts=g.panel()
    idx=3 if op=='Op-A' else 4
    base.jobs=[(p[0],p[1],p[2],p[idx])for p in parts if len(p[idx])]
    groups=partitions(4,[len(v)*len(x)for _,x,a,v in base.jobs])
    if kind=='direct':
        meta=dict(build_s=0.,rows=0,bytes=0)
    else:
        t=now()
        meta=parallel_build()
        meta['build_s']=now()-t
    # Keep the timed loop exactly the same, change only the destination of its log.
    base.append=lambda _,r:append('shared_ops_times.jsonl',r)
    with Workers(4,base.visit) as pool:
        if kind:
            base.one(pool,groups,kind,op,'cold',rep,order,meta,start)
            return
        for k in ('direct','cached'):
            pool.run([(k,ids) for ids in groups])
        for r in range(5):
            seq=['direct','cached'][::1 if r%2==0 else -1]
            res=[base.one(pool,groups,k,op,'warm',r,n,meta,None) for n,k in enumerate(seq)]
            assert res[0]==res[1]
            print(utc(),op,'4 shared warm pair',r,flush=True)
    audit(op)
    parts=base.jobs=base.tab=None

if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='child':
        _,_,op,k,r,n,t=sys.argv
        run(op,k,int(r),int(n),float(t))
    else:
        assert not (W/'shared_ops_times.jsonl').exists()
        assert load(W/'parity_ops.json')['passed']
        with locked('Op-A+B-w4-shared-build'):
            verify()
            for op in ('Op-A','Op-B'):
                for r in range(3):
                    for n,k in enumerate(['direct','cached'][::1 if r%2==0 else -1]):
                        subprocess.run([sys.executable,'-B',__file__,'child',op,k,str(r),str(n),str(now())],check=True)
                run(op)
