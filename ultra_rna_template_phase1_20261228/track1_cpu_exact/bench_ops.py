"""Measure complete gathers. Prefixes of eight real visits give 1/2/8 costs."""
from common import *
import geometry as g
import subprocess

def parity():
    parts=g.panel()
    tab,meta=g.build((j,x,a) for j,x,a,_,_ in parts)
    counts=[]
    for k,op in enumerate(('Op-A','Op-B')):
        neq=bad_mask=bad_shape=diff_rows=ns=ne=n=0
        h=hashlib.sha256()
        peak=0.
        for j,x,a,va,vb in parts:
            v=(va,vb)[k]
            # Independent scalar reference expression from engine.py lines 148-150.
            d2=((x[v,None]-x[None])**2).sum(-1)
            ref=.62*a[v]+.38*np.exp(-((np.sqrt(d2)-10.5)/3.5)**2)-.22*(d2>18**2)
            ref=np.nan_to_num(ref,nan=0.)
            got=tab[j][v]
            assert got.dtype==ref.dtype==np.float64 and got.shape==ref.shape
            d=int(np.count_nonzero(got.view('u8')!=ref.view('u8')))
            neq+=d
            diff_rows+=int(d>0)
            bad_mask+=int(np.count_nonzero(np.isfinite(ref)!=np.isfinite(got)))
            h.update(got.tobytes())
            if got.size:peak=max(peak,float(np.max(np.abs(got-ref))))
            n+=int(len(v)>0)
            ns+=len(v)
            ne+=got.size
        assert (n,ns,ne)==[(8205,539110,72486449),(5772,266690,36761694)][k]
        counts.append(dict(op=op,chains=n,empty=8205-n,indices=ns,elements=ne,
                           uint64_diff=neq,chains_different=diff_rows,finite_mask_diff=bad_mask,
                           max_abs=peak,sha256=h.hexdigest()))
    x=np.array([[0.,0.,0.],[18.,0.,0.],[18.001,0.,0.],[np.nan]*3],np.float32)
    v=np.array([1,0,1,2,0],np.intp)
    adj=g.adjacency(len(x),np.array([[0,1]]))
    got=g.table_for(x,adj)[v]
    direct=g.bonus(x,adj,v)
    assert got.tobytes()==direct.tobytes() and np.all(got[:,-1]==0)
    assert got[1,1]>0 and got[1,2]<0
    assert g.table_for(x,adj)[v[:0]].shape==(0,4)
    out=dict(panels=counts,table_bytes=meta['bytes'],nan_18A_duplicate_empty=True,
             passed=all(x['uint64_diff']==x['finite_mask_diff']==0 for x in counts))
    save(W/'parity_ops.json',out)
    print(out,flush=True)
    assert out['passed']

def visit(arg):
    kind,indices=arg
    chk=0.
    # Both branches materialize all requested rows eagerly in the same order.
    if kind=='direct':
        for i in indices:
            j,x,a,v=jobs[i]
            y=g.bonus(x,a,v)
            chk+=float(y[0,0])+float(y[-1,-1])
    else:
        for i in indices:
            j,x,a,v=jobs[i]
            y=tab[j][v]
            chk+=float(y[0,0])+float(y[-1,-1])
    return chk

def one(pool,groups,kind,op,stage,rep,order,setup,start):
    chunks=[]
    high=0
    cmds=[(kind,ids) for ids in groups]
    t=now()
    for k in range(8):
        ans,s,peaks=pool.run(cmds)
        high=max(high,sum(peaks))
        chunks.append(dict(visit=k+1,elapsed=now()-t,wall_s=s,check=sum(ans)))
    record=dict(phase=stage,op=op,workers=pool.n,rep=rep,order=order,kind=kind,utc=utc(),
                rss_upper_kib=high,measurements=chunks,**setup)
    if start is not None:record.update(ready_s=t-start)
    append('ops_times.jsonl',record)
    return chunks[0]['check']

def run(op,w,kind=None,rep=0,order=0,start=None):
    global jobs,tab
    parts=g.panel()
    idx=3 if op=='Op-A' else 4
    jobs=[(p[0],p[1],p[2],p[idx]) for p in parts if len(p[idx])]
    groups=partitions(w,[len(v)*len(x) for _,x,a,v in jobs])
    # The full 8205-row cache is charged even for the sparse access sequence.
    if kind!='direct':
        tab,meta=g.build((j,x,a) for j,x,a,_,_ in parts)
    else:tab,meta={},dict(build_s=0.,rows=0,bytes=0)
    with Workers(w,visit) as pool:
        if kind:
            one(pool,groups,kind,op,'cold',rep,order,meta,start)
            return
        for k in ('direct','cached'):
            pool.run([(k,ids) for ids in groups])
        for r in range(5):
            seq=['direct','cached'][::1 if r%2==0 else -1]
            res=[one(pool,groups,k,op,'warm',r,n,meta,None) for n,k in enumerate(seq)]
            assert res[0]==res[1]
            print(utc(),op,w,'warm pair',r,flush=True)
    jobs=None
    tab=None

if __name__=='__main__':
    if sys.argv[1:] and sys.argv[1]=='child':
        _,_,op,w,k,r,n,t=sys.argv
        run(op,int(w),k,int(r),int(n),float(t))
    elif sys.argv[1:] and sys.argv[1]=='parity':parity()
    else:
        assert load(W/'parity_ops.json')['passed']
        assert not (W/'ops_times.jsonl').exists()
        for w in (1,4):
            for op in ('Op-A','Op-B'):
                with locked(op+'-w'+str(w)):
                    for r in range(3):
                        for n,k in enumerate(['direct','cached'][::1 if r%2==0 else -1]):
                            subprocess.run([sys.executable,'-B',__file__,'child',op,str(w),k,str(r),str(n),str(now())],check=True)
                    run(op,w)
