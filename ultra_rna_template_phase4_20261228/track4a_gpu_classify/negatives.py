"""Synthetic branch probes run separately from the 7695-row device session."""
from support import *
from gpu_classify_adapter import _Room,_Device,_cpu,_Audit,_addr,_threads,_backend
import ctypes as c
from ultra_rtbm import native as lib
from integration import Engine4
import math

def main():
    verify()
    tests=[]
    def reject(label,fn,kind=ValueError):
        try:fn()
        except kind:tests.append(label)
        else:raise AssertionError(label)
    no_gpu()
    with Engine4(manifest=MANIFEST,out_dir=HERE/'tmp') as e:
        reject('std_cuda',lambda:e.search_std(backend='cuda-exact'))
        reject('approx',lambda:e.search_full(backend='cuda-exact',mode='fast'))
    os.environ['CUDA_VISIBLE_DEVICES']=''
    assert not adapter.probe_gpu_classify_available()[0]
    no_gpu()
    os.environ['CUDA_VISIBLE_DEVICES']='0'
    source=Path(mf['pinned_artifacts']['phase1/audit/affine_ref.so']['path'])
    assert digest(source)==mf['pinned_artifacts']['phase1/audit/affine_ref.so']['sha256']
    cpu=_cpu(None)
    libdp=c.CDLL(str(source))
    dp=c.cast(libdp.affine,c.c_void_p)
    n=7
    widths=[1,2,7,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,768,7]
    count=len(widths)
    # n_q=3 and n_t=2 generate a half-way kt=0.5. The second 7-wide row
    # has no valid endpoints, independent of its direct mask.
    geom=[];blocks=[];pairs=[];valid=[];direct=[];rows=[]
    for k,m in enumerate(widths):
        nb=int(m>=7)
        rows.append([len(geom),len(blocks),len(pairs),len(valid),m,nb])
        geom.extend(np.full(m*m,.015625,dtype='d'))
        valid.extend([k!=count-1]*m)
        direct.extend([True]*m)
        if nb:
            blocks.extend([2.,7.,.45,.98,0.])
            pairs.extend([0,6,.96,1,5,.94])
    arrays=[np.asarray(z,d)for z,d in zip((geom,blocks,pairs,valid,direct,rows),('d','d','d','?','?','i8'))]
    table=(lib.Template*count)()
    def at(k,i):return _addr(arrays[k])+i*arrays[k].itemsize
    for i,(g,b,k,v,m,t)in enumerate(rows):
        table[i]=lib.Template(lib.Stems(at(1,b),at(2,k),t,m),at(0,g),at(3,v),at(4,v))
    ids=np.arange(count,dtype='i4')
    r=_Room()
    p=r.p
    cells=0
    p['n'],p['count'],p['nb'],p['np'],p['ne'],p['wc']=n,count,1,3,0,1.25
    p['blocks'][0]=[3.,7.,.45,.99,0.]
    p['pairs'][:3]=[[0,6,.97],[1,5,.95],[2,4,.95]]
    p['gauss'][:]=[math.exp(-.5*(d/1.1)**2)for d in range(-2,3)]
    for k,m in enumerate(widths):
        p['row'][k]=k;p['off'][k]=cells
        x=r.sp[cells:cells+n*m].reshape(n,m)
        x.fill(-1.5)
        np.fill_diagonal(x,2.)
        if k==3:x.fill(-0.)
        cells+=n*m
    p['nsp']=cells
    g=_Device(arrays)
    results=[]
    try:
        for ne in (0,6):
            p['ne']=ne
            p['a'][:6]=[0,0,0,6,6,5];p['b'][:6]=[6,6,5,0,0,0]
            p['wt'][:6]=[.7,.3,.4,.7,.3,.4]
            stats,trace=g.submit(r,True)
            raw=_Audit(*map(_addr,trace))
            tally=np.zeros(14,'u8')
            ctstats=np.zeros(7,'i8')
            q=lib.Query(lib.Stems(_addr(p['blocks']),_addr(p['pairs']),1,n),_addr(p['a']),_addr(p['b']),
                _addr(p['wt']),_addr(p['gauss']),_addr(ctstats),dp,ne,1.25)
            if cpu.cpu4_audit(c.byref(q),table,_addr(ids),_addr(p),_addr(r.sp),c.byref(raw),_addr(r.paths),cells,_addr(tally)):
                raise AssertionError(cpu.cpu4_error().decode())
            if not ne:assert tally[9]==count
            else:assert tally[12]>0 and tally[10]>0
            results.append(dict(edges=ne,counts=tally.tolist()))
        first=r.maps().copy()
        stats,_=g.submit(r,False,limit=620000)
        assert stats['parts']>1 and np.array_equal(r.maps(),first)
        def bad(label,arr,k,value):
            old=arr[k].copy()
            arr[k]=value
            try:reject(label,lambda:g.submit(r))
            finally:arr[k]=old
        bad('nan_sp',r.sp,1,np.nan)
        bad('nan_weight',p['wt'],0,np.nan)
        bad('nan_gauss',p['gauss'],0,np.nan)
        bad('nan_stem',p['pairs'],(0,2),np.nan)
        bad('negative_offset',p['off'],1,-1)
        bad('overrun_offset',p['off'],1,2**31-1)
        bad('blocked_row',p['row'],1,count)
        bad('bad_edge',p['b'],1,n)
        bad('bad_stem',p['pairs'],(0,0),n)
        reject('too_small_slot',lambda:g.submit(r,limit=100))
        g.submit(r)
        assert np.array_equal(first,r.maps())
        save_stats=_threads()
    finally:g.close()
    reject('closed',lambda:g.submit(r),RuntimeError)
    g.close()
    r.close()
    report=dict(rejected=tests,zero_differences=True,probes=results,widths=widths,split_parts=stats['parts'],
        import_clean=True,half_even=True,repeated_edges=True,cleanup=True,**save_stats)
    print(report)
    save(sys.argv[1]+'.json',report)
if __name__=='__main__':main()
