"""Native iterative geometry wrappers. GPU result arrays borrow the pool by default."""
from ultra_affine_v2 import (np,ct,time,HERE,PAIR,Stats,FIELDS,COUNTS,
                             Batch,cases,ptr,Runtime)
RESULT=np.dtype([('tm','<f8',12),('pose','<f8',(4,3)),
                 ('orthogonal_error','<f8'),('det_error','<f8'),
                 ('dp','<f4',12),('status','u1',16),('best','<i4'),('matched','<i4')])
assert RESULT.itemsize==280

def panels():
    full=next(cases(2))
    assert full.nq==12 and len(full.pairs)==98388
    yield full
    for i in range(12):
        yield Batch(2,full.bank,full.pairs[i*8199:(i+1)*8199],1,f'Q{i:02}').validate()

class Geometry(Runtime):
    def __init__(self,backend):
        self.ctx=None
        self.gpu=backend=='gpu'
        self.backend=backend
        i,p=ct.c_int,ct.c_void_p
        if self.gpu:
            lib=self.lib=ct.CDLL(str(HERE/'librigid_gpu.so'))
            lib.ua_create.argtypes=[i];lib.ua_create.restype=p
            lib.ua_error.argtypes=[];lib.ua_error.restype=ct.c_char_p
            lib.ua_destroy.argtypes=[p]
            lib.geom_gpu.argtypes=[p,i,p,i,p,ct.POINTER(p),ct.POINTER(p),p,ct.POINTER(Stats)]
            lib.fit_gpu.argtypes=[p,i,p,p,p,p,p]
            self.ctx=lib.ua_create(1)
            if not self.ctx:raise RuntimeError(lib.ua_error().decode())
        else:
            assert backend in ('cpu1','cpu4')
            self.threads=int(backend[-1])
            lib=self.lib=ct.CDLL(str(HERE/'librigid_cpu.so'))
            lib.geom_cpu.argtypes=[i,p,i,p,p,p,p,i]
            lib.fit_cpu.argtypes=[i,p,p,p,p,p]
        self.active=True

    def fit(self,examples,previous):
        if not self.active:raise RuntimeError('closed')
        n=len(examples)
        assert all(x.shape==y.shape and x.shape[1]==3 for x,y in examples)
        off=np.cumsum([0]+[len(x)for x,y in examples],dtype=np.int32)
        x=np.ascontiguousarray(np.concatenate([x for x,y in examples]),'f4')
        y=np.ascontiguousarray(np.concatenate([y for x,y in examples]),'f4')
        pose=np.array(previous,dtype='f8',order='C',copy=True)
        assert pose.shape==(n,4,3) and np.isfinite(x).all() and np.isfinite(y).all()
        flags=np.empty(n,'i4')
        args=[n,ptr(x),ptr(y),ptr(off),ptr(pose),ptr(flags)]
        if self.gpu:
            if self.lib.fit_gpu(self.ctx,*args):raise RuntimeError(self.lib.ua_error().decode())
        else:assert self.lib.fit_cpu(*args)==0
        return pose,flags

    def search(self,batch,audit=False,copy=False):
        t=time.perf_counter_ns()
        if not self.active:raise RuntimeError('closed')
        assert batch.mode==2
        batch.validate()
        count=len(batch.pairs)
        cuts=np.empty(count+1,'i8')
        cuts[0]=0
        np.cumsum(batch.pairs['n'],dtype='i8',out=cuts[1:])
        length=int(cuts[-1])
        history=np.empty((12,length),'i4') if audit else None
        args=[len(batch.bank),ptr(batch.bank),count,ptr(batch.pairs)]
        stats={}
        if self.gpu:
            p,q,s=ct.c_void_p(),ct.c_void_p(),Stats()
            if self.lib.geom_gpu(self.ctx,*args,ct.byref(p),ct.byref(q),ptr(history),ct.byref(s)):
                raise ValueError(self.lib.ua_error().decode())
            results=np.ctypeslib.as_array((ct.c_uint8*(count*RESULT.itemsize)).from_address(p.value)).view(RESULT)
            paths=np.ctypeslib.as_array((ct.c_int32*length).from_address(q.value))
            if copy:
                results=results.copy()
                paths=paths.copy()
            stats={k:getattr(s,k)for k in FIELDS+COUNTS}
        else:
            results=np.empty(count,RESULT)
            paths=np.empty(length,'i4')
            if self.lib.geom_cpu(*args,ptr(results),ptr(paths),ptr(history),self.threads):
                raise ValueError('invalid CPU geometry batch')
        # Return a stable order within each query as well as the per-template results.
        best=results['tm'][np.arange(count),results['best']]
        order=np.argsort(-best.reshape(batch.nq,-1),axis=1,kind='stable')
        data=dict(result=results,paths=paths,cuts=cuts,best_tm=best,order=order)
        if audit:data['history']=history
        stats['wall_ms']=(time.perf_counter_ns()-t)/1.e6
        return data,stats
