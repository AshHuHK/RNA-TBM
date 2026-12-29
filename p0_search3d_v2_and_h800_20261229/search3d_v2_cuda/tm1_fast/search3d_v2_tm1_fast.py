"""Caller-owned NumPy arrays for the GPU-only TM1 ABI. See search3d_v2_tm1_fast.h for layout."""
import ctypes as c
import numpy as np
from pathlib import Path
from dataclasses import dataclass
from time import perf_counter
ROOT=Path(__file__).resolve().parent
PAIR=np.dtype([(k,'<i4')for k in ('query','target','n','m')]+[('scale','<f4')])
RESULT=np.dtype([('tm','<f8',18),('pose','<f8',(4,3)),('orthogonal_error','<f8'),
                 ('det_error','<f8'),('dp','<f4',18),('status','u1',24),('best','<i4'),('matched','<i4')])
FINE=np.dtype([('pose','<f8',(4,3)),('tm','<f8'),('best','<i4'),('matched','<i4'),
               ('skip','u1',12),('fit_status','u1',48),('start_q','<i4',12),('start_t','<i4',12),
               ('length','<i4',12),('values','<f8',48)],align=True)
STATS='arena_bytes trace_bytes device_used_bytes chunks fast wide checkpoint_replays prefix_replays serialized shrunk transferred context_bytes valid_pairs peak_edge_bytes min_pose_group max_pose_group'.split()
I,P,U=c.c_int32,c.c_void_p,c.c_uint64
def ptr(x):
    return x.ctypes.data if x is not None else None
def d0(n):
    if n>=30:return max(.7,.6*((n-.5)**.5)-2.5)
    return .7 if n>=24 else .6 if n>=20 else .5 if n>=16 else .4 if n>=12 else .3

@dataclass
class Batch:
    points:np.ndarray
    pairs:np.ndarray
    original:np.ndarray
    offsets:np.ndarray

def pack(rows):
    parts=[];positions=[];pairs=[];sizes=[0];base=0
    for obj in rows:
        if len(obj) not in (2,4,5):raise ValueError('expected (q,t[,orig_q,orig_t[,query_length]])')
        q,t=(np.asarray(a,dtype='<f4',order='C') for a in obj[:2])
        n,m=len(q),len(t)
        if q.shape!=(n,3)or t.shape!=(m,3)or min(n,m)<3:raise ValueError('need at least three finite points on each axis')
        if base+n+m>2**31-1:raise OverflowError('RESOURCE_EXHAUSTED: split packed input bank')
        qlen=int(obj[4])if len(obj)==5 else n
        if qlen<n:raise ValueError('bad original query length')
        qi,tj=obj[2:4] if len(obj)>=4 else (np.arange(n),np.arange(m))
        if len(qi)!=n or len(tj)!=m:raise ValueError('original indices')
        parts.extend([q,t]);positions.extend([qi,tj])
        pairs.append((base,base+n,n,m,1./d0(qlen)**2))
        base+=n+m;sizes.append(sizes[-1]+n)
    if not pairs:raise ValueError('empty batch')
    return Batch(np.concatenate(parts),np.array(pairs,PAIR),
                 np.ascontiguousarray(np.concatenate(positions),dtype='<i4'),np.array(sizes,np.int64))
def compact(a):
    a=np.asarray(a,dtype=np.float32)
    ix=np.flatnonzero(np.isfinite(a).all(1)).astype(np.int32)
    if len(ix)<3:raise ValueError('fewer than three finite points')
    inv=np.full(len(a),-1,np.int32);inv[ix]=np.arange(len(ix))
    return np.ascontiguousarray(a[ix]),ix,inv
def restore(path,qi,tj,n):
    path=np.asarray(path)
    if len(path)!=len(qi)or path.min()<-1 or path.max()>=len(tj):raise ValueError('invalid compact path')
    mask=path>=0
    if not np.all(np.diff(path[mask])>0):raise ValueError('non-monotone path')
    out=np.full(n,-1,'<i4')
    out[qi[mask]]=tj[path[mask]]
    return out

class Engine:
    def __init__(self):
        self.raw=None
        l=self.lib=c.CDLL(str(ROOT.parent/'libsearch3d_v2_tm1_fast_gpu.so'))
        l.tm1f_create.restype=P;l.tm1f_create.argtypes=[]
        l.tm1f_destroy.argtypes=[P];l.tm1f_destroy.restype=None
        l.tm1f_error.restype=c.c_char_p;l.tm1f_error.argtypes=[]
        l.tm1f_abi.argtypes=[P];l.tm1f_abi.restype=I
        sizes=(U*5)()
        if l.tm1f_abi(sizes)!=3 or list(sizes)!=[PAIR.itemsize,96,RESULT.itemsize,FINE.itemsize,8*len(STATS)]:
            raise RuntimeError('ABI mismatch '+str(list(sizes)))
        l.tm1f_run.argtypes=[P,I,P,P,I,P,c.c_uint32,U,I]+[P]*9
        l.tm1f_run.restype=I
        self.raw=l.tm1f_create()
        if not self.raw:raise RuntimeError(l.tm1f_error().decode())
    def close(self):
        if self.raw:self.lib.tm1f_destroy(self.raw);self.raw=None
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
    def run(self,b,*,force_tiled=False,history=False,fine=False,scores_only=False,pose_group=1,trace_limit=0,prefix_only=False,save_state=False,cache_index=None):
        if not self.raw:raise RuntimeError('closed context')
        if not isinstance(b,Batch):b=pack(b)
        k=len(b.pairs);total=int(b.offsets[-1])
        if k<1 or b.pairs.shape!=(k,) or b.pairs.dtype!=PAIR or b.points.dtype!=np.float32 or b.points.shape!=(len(b.points),3) or b.original.dtype!=np.int32 or b.original.shape!=(len(b.points),):raise ValueError('invalid buffers')
        if not all(a.flags.c_contiguous for a in (b.points,b.original,b.pairs)):raise ValueError('noncontiguous')
        if total!=b.pairs['n'].sum(dtype=np.int64)or total<3*k:raise ValueError('bad offsets')
        if not (0<=trace_limit<2**64) or pose_group not in (1,2,3,4,6,12):raise ValueError('bad limits')
        flags=int(force_tiled)+2*int(fine)+4*int(prefix_only)+8*int(save_state)
        if cache_index is not None:
            cache_index=np.asarray(cache_index)
            if not fine or save_state or history or cache_index.shape!=(k,) or cache_index.dtype.kind not in 'iu' or cache_index.min()<0 or cache_index.max()>=2**31:raise ValueError('invalid resume')
            cache_index=np.ascontiguousarray(cache_index,dtype='<i4')
            flags+=16
        if scores_only and (fine or history):raise ValueError('score-only stage 1')
        st=(U*len(STATS))()
        a=dict(scores=np.empty(k,'<f8'),
            coarse=None if scores_only else np.empty(k,RESULT),
            winner=None if scores_only else np.empty(total,'<i4'),
            history=np.empty((18,total),'<i4')if history else None,
            poses=np.empty((18,k,4,3),'<f8')if history else None,
            fine=np.empty(k,FINE)if fine else None,
            fine_winner=np.empty(total,'<i4')if fine else None)
        start=perf_counter()
        rc=self.lib.tm1f_run(self.raw,len(b.points),ptr(b.points),ptr(b.original),k,ptr(b.pairs),flags,trace_limit,pose_group,*map(ptr,a.values()),st,ptr(cache_index))
        seconds=perf_counter()-start
        if rc:raise RuntimeError(self.lib.tm1f_error().decode())
        stats=dict(zip(STATS,st))
        if stats['valid_pairs']!=k or stats['fast']+stats['wide']!=k or stats['device_used_bytes']>12*2**30:raise RuntimeError('resource or accounting check')
        if not np.isfinite(a['scores']).all():raise RuntimeError('invalid score')
        if fine and not np.all(a['fine']['tm']>=a['scores']):raise RuntimeError('incumbent lost')
        return dict(**a,stats=stats,wall_s=seconds)
