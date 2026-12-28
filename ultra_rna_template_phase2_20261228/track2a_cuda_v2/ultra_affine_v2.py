"""ctypes API, immutable native inputs and the two frozen evaluation panels."""
from dataclasses import dataclass
import ctypes as ct
import hashlib
import json
from pathlib import Path
import os
import time
import numpy as np

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[1] / 'phase1_exec/audit'
AUDIT2 = HERE.parent / 'audit'
FROZEN = AUDIT / 'frozen_inputs'
PAIR = np.dtype([('q','<i4'),('t','<i4'),('n','<i4'),('m','<i4'),('scale','<f4')])
assert PAIR.itemsize == 20
@dataclass(frozen=True)
class Batch:
    mode: int
    bank: np.ndarray       # host records, byte symbols or float32 xyz
    pairs: np.ndarray      # zero-based offsets into bank
    nq: int
    name: str

    def validate(self):
        p=self.pairs
        assert self.mode in (0,2) and self.bank.flags.c_contiguous
        if self.mode==0:
            assert self.bank.dtype==np.uint8 and self.bank.ndim==1
        else:
            assert (self.bank.dtype==np.float32 and self.bank.shape==(len(self.bank),3)
                    and np.isfinite(self.bank).all())
        assert p.dtype==PAIR and p.ndim==1 and p.flags.c_contiguous and len(p)>0
        assert len(self.bank)<2**31 and len(p)<2**31
        assert np.all((p['q']>=0)&(p['t']>=0)&(p['n']>0)&(p['m']>0))
        assert np.all(p['q']<=len(self.bank)-p['n']) and np.all(p['t']<=len(self.bank)-p['m'])
        return self

    def work(self):
        p=self.pairs
        return dict(mode=self.mode, case=self.name, queries=self.nq, pairs=len(p),
                    cells=int(p['n'].astype('i8')@p['m'].astype('i8')),
                    map_entries=int(p['n'].sum()), bank_bytes=self.bank.nbytes)

    def first_pair(self):
        p=self.pairs[0]
        q,t,n,m=map(int,[p['q'],p['t'],p['n'],p['m']])
        bank=np.concatenate([self.bank[q:q+n],self.bank[t:t+m]])
        return Batch(self.mode,bank,np.array([(0,n,n,m,p['scale'])],dtype=PAIR),
                     1,'one_pair').validate()

@dataclass(frozen=True)
class MatrixBatch:
    bank: np.ndarray
    offsets: np.ndarray
    ns: np.ndarray
    ms: np.ndarray
    nq: int
    name: str
    mode: int = 1

    def validate(self):
        for a,d in ((self.bank,'f4'),(self.offsets,'i8'),(self.ns,'i4'),(self.ms,'i4')):
            if a.dtype!=np.dtype(d) or a.ndim!=1 or not a.flags.c_contiguous:
                raise ValueError('invalid flat matrix layout')
        if (len(self.ns)!=len(self.ms) or not len(self.ns) or
            len(self.offsets)!=len(self.ns)+1 or self.offsets[0]!=0 or
            self.offsets[-1]!=len(self.bank) or (self.ns<=0).any() or (self.ms<=0).any() or
            not np.array_equal(np.diff(self.offsets),self.ns.astype('i8')*self.ms)):
            raise ValueError('inconsistent matrix offsets')
        return self

    def work(self):
        return dict(mode=1,case=self.name,queries=self.nq,pairs=len(self.ns),
                    cells=len(self.bank),map_entries=int(self.ns.sum()),bank_bytes=self.bank.nbytes)

    def window(self,lo,hi,nq,label):
        a,b=self.offsets[[lo,hi]]
        return MatrixBatch(self.bank[a:b],self.offsets[lo:hi+1]-a,self.ns[lo:hi],
                           self.ms[lo:hi],nq,label).validate()

def matrices(items):
    """Pack finite-score FP32 matrices. GPU checks finiteness on every call."""
    seq=list(items)
    if not seq or not all(a.ndim==2 and a.dtype==np.float32 for a in seq):
        raise ValueError('expected nonempty list of 2D FP32 arrays')
    n,m=np.array([a.shape for a in seq],np.int32).T.copy()
    return MatrixBatch(np.concatenate([a.ravel() for a in seq]),
                       np.r_[0,np.cumsum(n.astype('i8')*m)],n,m,len(seq),'matrix_input').validate()

def matrix_cases():
    with np.load(AUDIT2/'frozen_inputs/dev60_mode1_panel.npz',allow_pickle=False) as z:
        idx=z['query_idx']
        full=MatrixBatch(z['scores'],z['offsets'],z['ns'],z['ms'],
                         len(np.unique(idx)),'full').validate()
    assert full.work()['pairs']==6928 and len(full.bank)==73312540
    yield full
    for a,b in ((0,32),(32,128),(128,256),(256,8192)):
        ids=np.where((full.ns>a)&(full.ns<=b))[0]
        lo,hi=ids[0],ids[-1]+1
        assert hi-lo==len(ids)
        yield full.window(lo,hi,len(np.unique(idx[lo:hi])),f'L{a+1}-{b}' if b<8192 else 'L257+')
    yield full.window(0,1,1,'one_pair')
    yield full.window(0,8,len(np.unique(idx[:8])),'eight_pairs')

FIELDS=['host_ms','alloc_ms','upload_ms','exec_ms','download_ms','check_ms',
        'forward_ms','traceback_ms']
COUNTS=['device','host','used','chunks','fallbacks','grows','transferred']
class Stats(ct.Structure):
    _fields_=[(k,ct.c_double)for k in FIELDS]+[(k,ct.c_uint64)for k in COUNTS]

def ptr(x):
    return None if x is None else x.ctypes.data

class Runtime:
    """Reusable synchronous runner. Destroy with close() or a with block.
    copy=False borrows results only until next call or close. Never hold stale views.
    """
    def __init__(self,backend='pinned',chunk_bytes=0):
        self.backend=backend
        self.ctx=None
        self.chunk_bytes=chunk_bytes
        self.gpu=backend in ('page','pinned')
        i,p,l=ct.c_int,ct.c_void_p,ct.c_int64
        if self.gpu:
            lib=self.lib=ct.CDLL(str(HERE/'libultra_affine_v2.so'))
            lib.ua_create.argtypes=[i];lib.ua_create.restype=p
            lib.ua_error.argtypes=[];lib.ua_error.restype=ct.c_char_p
            lib.ua_destroy.argtypes=[p]
            lib.ua_run.argtypes=[p,i,i,i,l,p,p,p,p,p,ct.c_uint64,ct.POINTER(p),ct.POINTER(p),ct.POINTER(Stats)]
            lib.ua_register.argtypes=[p,p,ct.c_uint64]
            self.registered=None
            self.ctx=lib.ua_create(int(backend=='pinned'))
            if not self.ctx: raise RuntimeError(lib.ua_error().decode())
        else:
            if backend not in ('cpu1','cpu4'): raise ValueError(backend)
            self.threads=int(backend[-1])
            lib=self.lib=ct.CDLL(str(HERE/'libref_v2.so'))
            lib.ua_cpu.argtypes=[i,i,p,i,p,p,p,i]
            lib.ua_cpu1.argtypes=[p,i,p,p,p,p,p,i]
        self.active=True

    def register(self,batch):
        """Pin a caller-owned matrix source once. No device-side answer or input cache."""
        if not self.active or not self.gpu:raise ValueError('requires a live GPU context')
        src=None if batch is None else batch.validate().bank
        rc=self.lib.ua_register(self.ctx,ptr(src),0 if src is None else src.nbytes)
        if rc:raise ValueError(self.lib.ua_error().decode())
        self.registered=src

    def close(self):
        if self.ctx is not None:
            self.lib.ua_destroy(self.ctx)
            self.ctx=None
            self.registered=None
        self.active=False

    def __enter__(self):
        return self

    def __exit__(self,*args):
        self.close()

    def __del__(self):
        if getattr(self,'ctx',None) is not None: self.close()

    def run(self,batch,trace=True,copy=False):
        t=time.perf_counter_ns()
        if not self.active: raise RuntimeError('closed context')
        mode=batch.mode
        if mode==1:
            a=batch.validate()
            n,off,ms,pairs=a.ns,a.offsets,a.ms,None
        else:
            pairs=batch.pairs
            if mode not in (0,2) or pairs.dtype!=PAIR or not pairs.flags.c_contiguous:
                raise ValueError('invalid descriptors')
            if (not batch.bank.flags.c_contiguous or (mode==0 and (batch.bank.ndim!=1 or
                batch.bank.dtype!=np.uint8)) or (mode==2 and (batch.bank.dtype!=np.float32 or
                batch.bank.shape!=(len(batch.bank),3)))):
                raise ValueError('invalid input bank')
            n,off,ms=pairs['n'],None,None
        rows=len(n)
        cuts=None
        if trace:
            cuts=np.empty(rows+1,'i8')
            cuts[0]=0
            np.cumsum(n,dtype='i8',out=cuts[1:])
        metrics={}
        if self.gpu:
            a,b,stats=ct.c_void_p(),ct.c_void_p(),Stats()
            rc=self.lib.ua_run(self.ctx,mode,int(trace),rows,len(batch.bank),ptr(batch.bank),
                    ptr(pairs),ptr(off),ptr(n) if mode==1 else None,ptr(ms),self.chunk_bytes,
                    ct.byref(a),ct.byref(b),ct.byref(stats))
            if rc:raise ValueError(self.lib.ua_error().decode())
            scores=np.ctypeslib.as_array((ct.c_float*rows).from_address(a.value))
            paths=np.ctypeslib.as_array((ct.c_int32*int(cuts[-1])).from_address(b.value)) if trace else None
            if copy:
                scores=scores.copy()
                if trace: paths=paths.copy()
            metrics={k:getattr(stats,k) for k in FIELDS+COUNTS}
        else:
            scores=np.empty(rows,'f4')
            paths=np.empty(int(cuts[-1]),'i4') if trace else None
            if mode==1:
                rc=self.lib.ua_cpu1(ptr(batch.bank),rows,ptr(off),ptr(n),ptr(ms),ptr(scores),ptr(paths),self.threads)
            else:
                rc=self.lib.ua_cpu(mode,len(batch.bank),ptr(batch.bank),rows,ptr(pairs),ptr(scores),ptr(paths),self.threads)
            if rc: raise ValueError('reference batch rejected')
        metrics['wall_ms']=(time.perf_counter_ns()-t)/1e6
        return (scores,paths,cuts),metrics

    def align(self,matrices_fp32,trace=True,copy=True):
        return self.run(matrices(matrices_fp32),trace,copy)

def sequence_batch(query,targets):
    """One mode-0 query. Caller supplies canonical strings/bytes, one per target UID."""
    def encode(s):
        return (s.encode('ascii') if isinstance(s,str) else bytes(s)).replace(b'X',b'N')
    seqs=[encode(query)]+[encode(s) for s in targets]
    bank=np.frombuffer(b''.join(seqs),np.uint8)
    p=np.empty(len(seqs)-1,PAIR)
    sizes=np.array([len(s) for s in seqs],dtype='i4')
    p['q']=0
    p['n']=sizes[0]
    p['m']=sizes[1:]
    p['t']=sizes.cumsum()[:-1]
    p['scale']=1
    return Batch(0,bank,p,1,'sequence_batch').validate()

def nw(query,targets,trace=False,runtime=None):
    """Drop-in normalized scores like engine.nw and optional concatenated int32 paths."""
    batch=sequence_batch(query,targets)
    (scores,maps,cuts),_= (runtime or Runtime('pinned')).run(batch,trace,copy=True)
    return (scores.astype('f8')/(batch.pairs['n']+batch.pairs['m']),
            None if maps is None else maps.reshape(len(scores),-1))

def panel0():
    db=json.loads((FROZEN/'dev2171_uid_map.json').read_text())
    qs=json.loads((FROZEN/'dev60_manifest.json').read_text())['queries']
    seq={int(k):v.replace('X','N') for k,v in db['uid_to_seq'].items()}
    assert len(qs)==60 and len(seq)==2171
    ids=sorted(seq)
    offsets=dict(zip(ids,np.cumsum([0]+[len(seq[u]) for u in ids[:-1]])))
    bank=np.frombuffer(''.join(seq[u] for u in ids).encode('ascii'),np.uint8)
    blocks=[]
    for q in qs:
        u=q['uid']
        assert seq[u]==q['seq'].replace('X','N') and q['L']==len(seq[u])
        targets=q['eligible_uids']
        assert targets==sorted(set(targets))
        p=np.array([(offsets[u],offsets[v],len(seq[u]),len(seq[v]),1.)
                    for v in targets],dtype=PAIR)
        assert int(p['m'].sum())*q['L']==q['mode0_cells']
        blocks.append(p)
    return bank,blocks

def panel2():
    with np.load(FROZEN/'mode2_panel_12x8199.npz',allow_pickle=False) as z:
        assert z['q_rows'].tolist()==[2,4,11,66,33,886,228,9035,1151,237,195,7519]
        q=z['q_coords']
        bank=np.concatenate([q,z['tpl_coords']])
        qo=z['q_off']
        to=z['tpl_off']+len(q)
        scales=z['q_scales']
        assert len(to)==8200 and np.diff(to).min()>=3
        blocks=[]
        for i,n in enumerate(np.diff(qo)):
            p=np.empty(len(to)-1,PAIR)
            p['q']=qo[i]
            p['t']=to[:-1]
            p['n']=n
            p['m']=np.diff(to)
            p['scale']=scales[i]
            blocks.append(p)
    return bank,blocks

def cases(mode):
    if mode==1:
        yield from matrix_cases()
        return
    bank,blocks=(panel0 if mode==0 else panel2)()
    def subset(ix,name):
        return Batch(mode,bank,np.concatenate([blocks[i] for i in ix]),len(ix),name).validate()
    full=subset(range(len(blocks)),'full')
    work=full.work()
    assert (work['pairs'],work['cells'])==((19728,130192756) if mode==0 else (98388,959594440))
    yield full
    for a,b in [(0,32),(32,128),(128,256),(256,8192)]:
        ix=[i for i,p in enumerate(blocks) if a<int(p['n'][0])<=b]
        if ix: yield subset(ix,f'L{a+1}-{b}' if b!=8192 else 'L257+')
    # Shortest query and full pool of eligible targets for it.
    shortest=min(range(len(blocks)),key=lambda i:int(blocks[i]['n'][0]))
    yield subset([shortest],'batch1')
    yield subset(np.linspace(0,len(blocks)-1,8,dtype=int),'batch8')
    yield full.first_pair()
    if not mode:
        b=sequence_batch('ACGUNAAA'*64,['UACGNACG'*64,'A'*512,'C'*511,'N'*513])
        yield Batch(0,b.bank,b.pairs,1,'L512')
