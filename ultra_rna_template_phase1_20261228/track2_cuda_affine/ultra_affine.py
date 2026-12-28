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
AUDIT = HERE.parent / 'audit'
FROZEN = AUDIT / 'frozen_inputs'
PAIR = np.dtype([('q','<i4'),('t','<i4'),('n','<i4'),('m','<i4'),('scale','<f4')])
assert PAIR.itemsize == 20
STATS = ['pack_ms','alloc_ms','upload_ms','launch_sync_ms','download_ms',
         'release_ms','forward_ms','traceback_ms']
MEM = ['bytes','free_before','free_allocated','gpu_total']
class Stats(ct.Structure):
    _fields_ = [(k,ct.c_double) for k in STATS] + [(k,ct.c_uint64) for k in MEM]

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

class Runtime:
    def __init__(self,backend):
        self.backend=backend
        i=ct.c_int
        p=ct.c_void_p
        if backend=='gpu':
            self.lib=ct.CDLL(str(HERE/'libultra_affine.so'))
            self.fun=self.lib.ua_gpu
            self.lib.ua_error.restype=ct.c_char_p
        else:
            assert backend in ('cpu1','cpu4')
            self.lib=ct.CDLL(str(HERE/'libref_batch.so'))
            self.fun=self.lib.ua_cpu
        self.fun.restype=i
        self.fun.argtypes=[i,i,p,i,p,p,p,ct.POINTER(Stats) if backend=='gpu' else i]

    def run(self,batch,trace):
        """Both calls take the same logical bank and descriptor views.
        Only input decoding and correctness checks are outside the wall clock.
        Return a flat map per concatenated query, with offsets in cuts.
        """
        t=time.perf_counter_ns()
        pairs=batch.pairs
        cuts=None
        maps=None
        scores=np.empty(len(pairs),'f4')
        if trace:
            cuts=np.empty(len(pairs)+1,'i8')
            cuts[0]=0
            np.cumsum(pairs['n'],dtype='i8',out=cuts[1:])
            maps=np.empty(int(cuts[-1]),'i4')
        st=Stats()
        gpu=self.backend=='gpu'
        # Prefault pageable output before DMA to avoid faults on the driver
        # copy path. This is inside GPU wall time and does not tax the CPU baseline.
        if gpu:
            scores.fill(np.nan)
            if trace:
                maps.fill(np.iinfo(np.int32).min)
        rc=self.fun(batch.mode,len(batch.bank),batch.bank.ctypes.data,len(pairs),
                    pairs.ctypes.data,scores.ctypes.data,
                    maps.ctypes.data if trace else None,
                    ct.byref(st) if gpu else int(self.backend[-1]))
        if rc:
            raise RuntimeError(self.lib.ua_error().decode() if gpu else f'CPU status {rc}')
        # GPU kernels scatter into caller order before the bulk D2H.
        result=(scores,maps,cuts)
        dt=(time.perf_counter_ns()-t)*1e-6
        metrics=dict(wall_ms=dt)
        if gpu:
            metrics.update({k:getattr(st,k) for k in STATS+MEM})
        return result,metrics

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
    (scores,maps,cuts),_= (runtime or Runtime('gpu')).run(batch,trace)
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
