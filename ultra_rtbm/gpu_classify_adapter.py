"""Exact UID-based classify engine. Pure import. Only an explicit GPU request opens CUDA."""
from __future__ import annotations
import ctypes as ct
import os,sys,threading,mmap,hashlib,json
from pathlib import Path
from time import perf_counter as clock
import numpy as np

__all__=['probe_gpu_classify_available','GPUClassifyEngine','GPUDispatch']
HERE=Path(__file__).resolve().parent
CACHE_SHA='ae126a33e2b0ca025674a4e1c55c3e422aeef27745378b0b385e33a4736cfd65'
PAYLOAD_SHA='b3d1f9bfc3af2e74a68f79bcbd0ad50c5c2633a09ca82ac444f8334a140b9497'
MIB=1<<20
SLOT=1536*MIB
P=ct.c_void_p
I=ct.c_int32
U=ct.c_uint64
PACKET=np.dtype([(name,'<i4') for name in 'n count nb np ne nsp'.split()]+
    [('wc','<f4'),('reserved','<i4'),('gauss','<f8',5)]+
    [(name,'<i4',8192)for name in ('row','off','a','b')]+
    [('wt','<f4',8192),('blocks','<f8',(1024,5)),('pairs','<f8',(8192,3))],align=True)
class _Audit(ct.Structure):
    _fields_=[(k,P)for k in ('matrix','path','score','state')]
class _Metric(ct.Structure):
    _fields_=[(k,U)for k in 'sp meta returned cells hi slot_used assets dev parts'.split()]+[
        (k,ct.c_double)for k in 'h2d compute d2h'.split()]

def _need(cond,msg):
    if not cond:raise ValueError(msg)
def _addr(x):return x.ctypes.data
def _digest(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def _path(name,lib_dir):
    root=lib_dir or os.environ.get('ULTRA_RTBM_CLASSIFY_LIB_DIR')
    places=[Path(root)] if root else [HERE,HERE/'lib']
    for d in places:
        path=d/name
        if path.is_file():
            sums={s.split()[1]:s.split()[0]for s in (d/'lib4.sha256').read_text().splitlines() if s}
            _need(_digest(path)==sums.get(name),'library SHA mismatch')
            return path.resolve()
    raise FileNotFoundError(name)
def probe_gpu_classify_available(lib_dir=None):
    """Explicit runtime probe. Invoke only after CPU producers are created."""
    if os.environ.get('CUDA_VISIBLE_DEVICES','0')!='0':return False,'requires GPU 0'
    try:
        for name in ('libfinish4.so','libclassify4.so'):_path(name,lib_dir)
        d=ct.CDLL('libcuda.so.1')
        i,x,y=I(),I(),I()
        if d.cuInit(0) or d.cuDeviceGet(ct.byref(i),0) or d.cuDeviceComputeCapability(ct.byref(x),ct.byref(y),i):
            return False,'GPU 0 unavailable'
        return (x.value,y.value)==(8,9),f'GPU 0 sm_{x.value}{y.value}'
    except (OSError,ValueError,AttributeError) as exc:return False,str(exc)

def _backend(contract,mode):
    _need(contract=='full_evidence' and mode=='exact','cuda-exact supports only full_evidence, exact')
    _need(PACKET.itemsize==401480 and sys.byteorder=='little' and ct.sizeof(P)==8,'ABI mismatch')
    _need(__debug__,'enabled assertions required')

def _assets(session):
    e=session.e
    _need(hasattr(e,'_mapped') and session.config.cache_dir is not None,'verified mmap session required')
    b=e._mapped
    root=Path(session.config.cache_dir).resolve()
    _need(_digest(root/'manifest.json')==CACHE_SHA and session.setup['payload_digest']==PAYLOAD_SHA,
          'wrong cache identity')
    for k,x in b.items():
        _need(isinstance(x,np.memmap) and not x.flags.writeable and x.flags.c_contiguous
              and Path(x.filename).resolve()==root/(k+'.bin'),'invalid mmap '+k)
    _need(len(e.rows)==7695 and np.array_equal(b['rows'],e.rows) and b['geom'].nbytes==580821616,
          'expected exactly 7695 authorized rows')
    rows=np.ascontiguousarray(np.column_stack([b[k+'_offsets'][:-1]for k in ('geom','blocks','pairs','valid')]+
        [e.lens[e.rows],np.diff(b['blocks_offsets'])//5]),dtype='<i8')
    _need(np.array_equal(np.diff(b['geom_offsets']),rows[:,4]**2) and
          np.array_equal(b['valid_offsets'],b['direct_offsets']) and
          np.array_equal(np.diff(b['valid_offsets']),rows[:,4]),'bad relative offsets')
    return [b[k] for k in ('geom','blocks','pairs','valid','direct')]+[rows]

class _Room:
    """Shared CPU intake for one producer. Only indexed control messages go through IPC."""
    def __init__(self):
        self.mem=mmap.mmap(-1,70*MIB)
        self.p=np.ndarray((),PACKET,buffer=self.mem)
        self.sp=np.ndarray((15*MIB,),'<f4',buffer=self.mem,offset=MIB)
        self.paths=np.ndarray((4*MIB,),'<i2',buffer=self.mem,offset=61*MIB)
    def close(self):
        self.p=self.sp=self.paths=None
        self.mem.close()
    def maps(self):
        n,c=int(self.p['n']),int(self.p['count'])
        _need(0<c<=8192 and 0<n<=8192 and n*c<=self.paths.size,'invalid path storage')
        return self.paths[:n*c].reshape(c,n)
    def check(self,lens):
        p=self.p
        n,c,ne,nb,npairs,num=map(int,(p[k]for k in ('n','count','ne','nb','np','nsp')))
        _need(n>0 and 0<c<=8192 and 0<num<=self.sp.size and 0<=ne<=8192 and
              0<=nb<=1024 and 0<=npairs<=8192,'bad UID submission size')
        _need(np.isfinite(self.sp[:num]).all() and np.isfinite(p['gauss']).all() and
              np.isfinite(p['blocks'][:nb]).all() and np.isfinite(p['pairs'][:npairs]).all(),
              'nonfinite GPU input')
        r=p['row'][:c]
        _need(r.min()>=0 and r.max()<len(lens),'unauthorized row')
        o=p['off'][:c].astype('i8')
        _need(o.min()>=0 and np.all(o+n*lens[r]<=num),'invalid matrix offset')
        self.maps()
        return int(n*lens[r].sum())

class _Device:
    def __init__(self,arrays,lib_dir=None):
        self.ptr=None
        ok,reason=probe_gpu_classify_available(lib_dir)
        if not ok:raise RuntimeError(reason)
        lib=self.lib=ct.CDLL(str(_path('libclassify4.so',lib_dir)))
        lib.gpu4_open.argtypes=[I,P,P,U]
        lib.gpu4_open.restype=P
        lib.gpu4_run.argtypes=[P,P,P,P,P,P,U]
        lib.gpu4_run.restype=I
        lib.gpu4_close.argtypes=[P]
        lib.gpu4_close.restype=None
        lib.gpu4_error.argtypes=[]
        lib.gpu4_error.restype=ct.c_char_p
        _need(len(arrays)==6 and all(a.flags.c_contiguous for a in arrays),'asset layout')
        _need([a.dtype.str for a in arrays]==['<f8','<f8','<f8','|b1','|b1','<i8'] and
              arrays[5].shape[1:]==(6,),'asset ABI')
        self.lens=arrays[-1][:,4].copy()
        args=(P*6)(*map(_addr,arrays))
        sizes=(U*6)(*[a.nbytes for a in arrays])
        self.ptr=lib.gpu4_open(len(self.lens),args,sizes,PACKET.itemsize)
        if not self.ptr:raise RuntimeError(lib.gpu4_error().decode())
    def close(self):
        if self.ptr:
            self.lib.gpu4_close(self.ptr)
            self.ptr=None
    def submit(self,room,audit=False,limit=SLOT):
        if not self.ptr:raise RuntimeError('closed GPU engine')
        start=clock()
        cells=room.check(self.lens)
        p=room.p
        c,n=int(p['count']),int(p['n'])
        trace=raw=None
        if audit:
            trace=[np.empty((4,cells),'<f4'),np.empty((3,c,n),'<i4'),
                   np.empty((3,c),'<f4'),np.empty((3,c),'u1')]
            raw=_Audit(*map(_addr,trace))
        m=_Metric()
        rc=self.lib.gpu4_run(self.ptr,_addr(p),_addr(room.sp),_addr(room.paths),
                             ct.byref(raw)if raw is not None else None,ct.byref(m),limit)
        if rc:raise ValueError(self.lib.gpu4_error().decode())
        s={k:getattr(m,k)for k,_ in m._fields_}
        _need(m.sp==int(p['nsp'])*4 and m.returned==n*c*2 and m.cells==cells,'traffic mismatch')
        _need(m.assets<.7*2**30 and m.slot_used<=SLOT and m.dev<=4*2**30,'GPU pool exceeded')
        _need(room.maps().min()>=-1,'invalid traceback range')
        s['service_s']=clock()-start
        return s,trace

def _cpu(lib_dir):
    lib=ct.CDLL(str(_path('libfinish4.so',lib_dir)))
    lib.cpu4_finish.argtypes=[I,I,P,P,P,P,ct.c_char_p,ct.c_char_p,P,P,P,P]
    lib.cpu4_finish.restype=I
    lib.cpu4_audit.argtypes=[P,P,P,P,P,P,P,U,P]
    lib.cpu4_audit.restype=I
    lib.cpu4_error.argtypes=[]
    lib.cpu4_error.restype=ct.c_char_p
    return lib

def _native():
    if __package__:
        from . import native
    else:
        from ultra_rtbm import native
    return native

class _Producer:
    def __init__(self,session,room,lib_dir):
        self.session=session
        self.e=e=session.e
        self.index=np.full(len(e.A),-1,'i4')
        self.index[e.rows]=np.arange(len(e.rows))
        self.cpu=_cpu(lib_dir)
        self.target=''.join(s for _,s in sorted(e.S.items())).encode('ascii')
        self.cos=np.empty(15*MIB,'<f4')
        self.room=room
        self.native=_native()
        self.records=[]
    def classify(self,a,request,audit=False,service=None):
        begin=clock()
        e,room=self.e,self.room
        q=e.prep(a,True,e.params['alpha'])
        s=q['seq']
        n=len(s)
        js=q['js'].astype('i4')
        count=len(js)
        _need(n==a['L'] and js.tolist()==a['eligible_rows'] and count==a['n_eligible_chains']
              and n*count<=room.paths.size and count<=8192 and n<=8192,'eligibility or key mismatch')
        _need(count>0,'empty frozen query')
        handle=self.native.query_pack(e,q)
        obj,buf,ea,eb,wt=q['_exact']
        blocks,pairs=buf
        nb,ne,npr=len(blocks),len(ea),len(pairs)
        _need(nb<=1024 and ne<=8192 and npr<=8192,'query descriptor limit')
        p=room.p
        # Clear only the metadata slab, never share residual records across submissions.
        ct.memset(_addr(p),0,PACKET.itemsize)
        for k,v in dict(n=n,count=count,nb=nb,np=npr,ne=ne,wc=obj.wc,gauss=e.gauss).items():p[k]=v
        for k,v in [('blocks',blocks),('pairs',pairs),('a',ea),('b',eb),('wt',wt)]:p[k][:len(v)]=v
        p['row'][:count]=self.index[js]
        uid=e.units[js]
        target_offsets=np.ascontiguousarray(e.offsets[uid],dtype='i4')
        groups={}
        for i,u in enumerate(uid):groups.setdefault(u,[]).append(i)
        prep=clock()
        pos=0
        held={}
        for ix,(u,positions) in enumerate(groups.items()):
            if service is not None and ix%12==0:service()
            h=e.pre_u(q,u)
            sp=h['base']+e.params['ri']*h['center']+e.params['pp']*h['pp']
            end=pos+sp.size
            _need(sp.shape==h['cos'].shape==(n,len(e.S[u])) and sp.dtype==h['cos'].dtype==np.float32
                  and sp.flags.c_contiguous and end<=room.sp.size,'bad UID input')
            room.sp[pos:end]=sp.ravel()
            self.cos[pos:end]=h['cos'].ravel()
            p['off'][positions]=pos
            held[u]=h
            pos=end
        p['nsp']=pos
        _need(pos==a['mode0_cells'],'UID coverage')
        ready=clock()
        stats,trace=request(room,audit)
        received=clock()
        _need(stats['cells']==a['chain_cells'],'chain coverage')
        maps=room.maps().copy()
        if audit:
            _need(trace is not None,'missing diagnostic capture')
            tally=np.zeros(14,'<u8')
            raw=_Audit(*map(_addr,trace))
            rc=self.cpu.cpu4_audit(ct.byref(handle),e.templates,_addr(js),_addr(p),_addr(room.sp),
                                   ct.byref(raw),_addr(maps),stats['cells'],_addr(tally))
            if rc:raise AssertionError(self.cpu.cpu4_error().decode())
            stats.update(steps=tally[:3].tolist(),wave_cells=tally[3:6].tolist(),
                positions=tally[6:9].tolist(),stop=tally[9:].tolist(),
                audit_sha=[hashlib.sha256(memoryview(z).cast('B')).hexdigest()for z in trace[1:]])
            del trace
        counts=np.empty((4,count),'<i2')
        tier=np.empty(count,'u1')
        rc=self.cpu.cpu4_finish(n,count,e.templates,_addr(js),_addr(p['off']),_addr(target_offsets),
                  s.encode('ascii'),self.target,_addr(self.cos),_addr(maps),_addr(counts),_addr(tier))
        _need(not rc,'invalid compact template path')
        z=dict(reasons=q['reasons'],eligible_rows=js,pair_map=maps,n_aligned=counts[0],
               n_match=counts[1],n_direct=counts[2],n_usable=counts[3],tier=tier,
               components=q['z'][js],retrieval=e.retrieve(q,e.params))
        # Keep cos and other per-UID arrays local through CPU counting only.
        # P3 reference.full still recomputes nominated m3 independently at pack time.
        held.clear()
        stats.update(key=a['key'],uid_pairs=len(groups),count=count,n=n,pid=os.getpid(),
             prep_s=prep-begin,pre_u_s=ready-prep,wait_service_s=received-ready,
             finish_audit_s=clock()-received,audit=audit)
        self.records.append(stats)
        return q,z

def _threads(children=()):
    dirs=[Path('/proc')/str(pid)for pid in [os.getpid(),*children]]
    th=sum(len(os.listdir(p/'task'))for p in dirs)
    rss=sum(int((p/'status').read_text().split('VmRSS:')[1].split()[0])for p in dirs)
    if th>6 or rss>=64*1024**2:raise RuntimeError(('resources',th,rss))
    return dict(threads=th,rss_kib=rss)

class GPUClassifyEngine:
    """Single owner, given a P3 Session with its validated default mmap attached.

    classify_query takes a frozen dev60 index, key, or Session query record.
    Return matches native.classify(e,a), including all original evidence fields.
    """
    backend='cuda-exact'
    def __init__(self,session,*,mode='exact',contract='full_evidence',lib_dir=None,
                 audit=False,slot_limit=SLOT):
        _backend(contract,mode)
        self.closed=True
        self.session=session
        self.lib_dir=lib_dir
        self.owner=(os.getpid(),threading.get_ident())
        self.limit=slot_limit
        self.audit=audit
        self._busy=False
        arrays=_assets(session)
        self.cache_sha256=CACHE_SHA
        self.device=None
        self.room=_Room()
        before=clock()
        try:
            self.producer=_Producer(session,self.room,lib_dir)
            self.device=_Device(arrays,lib_dir)
            self.resources=_threads()
            self.init_s=clock()-before
            self.closed=False
        except BaseException:
            if self.device:self.device.close()
            self.room.close()
            raise
    def _check(self):
        if self.owner!=(os.getpid(),threading.get_ident()):raise RuntimeError('wrong GPU owner')
        if self.closed:raise RuntimeError('closed GPU engine')
        if self._busy:raise RuntimeError('GPU engine busy')
    def __enter__(self):
        self._check()
        return self
    def __exit__(self,*exc):self.close()
    def close(self):
        if self.closed:return
        self._check()
        self.device.close()
        self.room.close()
        self.producer=None
        self.closed=True
    def _request(self,room,audit):
        return self.device.submit(room,audit,self.limit)
    @property
    def last_stats(self):return self.producer.records[-1]
    def classify_query(self,query,*,audit=None,contract='full_evidence',mode='exact',_service=None):
        self._check()
        _backend(contract,mode)
        s=self.session
        if isinstance(query,str):query=s.keys[query]
        if isinstance(query,dict):
            _need(query is s.e.Q[s.keys[query['key']]],'require approved query instance')
            a=query
        else:
            _need(type(query)is int and 0<=query<len(s.e.Q),'unknown dev key')
            a=s.e.Q[query]
        self._busy=True
        try:
            return self.producer.classify(a,self._request,self.audit if audit is None else audit,_service)
        finally:self._busy=False

def _shard(session,i,where):
    if __package__:
        from .search import Task
    else:
        from ultra_rtbm.search import Task
    return session.shard(Task(0,'full_evidence',[i],Path(where)))[0]

def _child(session,room,conn,lib_dir):
    """No CUDA in this process. The pipe carries work indices, control and scalar metrics."""
    import traceback,resource
    try:
        producer=_Producer(session,room,lib_dir)
        def send_request(slot,audit):
            assert room is slot and not audit
            conn.send(('ready',None))
            msg=conn.recv()
            if msg is None:raise EOFError('owner cancelled')
            return msg,None
        session.e.alignall=lambda a:producer.classify(a,send_request)
        while True:
            task=conn.recv()
            if task is None:return
            i,out=task
            producer.records.clear()
            result=_shard(session,i,out)
            rec=producer.records[0]
            rec['rss_kib']=resource.getrusage(0).ru_maxrss
            conn.send(('done',(result,rec)))
    except (EOFError,BrokenPipeError):pass
    except BaseException:
        try:conn.send(('error',traceback.format_exc()))
        except OSError:pass
    finally:
        conn.close()

class GPUDispatch:
    """P3 Dispatch interface. One GPU owner with up to two CPU-only producers.

    Construct in a fresh, single-threaded CPU process with a P3 cpu-exact
    Session already attached to the default verified mmap. Contexts and
    workers persist across repetitions, never answers.
    """
    def __init__(self,workers,sessions,*,lib_dir=None):
        from multiprocessing.connection import Pipe
        _need(workers in (1,2,3,4) and len(sessions)==1,'expected one session')
        self.pid=os.getpid()
        self.n=min(3,workers)
        self.requested=workers
        self.session=session=sessions[0]
        self.original=session.e.alignall
        self.kids={}
        self.gpu=None
        self.closed=False
        self.rows=[]
        self.work_stats=[]
        self._pump=None
        self.peaks={}
        if self.n>1:
            m=Path('/proc/self/maps').read_text()
            if len(os.listdir('/proc/self/task'))!=1 or any(s in m for s in
                    ('libcuda.so','libcudart','libclassify4.so','libtorch')):
                raise RuntimeError('create producers in a fresh CPU-only process before GPU initialization')
        try:
            for _ in range(self.n-1):
                room=_Room()
                a,b=Pipe()
                pid=os.fork()
                if pid==0:
                    a.close()
                    for conn in self.kids:conn.close()
                    try:_child(session,room,b,lib_dir)
                    finally:os._exit(0)
                b.close()
                self.kids[a]=(pid,room)
            self.gpu=GPUClassifyEngine(session,lib_dir=lib_dir)
            self.pids=[v[0]for v in self.kids.values()]
            self.resources=_threads(self.pids)
            self.peaks=dict(self.resources)
            session.e.alignall=lambda a:self.gpu.classify_query(a,_service=self._pump)
        except BaseException:
            self.close()
            raise
    def close(self):
        if self.closed:return
        if os.getpid()!=self.pid:raise RuntimeError('invalid owner process')
        self.closed=True
        self.session.e.alignall=self.original
        for c in self.kids:
            try:c.send(None)
            except OSError:pass
            c.close()
        for pid,room in self.kids.values():
            os.waitpid(pid,0)
            room.close()
        self.kids.clear()
        if self.gpu:self.gpu.close()
    def __enter__(self):
        if self.closed:raise RuntimeError('closed dispatcher')
        return self
    def __exit__(self,*exc):self.close()
    def run(self,slot,kind,ids,out):
        import resource
        from multiprocessing.connection import wait
        _backend(kind,'exact')
        _need(not self.closed and os.getpid()==self.pid and slot==0,'bad dispatcher')
        _need(bool(ids) and len(ids)==len(set(ids)) and min(ids)>=0 and max(ids)<len(self.session.e.Q),
              'invalid index list')
        x=self.session.e.Q
        order=list(ids)
        if self.n>1:
            order.sort(key=lambda i:-(x[i]['chain_cells']+5000*x[i]['n_eligible_chains']))
        todo=iter(order)
        active={}
        rows=[]
        stats=[]
        self.gpu.producer.records.clear()
        self.peaks=_threads(self.pids)
        start=clock()
        def check_load():
            sample=_threads(self.pids)
            for k,v in sample.items():self.peaks[k]=max(self.peaks[k],v)
        def send(c):
            i=next(todo,None)
            if i is not None:
                active[c]=i
                c.send((i,str(out)))
        def pump(block=False):
            if not active:return
            for c in wait(tuple(active),timeout=None if block else 0):
                mode,value=c.recv()
                if mode=='error':raise RuntimeError(value)
                if mode=='ready':
                    report,_=self.gpu.device.submit(self.kids[c][1])
                    c.send(report)
                elif mode=='done':
                    r,rec=value
                    assert r[0]['index']==active.pop(c)
                    rows.append(r)
                    stats.append(rec)
                    send(c)
                else:raise RuntimeError('unknown worker response')
        try:
            for c in self.kids:send(c)
            self._pump=pump if active else None
            for i in todo:
                pump()
                rows.append(_shard(self.session,i,out))
                rec=self.gpu.last_stats
                rec['rss_kib']=resource.getrusage(0).ru_maxrss
                stats.append(rec)
                check_load()
                pump()
            while active:pump(True)
            check_load()
        except BaseException:
            self.close()
            raise
        finally:self._pump=None
        self.work_stats=stats
        spent=clock()-start
        peaks=[max((r['rss_kib'] for r in stats if r['pid']==pid),default=0)
               for pid in [os.getpid(),*self.pids]]
        if sum(peaks)>=64*1024**2:raise RuntimeError('RSS budget')
        return rows,spent,peaks
