"""B2/C2. Inherit eligibility, stable sort, medoid, features and packing from Track 1."""
import math
import numpy as np
from .assets import digest, now
import ctypes as ct
from collections import defaultdict
from . import geometry, reference as ref

P=ct.c_void_p
I=ct.c_int
F=ct.c_float
def addr(x):return int(x.ctypes.data)
class Stems(ct.Structure):
    _fields_=[('blocks',P),('pairs',P),('n',I),('len',I)]
class Template(ct.Structure):
    _fields_=[('st',Stems),('geom',P),('valid',P),('direct',P)]
class Query(ct.Structure):
    _fields_=[('st',Stems),('a',P),('b',P),('weighted',P),('gauss',P),('stats',P),('affine',P),('edges',I),('wc',F)]

def pack_stems(n,st):
    b=np.empty((len(st),5),np.float64)
    pairs=[]
    for j,s in enumerate(st):
        assert len(s['pairs'])==s['n_bp']>0
        b[j]=s['n_bp'],s['span'],s['mid'],s['mean_prob'],len(pairs)
        pairs.extend(s['pairs'])
    arr=np.asarray(pairs,'d').reshape(-1,3)
    assert not len(arr) or (arr[:,:2].min()>=0 and arr[:,:2].max()<n)
    return Stems(addr(b),addr(arr),len(st),n),(b,arr)

def query_pack(e,q):
    if '_exact' not in q:
        ii,kk,ww,blocks=q['e']
        n=len(q['seq'])
        st,hold=pack_stems(n,blocks)
        a=np.r_[ii,kk].astype('i4')
        b=np.r_[kk,ii].astype('i4')
        wt=e.params['pair']*np.r_[ww,ww]
        assert wt.dtype==np.float32 and len(a)==len(b)==len(wt)
        assert not len(a) or (a.min()>=0 and a.max()<n)
        obj=Query(st,addr(a),addr(b),addr(wt),addr(e.gauss),addr(e.counts),ct.cast(e.dp,P),len(a),e.params['stem'])
        q['_exact']=obj,hold,a,b,wt
    return q['_exact'][0]

def avx_nw(e,seq,us):
    if not len(us):return np.empty(0,'d')
    assert seq in e.uid
    offsets=e.offsets[us]
    lengths=e.lengths[us]
    assert lengths.min()>0 and lengths.max()<=768
    pairs=np.empty((len(us),5),'i4')
    pairs[:,0]=e.offsets[e.uid[seq]]
    pairs[:,1]=offsets
    pairs[:,2]=len(seq)
    pairs[:,3]=lengths
    pairs[:,4].view('f4')[:]=1.
    scores=np.empty(len(us),'f')
    rc=e.avx(0,len(e.bank),addr(e.bank),len(us),addr(pairs),addr(scores),None,1)
    if rc:raise RuntimeError(('ua_avx',rc))
    return np.array([float(v)/(len(seq)+int(m))for v,m in zip(scores,lengths)],'d')

def classify(e,a):
    params=e.params
    q=e.prep(a,True,params['alpha'])
    handle=query_pack(e,q)
    js=q['js'].astype('i4')
    s=a['seq']
    n=len(s)
    maps=np.empty((len(js),n),'i2')
    al=np.empty(len(js),'i2')
    ma,di,us=(np.empty_like(al)for _ in range(3))
    tier=np.empty(len(js),'u1')
    groups=defaultdict(list)
    for i,u in enumerate(e.units[js]):
        groups[u].append(i)
    outputs=list(map(addr,[maps,al,ma,di,us,tier]))
    qb=s.encode('ascii')
    for u,idx in groups.items():
        h=e.pre_u(q,u)
        sp=h['base']+params['ri']*h['center']+params['pp']*h['pp']
        cos=h['cos']
        assert sp.dtype==cos.dtype==np.float32 and sp.flags.c_contiguous and cos.flags.c_contiguous
        pos=np.asarray(idx,'i4')
        e.exact.exact_group(ct.byref(handle),e.templates,addr(js),addr(pos),len(idx),
                          addr(sp),addr(cos),qb,e.S[u].encode('ascii'),*outputs)
    return q,dict(reasons=q['reasons'],eligible_rows=js,pair_map=maps,n_aligned=al,n_match=ma,n_direct=di,
                  n_usable=us,tier=tier,components=q['z'][js],retrieval=e.retrieve(q,params))

def bind(e,profile_lib=None):
    AVX,manifest2=e.assets.AVX,e.assets.m2
    e.exact=lib=ct.CDLL(str(profile_lib or e.assets.pair))
    assert lib.exact_init(ct.sizeof(Template),ct.sizeof(Query))==1
    lib.exact_corridor.argtypes=[P,P,P]
    lib.exact_corridor.restype=ct.c_double
    lib.exact_path.argtypes=[P]*5
    lib.exact_path.restype=None
    lib.exact_group.argtypes=[P]*4+[I,P,P,ct.c_char_p,ct.c_char_p]+[P]*6
    lib.exact_group.restype=None
    assert digest(AVX)==manifest2['pinned_tools_and_dbs']['phase1/track2/libavx512.so']
    e.avx=ct.CDLL(str(AVX)).ua_avx
    e.avx.argtypes=[I,I,P,I,P,P,P,I]
    e.avx.restype=I
    e.counts=np.zeros(7,'i8')
    e.gauss=np.array([math.exp(-0.5*(d/1.1)**2) for d in range(-2,3)],'d')
    e.offsets=np.full(max(e.S)+1,-1,'i4')
    e.lengths=np.zeros_like(e.offsets)
    all_bytes=bytearray()
    for u,s in sorted(e.S.items()):
        e.offsets[u]=len(all_bytes)
        e.lengths[u]=len(s)
        all_bytes.extend(s.replace('X','N').encode())
    e.bank=np.frombuffer(all_bytes,'u1')
    e.avx_nw=lambda seq,us:avx_nw(e,seq,us)
    ref.definitions(e.assets,e.__dict__,'M2/engine.py','prep pre_u',replace=[
        ("np.load('prior/mono/'+sha(s)+'.npz'","np.load(M2ROOT/('prior/mono/'+sha(s)+'.npz')"),
        ('np.array([nw(s,S[i])[0]for i in U])','avx_nw(s,U)'),
        ('unit(H[u]).T','normalized[u].T')])

def attach(e,profile_lib=None):
    t=now()
    bind(e,profile_lib)
    begin=now()
    e.normalized={u:e.unit(e.H[u])for u in np.unique(e.units[e.rows])}
    for h in e.normalized.values():h.flags.writeable=False
    t0=now()
    e.templates=(Template*len(e.A))()
    e.template_buffers={}
    e.adj={}
    for j in e.rows:
        a=e.A[j]
        b=a['bp_cww'].astype(int)
        adj=geometry.adjacency(a['length'],b)
        x=np.asarray(a['coords_3bead'][:,2,:])
        valid=np.isfinite(x).all(1)
        direct=np.isfinite(x[:,0])
        st,buf=pack_stems(len(x),e.G.extract_stem_blocks(len(x),b))
        for arr in (adj,valid,direct,*buf):arr.flags.writeable=False
        e.template_buffers[j]=(buf,valid,direct)
        e.templates[j]=Template(st,None,addr(valid),addr(direct))
        e.adj[j]=adj
    t1=now()
    e.table,meta=geometry.build((j,np.asarray(e.A[j]['coords_3bead'][:,2,:]),e.adj[j]) for j in e.rows)
    for j,a in e.table.items():e.templates[j].geom=addr(a)
    meta.update(bind_s=begin-t,unit_s=t0-begin,graph_s=t1-t0,total_s=now()-t,
                unit_bytes=sum(v.nbytes for v in e.normalized.values()),adj_bytes=sum(v.nbytes for v in e.adj.values()))
    return connect(e,meta)

def connect(e,meta):
    def corridor(q,j,h):
        obj=query_pack(e,q)
        t=e.templates[int(j)]
        assert t.geom
        c=np.empty((obj.st.len,t.st.len),'f')
        sk=e.exact.exact_corridor(ct.byref(obj),ct.byref(t),addr(c))
        return c,round(sk,4),e.adj[j]
    def pairmap(q,j,start,c,adj,wc,wp):
        obj=query_pack(e,q)
        t=e.templates[int(j)]
        assert t.geom and wc==e.params['stem'] and wp==e.params['pair']
        assert start.shape==c.shape==(obj.st.len,t.st.len) and start.dtype==c.dtype==np.float32
        assert start.flags.c_contiguous and c.flags.c_contiguous
        m=np.empty(obj.st.len,'i4')
        e.exact.exact_path(ct.byref(obj),ct.byref(t),addr(start),addr(c),addr(m))
        return m
    e.corridor=corridor
    e.pairmap=pairmap
    e.alignall=lambda a:classify(e,a)
    return meta
