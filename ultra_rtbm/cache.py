"""Immutable numeric cache for the Phase 1 development fold only."""
from __future__ import annotations
import fcntl, os, shutil, tempfile, sys
from pathlib import Path
import numpy as np
from . import native, reference
from .assets import digest, load, now, save, signature, verify, P1, P2, P3

SCHEMA="CacheManifestV1"
TRIPLE={"geom":580821616,"adj":72602702,"unit":661601280}
TYPES={"rows":"<i8","uids":"<i8","geom":"<f8","adj":"|b1","unit":"<f4",
       "valid":"|b1","direct":"|b1","blocks":"<f8","pairs":"<f8"}
DATA=("geom","adj","unit","valid","direct","blocks","pairs")
TYPES.update({k+"_offsets":"<i8" for k in DATA})

def identity(e):
    """Include raw asset, policy, exact code, FP environment and layout identities."""
    files=('cache.py','reference.py','native.py','geometry.py')
    hashes={f:digest(Path(__file__).with_name(f)) for f in files}
    return dict(schema=SCHEMA,layout=1,dtypes=TYPES,offset_unit="elements",
                endian=sys.byteorder,source=hashes,asset_hashes=e.assets.checked.copy(),
                phase1=P1,phase2=P2,phase3=P3,numpy=np.__version__,
                flags="-O3 -std=c++17 -fno-fast-math -ffp-contract=off -march=native",
                normalization="M2.unit(float32) by allowed uid",
                fold="reject==0 and !devdeny",row_sha256=signature(e.rows.tolist()))

def layout(e):
    rows=e.rows.astype('<i8')
    if len(rows)!=7695 or not np.array_equal(rows,np.flatnonzero((e.reject==0)&~e.devdeny)):
        raise ValueError("development pool mismatch")
    uids=np.unique(e.units[rows]).astype('<i8')
    return rows,uids

def publish_tables(e,directory):
    rows,uids=layout(e)
    info=identity(e)
    files={}
    def store(name,arr):
        p=directory/(name+'.bin')
        if arr.dtype.str!=TYPES[name] or arr.ndim!=1:
            raise ValueError(name)
        with p.open('xb') as f:
            arr.tofile(f)
            f.flush()
            os.fsync(f.fileno())
        files[name]=dict(bytes=arr.nbytes,sha256=digest(p))
        p.chmod(0o444)
    store("rows",rows)
    store("uids",uids)
    def table(name,arrays):
        offsets=np.empty(len(arrays)+1,dtype='<i8')
        offsets[0]=0
        np.cumsum([x.size for x in arrays],dtype='<i8',out=offsets[1:])
        store(name+'_offsets',offsets)
        store(name,np.concatenate([a.ravel() for a in arrays]))
    table("geom",[e.table[j] for j in rows])
    table("adj",[e.adj[j] for j in rows])
    table("unit",[e.normalized[u] for u in uids])
    for name,col in (("valid",1),("direct",2)):
        table(name,[e.template_buffers[j][col] for j in rows])
    for name,col in (("blocks",0),("pairs",1)):
        table(name,[e.template_buffers[j][0][col] for j in rows])
    meta=dict(schema=SCHEMA,key=signature(info),identity=info,files=files,rows=len(rows),
              uids=len(uids),raw_table_bytes=sum(TRIPLE.values()))
    meta["payload_digest"]=signature(files)
    save(directory/"manifest.json",meta)
    (directory/"manifest.json").chmod(0o444)
    return meta

def checked_index(e,b):
    rows,uids=layout(e)
    if not np.array_equal(rows,b['rows']) or not np.array_equal(uids,b['uids']):
        raise ValueError("cache row or uid order mismatch")
    lens=e.lens[rows].astype('<i8')
    sizes={"geom":lens*lens,"adj":lens*lens,"direct":lens,"valid":lens,
           "unit":np.array([len(e.S[u])*1280 for u in uids])}
    for name in DATA:
        offsets=b[name+'_offsets']
        count=len(uids) if name=='unit' else len(rows)
        if (len(offsets)!=count+1 or offsets[0]!=0 or offsets[-1]!=b[name].size
                or (offsets<0).any() or (offsets[1:]<offsets[:-1]).any()
                or (offsets>b[name].size).any()):
            raise ValueError("out-of-bounds offsets "+name)
        if name in sizes and not np.array_equal(np.diff(offsets),sizes[name]):
            raise ValueError("bad span "+name)
    for name,width in (("blocks",5),("pairs",3)):
        if (b[name+'_offsets']%width).any():
            raise ValueError("misaligned stem table")
    # Verify all local indices before constructing a single native pointer.
    lengths=np.diff(b["blocks_offsets"])//5
    counts=np.diff(b["pairs_offsets"])//3
    blocks=b['blocks'].reshape(-1,5)
    pairs=b['pairs'].reshape(-1,3)
    if not np.isfinite(blocks).all() or not np.isfinite(pairs).all():
        raise ValueError("nonfinite stem rows")
    n=blocks[:,0]
    if ((n<1).any() or (n>lens.max()).any() or (n!=np.floor(n)).any()):
        raise ValueError("bad stem size")
    cum=np.r_[0,np.cumsum(n.astype('<i8'))]
    if not np.array_equal(cum[b['blocks_offsets']//5],b['pairs_offsets']//3):
        raise ValueError("inconsistent stem counts")
    if not np.array_equal(cum[:-1]-np.repeat(b["pairs_offsets"][:-1]//3,lengths),blocks[:,4]):
        raise ValueError("bad relative stem offsets")
    ij=pairs[:,:2]
    if (ij<0).any() or (ij>=np.repeat(lens,counts)[:,None]).any() or (ij!=np.floor(ij)).any():
        raise ValueError("invalid stem endpoints")

def read(e,directory):
    t=now()
    d=Path(directory)
    manifest=d/'manifest.json'
    if not manifest.is_file() or manifest.is_symlink():
        raise ValueError("missing cache manifest")
    meta=load(manifest)
    info=identity(e)
    if (meta.get('schema')!=SCHEMA or meta.get('identity')!=info
            or meta.get('key')!=signature(info) or meta.get('rows')!=7695
            or meta.get('uids')!=len(np.unique(e.units[e.rows]))
            or meta.get('raw_table_bytes')!=sum(TRIPLE.values())):
        raise ValueError("stale or incompatible cache")
    files=meta["files"]
    if set(files)!=set(TYPES) or signature(files)!=meta["payload_digest"]:
        raise ValueError("inconsistent cache inventory")
    if {p.name for p in d.iterdir()}!={"manifest.json"}|{k+".bin" for k in TYPES}:
        raise ValueError("unexpected or missing cache file")
    for k,v in files.items():
        p=d/(k+'.bin')
        if (not p.is_file() or p.is_symlink() or p.stat().st_size!=v["bytes"]
                or v["bytes"]%np.dtype(TYPES[k]).itemsize or (k in TRIPLE and v["bytes"]!=TRIPLE[k])):
            raise ValueError("invalid cache size "+k)
        verify(p,v["sha256"])
    t1=now()
    b={k:np.memmap(d/(k+".bin"),mode='r',dtype=dt) for k,dt in TYPES.items()}
    t2=now()
    # Explicitly count first access through this mapping, after the checksum pass.
    touch=sum(int(x.view("u1")[::4096].sum(dtype=np.int64)) for x in b.values())
    t3=now()
    checked_index(e,b)
    report=dict(key=meta['key'],payload_digest=meta['payload_digest'],rows=meta['rows'],
                bytes=sum(v['bytes'] for v in files.values()),table_bytes=TRIPLE,
                verify_s=t1-t+now()-t3,mmap_s=t2-t1,first_touch_s=t3-t2,touch=touch)
    return b,report

def attach(e,directory):
    begin=now()
    native.bind(e)
    b,report=read(e,directory)
    def view(name,i):
        o=b[name+'_offsets']
        return b[name][o[i]:o[i+1]]
    e._mapped=b
    e.templates=(native.Template*len(e.A))()
    e.template_buffers={}
    e.table={}
    e.adj={}
    e.normalized={u:view('unit',i).reshape(-1,1280)for i,u in enumerate(b['uids'])}
    for i,j in enumerate(b['rows']):
        n=int(e.lens[j])
        geom=view('geom',i).reshape(n,n)
        e.adj[j]=view('adj',i).reshape(n,n)
        e.table[j]=geom
        blocks=view('blocks',i).reshape(-1,5)
        pairs=view('pairs',i).reshape(-1,3)
        valid,direct=view('valid',i),view('direct',i)
        st=native.Stems(native.addr(blocks),native.addr(pairs),len(blocks),n)
        e.templates[j]=native.Template(st,native.addr(geom),native.addr(valid),native.addr(direct))
        e.template_buffers[j]=((blocks,pairs),valid,direct)
    report['total_s']=now()-begin
    return native.connect(e,report)

def build(assets,directory):
    if not directory:
        raise ValueError("cache directory required")
    target=Path(directory).absolute()
    target.parent.mkdir(parents=True,exist_ok=True)
    lock=target.with_name('.'+target.name+'.lock')
    with lock.open('a+b') as fd:
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as ex:
            raise RuntimeError("concurrent cache builder") from ex
        if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
            raise FileExistsError("immutable cache target is not empty")
        start=now()
        assets.search()
        e=reference.engine(assets)
        setup=native.attach(e)
        pending=Path(tempfile.mkdtemp(prefix='.'+target.name+'-',dir=target.parent))
        try:
            meta=publish_tables(e,pending)
            built=now()
            buf,report=read(e,pending)
            if any(x.flags.writeable for x in buf.values()):
                raise ValueError("invalid mapping")
            del buf
            os.replace(pending,target)
        finally:
            if pending.exists():
                shutil.rmtree(pending)
        return dict(report,build_s=built-start,publish_s=now()-start,source_tables_s=setup['total_s'],
                    manifest_sha256=digest(target/'manifest.json'),directory=str(target),schema=meta['schema'])

