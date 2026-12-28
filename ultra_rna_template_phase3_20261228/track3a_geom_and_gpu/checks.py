"""Smoke tests and contract tests. Run each backend in a fresh process."""
import sys,os,hashlib,json,threading
from pathlib import Path
import numpy as np
from locked import verify_lock, AUDIT, HERE

def no_cuda():
    maps=Path("/proc/self/maps").read_text()
    assert all(k not in maps for k in ("libcuda.so","libcudart","librigid_gpu.so","libtorch"))
    assert not any(k=="torch" or k.startswith("torch.") for k in sys.modules)

no_cuda()
from geom3d_adapter import (GeometryBatch, GeometryEngine, GeometryLeaseError,
                            PAIR, prepare_panel, probe_cuda_available)
no_cuda()

MF=json.loads((AUDIT/"PHASE3_FROZEN_MANIFEST.json").read_text())
PANEL=Path(MF["fixed_search3d_protocol"]["panel"])
BASE=HERE.parents[1]/"phase2_exec/track2a_cuda_v2"

def save(name,data):
    (HERE/name).write_text(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n")

def digest(a):return hashlib.sha256(memoryview(a).cast("B")).hexdigest()

def resources():
    import resource
    t=len(os.listdir("/proc/self/task"))
    rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    assert t<=6 and rss<64*1024**2
    return dict(threads=t,rss_kib=rss)

def check(backend):
    verify_lock()
    tests=[]
    def reject(label,kind,func):
        try:func()
        except kind:tests.append(label)
        else:raise AssertionError(label)
    batch=prepare_panel(PANEL)
    assert (batch.nq,batch.nt,batch.map_entries,batch.cells)==(12,8199,14594220,959594440)
    assert batch.source_sha256==MF["pinned_artifacts"]["phase1/frozen_inputs/mode2_panel_12x8199.npz"]["sha256"]
    print(batch.q_rows,batch.cells,flush=True)
    reject("wrong_backend",ValueError,lambda:GeometryEngine("gpu"))
    reject("wrong_mode",ValueError,lambda:GeometryEngine("cpu4",mode="exact"))
    if backend=="cpu4":
        os.environ["CUDA_VISIBLE_DEVICES"]=""
        assert not probe_cuda_available()[0]
        reject("explicit_disabled_cuda",RuntimeError,lambda:GeometryEngine("cuda"))
        with GeometryEngine() as alt:
            assert alt.backend=="cpu4" and alt.fallback_reason
        no_cuda()
    else:
        assert probe_cuda_available()[0]
    x=np.arange(36,dtype="f4").reshape(12,3)%7
    pairs=np.array([(0,6,3,3,.5),(0,9,3,3,.5),(3,6,3,3,.4),(3,9,3,3,.4)],PAIR)
    panels=dict(q_coords=x[:6],q_off=np.array([0,3,6]),q_rows=np.array([12,8]),
                tpl_coords=x[6:],tpl_off=np.array([0,3,6]),tpl_rows=np.array([3,5]),
                q_scales=np.array([.5,.4],"f4"))
    small=prepare_panel(panels)
    assert np.array_equal(small.pairs,pairs)
    assert small.q_rows==(12,8) and small.tpl_rows==(3,5)
    with GeometryEngine(backend) as g:
        def bad(label,**overrides):
            z=dict(bank=x,pairs=pairs,nq=2)
            z.update(overrides)
            reject(label,ValueError,lambda:g.search_copy(z))
        nan=x.copy()
        nan[3,1]=np.nan
        bad("nan_coordinates",bank=nan)
        bad("wrong_dtype",bank=x.astype("d"))
        bad("wrong_dimensions",bank=x.ravel())
        bad("no_pairs",pairs=pairs[:0])
        bad("ragged_count",pairs=pairs[:3])
        bad("zero_query_count",nq=0)
        bad("wrong_mode_in_batch",mode=1)
        bad("wrong_row_count",tpl_rows=[1])
        bad("duplicate_rows",q_rows=[1,1])
        for key,value,label in [
            ("q",-1,"negative_index"),("t",2**31-1,"offset_wrap"),("n",2,"short"),
            ("n",8193,"too_long"),("m",769,"too_wide"),("q",2,"mixed_query"),
            ("t",7,"irregular_templates"),("scale",0,"zero_scale"),("scale",np.inf,"infinite"),
            ("scale",np.nan,"nan_scale"),("scale",.25,"mixed_scale")]:
            p=pairs.copy()
            p[key][0]=value
            bad(label,pairs=p)
        for key,value in [("q_off",[0,4,6]),("tpl_off",[1,3,6]),("tpl_off",[0,6,3]),
                          ("q_scales",np.array([1.],"f4")),("tpl_rows",[-1,8])]:
            reject("panel_"+key,ValueError,lambda:g.search_copy(dict(panels,**{key:value})))
        reject("incomplete_panel",ValueError,lambda:g.search_copy({"q_coords":x}))
        with g.search_borrowed(small,audit=True) as a:
            gen=a.generation
            old_paths=a.paths
            old_slice=a["result"]["tm"][:,0]
            assert not a.result.flags.writeable and a.history.shape==(12,12)
            assert len(a.order)==2 and a.order.shape==(2,2)
            assert a.result.dtype.itemsize==280 and a.paths.nbytes==48
            snapshot=np.asarray(a.paths)
            assert snapshot.flags.owndata and not snapshot.flags.writeable
            assert a.paths.sha256()==digest(snapshot)
            assert a.provenance["q_rows"]==(12,8)
            reject("read_only",ValueError,lambda:a.paths.__setitem__(0,1))
            reject("copy_blocked",GeometryLeaseError,lambda:g.search_copy(small))
            reject("reuse_blocked",GeometryLeaseError,lambda:g.search_borrowed(small).__enter__())
            reject("growth_blocked",GeometryLeaseError,lambda:g.grow(batch))
            reject("close_blocked",GeometryLeaseError,g.close)
            if backend=="cpu4":
                thread=threading.Thread(target=lambda:reject("other_thread",GeometryLeaseError,lambda:a.order[0]))
                thread.start()
                thread.join()
                assert "other_thread" in tests
            cloned=a.copy()
        reject("expired_view",GeometryLeaseError,lambda:a.paths)
        reject("expired_slice",GeometryLeaseError,lambda:old_slice[0])
        reject("expired_array",GeometryLeaseError,lambda:np.asarray(old_paths))
        y=g.search_copy(small)
        for k in ("result","paths","cuts","best_tm","order"):
            assert digest(y[k])==digest(cloned[k]) and y[k].flags.owndata
        y["paths"][:]=-9
        with g.search_borrowed(small) as b:
            assert b.generation>gen
            assert digest(snapshot)==b.paths.sha256()==digest(cloned["paths"])
            reject("expired_after_reuse",GeometryLeaseError,lambda:len(a))
        try:
            with g.search_borrowed(small) as r:raise LookupError("client interrupted")
        except LookupError:pass
        g.grow(small)
        h=resources()
        if backend=="cpu4":no_cuda()
    reject("closed_search",GeometryLeaseError,lambda:g.search_copy(small))
    g.close()
    if backend=="cpu4":no_cuda()
    save("checks_"+backend+".json",dict(rejected=tests,backend=backend,import_clean=True,
         no_cuda_on_cpu=backend=="cpu4",owned_copy=True,pass_all=True,**h))
    print(backend,len(tests),h,"PASS")

if __name__=="__main__":check(sys.argv[1])
