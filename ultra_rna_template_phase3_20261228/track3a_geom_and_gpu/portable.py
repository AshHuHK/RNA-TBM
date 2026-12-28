"""Isolate the adapter and CPU library from the source tree for an import/loader smoke test."""
from pathlib import Path
import importlib.util, json, os, shutil, sys, tempfile
from locked import HERE,verify_lock
from checks import BASE,resources,no_cuda,save
import numpy as np

def main():
    verify_lock()
    os.environ["CUDA_VISIBLE_DEVICES"]=""
    for name in ["ULTRA_RTBM_LIB_DIR","ULTRA_RTBM_GEOM_LIB_DIR"]:os.environ.pop(name,None)
    with tempfile.TemporaryDirectory(dir=HERE/"tmp",prefix="lib-")as tmp:
        root=Path(tmp)
        lib=root/"pkg"/"lib"
        lib.mkdir(parents=True)
        dep=root/"phase1_exec"/"audit"
        dep.mkdir(parents=True)
        module=Path(shutil.copyfile(HERE/"geom3d_adapter.py",lib.parent/"geom3d_adapter.py"))
        shutil.copyfile(BASE/"librigid_cpu.so",lib/"librigid_cpu.so")
        shutil.copyfile(HERE.parents[1]/"phase1_exec"/"audit"/"affine_ref.so",dep/"affine_ref.so")
        spec=importlib.util.spec_from_file_location("geom3d_standalone",module)
        m=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        no_cuda()
        assert not m.probe_cuda_available()[0]
        assert not (lib/"librigid_gpu.so").exists()
        x=np.arange(36,dtype="f4").reshape(12,3)%7
        pairs=np.array([(0,6,3,3,.5),(0,9,3,3,.5),(3,6,3,3,.4),(3,9,3,3,.4)],m.PAIR)
        b=m.GeometryBatch(x,pairs,2)
        digests=[]
        for backend,arg in [("cpu4",None),("auto",lib),("cpu4","env")]:
            if arg=="env":
                os.environ["ULTRA_RTBM_LIB_DIR"]=str(lib)
                arg=None
            with m.GeometryEngine(backend,lib_dir=arg) as g,g.search_borrowed(b)as v:
                assert g.backend=="cpu4" and (bool(g.fallback_reason)==(backend=="auto"))
                assert Path(v.provenance["library"])==lib/"librigid_cpu.so"
                digests.append({k:v[k].sha256()for k in v})
                no_cuda()
        assert digests[0]==digests[1]==digests[2]
        assert any(str(dep/"affine_ref.so") in s for s in Path('/proc/self/maps').read_text().splitlines())
        missing=root/"empty"
        missing.mkdir()
        for arg,exc in [(missing,FileNotFoundError),(missing,ValueError)]:
            if exc is ValueError:(missing/"librigid_cpu.so").write_bytes(b"intentionally invalid test fixture")
            try:m.GeometryEngine("cpu4",lib_dir=arg)
            except exc:pass
            else:raise AssertionError("library validation bypassed")
        no_cuda()
        save("cpu_loading.json",dict(no_cuda=True,missing_rejected=True,bad_sha_rejected=True,
            modes=["relative","explicit_with_auto","env"],verdict="PASS",hashes=digests[0],**resources()))
    print("isolated CPU loader checks passed",flush=True)

if __name__=="__main__":main()
