"""Standalone adapter CLI for timing process startup through atomic publication.

The integrated ultra-tbm entry point is a separate packaging deliverable.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
import uuid

import numpy as np
from geom3d_adapter import GeometryEngine

def sha_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for block in iter(lambda:f.read(1048576),b""):
            h.update(block)
    return h.hexdigest()

def run(argv=None):
    p=argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("panel",type=Path)
    p.add_argument("--backend",choices=("auto","cpu4","cuda"),default="auto")
    p.add_argument("--mode",choices=("deterministic",),default="deterministic")
    p.add_argument("--lib-dir",type=Path)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args(argv)
    if a.out.exists():p.error("output directory already exists")
    if not a.out.parent.is_dir():p.error("output parent must exist")
    run_id=uuid.uuid4().hex
    with GeometryEngine(a.backend,lib_dir=a.lib_dir,mode=a.mode) as g:
        d=g.search_copy(a.panel)
        provenance=d.pop("provenance")
        timing=d.pop("timings_ms")
        timing["init_ms"]=g.init_ms
        stats=dict(g.last_stats)
    if a.backend=="cpu4":
        assert "torch" not in sys.modules and all(x not in Path("/proc/self/maps").read_text()
               for x in ("libcuda.so","libcudart","librigid_gpu.so"))
    if set(d)!={"result","cuts","paths","order","best_tm"}:
        raise ValueError("missing GeometryV1 arrays")
    start=perf_counter_ns()
    with tempfile.TemporaryDirectory(prefix=".geometry-",dir=a.out.parent) as tmp:
        folder=Path(tmp)
        output=folder/"geometry.npz"
        with output.open("xb") as out:
            np.savez(out,**d)
            out.flush()
            os.fsync(out.fileno())
        sha=sha_file(output)
        hashes={k:hashlib.sha256(memoryview(x).cast("B")).hexdigest() for k,x in d.items()}
        timing["write_and_hash_ms"]=(perf_counter_ns()-start)*1e-6
        manifest=dict(run_id=run_id,provenance=provenance,timings_ms=timing,
                      version="GeometryV1",arrays_sha256=hashes,output_sha256=sha,stats=stats,
                      rss_kib=int(__import__("resource").getrusage(0).ru_maxrss),
                      threads=len(os.listdir("/proc/self/task")))
        with (folder/"run_manifest.json").open("x") as f:
            json.dump(manifest,f,allow_nan=False,indent=2,sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        if a.out.exists():raise FileExistsError(a.out)
        os.rename(folder,a.out)
    print(json.dumps(dict(run_id=run_id,path=str(a.out),sha256=sha)))

if __name__=="__main__":run()
