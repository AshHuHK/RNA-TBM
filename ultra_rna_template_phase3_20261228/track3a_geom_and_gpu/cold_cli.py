"""Time independent interpreter invocations, verify and retain their run manifests."""
import sys,os,json,subprocess,tempfile
from time import perf_counter_ns as ns
import numpy as np
from checks import HERE,PANEL,verify_lock,digest
from locked import now
from search3d_cli import sha_file
from pathlib import Path

def run(fd,backend,i,ref):
    with tempfile.TemporaryDirectory(prefix="cold-",dir=HERE/"tmp")as root:
        folder=Path(root)/"result"
        cmd=[sys.executable,"-B",str(HERE/"search3d_cli.py"),str(PANEL),
             "--backend",backend,"--out",str(folder)]
        utc=now()
        start=ns()
        p=subprocess.run(cmd,pass_fds=(fd,),capture_output=True,text=True)
        elapsed=(ns()-start)/1e6
        end=now()
        if p.stderr:print(p.stderr)
        p.check_returncode()
        out=json.loads(p.stdout)
        raw=(folder/"run_manifest.json").read_bytes()
        meta=json.loads(raw)
        output=folder/"geometry.npz"
        assert meta["run_id"]==out["run_id"] and out["path"]==str(folder)
        assert meta["output_sha256"]==out["sha256"]==sha_file(output)
        with np.load(output,allow_pickle=False)as data:
            assert {k:digest(data[k])for k in data.files}==ref==meta["arrays_sha256"]
        assert meta["provenance"]["backend"]==backend and meta["provenance"]["ownership"]=="owned"
        assert meta["threads"]<=6 and meta["rss_kib"]<64*1024**2
        assert meta["stats"].get("device",0)<16*2**30
        record=HERE/f"cold_{backend}_{i}.json"
        with record.open("xb")as f:f.write(raw)
        return dict(start=utc,end=end,backend=backend,rep=i,wall_ms=elapsed,
            command=cmd,manifest=record.name,manifest_sha256=sha_file(record),
            validated=True,bytes=output.stat().st_size,run_id=out["run_id"],sha256=out["sha256"],
            timings=meta["timings_ms"],threads=meta["threads"],rss_kib=meta["rss_kib"])

def main():
    fd=verify_lock()
    ref=json.loads((HERE/"geom_parity.json").read_text())["sha"]
    with open('cold_cli.jsonl','x')as f:
        for backend,n in [('cuda',3),('cpu4',1)]:
            for i in range(n):
                row=run(fd,backend,i,ref)
                print(json.dumps(row,sort_keys=True,allow_nan=False),file=f,flush=True)
                os.fsync(f.fileno())
                print(backend,i,row["wall_ms"],row["sha256"],flush=True)
if __name__=='__main__':main()
