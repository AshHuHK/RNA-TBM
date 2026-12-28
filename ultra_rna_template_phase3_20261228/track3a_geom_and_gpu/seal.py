"""Seal the immutable payload and add the final lock log after closing its record."""
import os,sys,json,subprocess,time,fcntl
from pathlib import Path
from locked import HERE,LOCK,verify_lock,now
from report_track3a import audit_locks,read

def files():
    return sorted(str(x.relative_to(HERE)) for x in HERE.rglob("*")
                  if x.is_file() and x.name!="SHA256SUMS")

def calc(args):
    p=subprocess.run(["sha256sum",*args],text=True,stdout=subprocess.PIPE,check=True)
    return p.stdout

def main():
    assert HERE==Path.cwd() and not (HERE/"SHA256SUMS").exists()
    assert os.environ["CUDA_VISIBLE_DEVICES"]=="0"
    with LOCK.open("rb")as lock:
        print("Queued",now(),flush=True)
        fcntl.flock(lock,fcntl.LOCK_EX)
        os.environ['TRACK3A_LOCK_FD']=str(lock.fileno())
        fd=verify_lock()
        t=time.perf_counter()
        row=dict(name="seal",start=now(),pid=os.getpid(),cpu=sorted(os.sched_getaffinity(0)),gpu=0,
            command=[sys.executable,"-B","seal.py"],lock=str(LOCK),inode=os.fstat(fd).st_ino,
            cuda_visible_devices="0",status="FAILED",exit_code=1)
        ledger='locks_track3a.jsonl'
        try:
            _,info=audit_locks()
            assert not info["overlaps"]
            assert read("parity_track3a.json")["track3a_p0"]=="PASS"
            if Path("initial").exists():
                assert read('geom_parity.json')==read('initial/geom_parity.json')
            assert Path('TRACK3A_SUMMARY.md').is_file() and Path('REPRODUCE.md').is_file()
            assert calc(["geom3d_adapter.py"]).split()[0]==read("parity_track3a.json")["adapter_sha256"]
            names=files()
            assert ledger in names
            assert not any(k.startswith('tmp/') and k!='tmp/pulse'for k in names)
            names.remove(ledger)
            payload=calc(names)
            with subprocess.Popen(["sha256sum","--quiet","-c","-"],stdin=subprocess.PIPE,
                                  text=True,pass_fds=(fd,))as p:
                row["child_pid"]=p.pid
                p.communicate(payload)
                assert p.returncode==0
            row.update(status="OK",exit_code=0)
        finally:
            row.update(end=now(),duration_s=time.perf_counter()-t)
            with open(ledger,"a") as f:
                print(json.dumps(row,sort_keys=True),file=f,flush=True)
                os.fsync(f.fileno())
        # Only ledger and its own digest remain open at the end of the measured phase.
        listing=payload+calc([ledger])
        assert sorted(s.split('  ',1)[1]for s in listing.splitlines())==files()
        with open("SHA256SUMS","x")as f:
            f.write(listing)
            f.flush()
            os.fsync(f.fileno())
        subprocess.run(["sha256sum","--quiet","-c","SHA256SUMS"],check=True,pass_fds=(fd,))
        _,info=audit_locks()
        assert not info["overlaps"]
        print("sealed",len(listing.splitlines()),"files",info,flush=True)
        print(calc(["SHA256SUMS","TRACK3A_SUMMARY.md","parity_track3a.json","geom3d_adapter.py",
                    "REPRODUCE.md",ledger,"paired.jsonl","extra.jsonl","cold_cli.jsonl","single_validation.json"]))
if __name__=="__main__":main()
