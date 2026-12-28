"""Phase 4B exact cmscan sharding. The planner only sees lengths and original positions."""
from __future__ import annotations
from collections import defaultdict
from pathlib import Path
import os
import re
import subprocess
import time

from . import _infernal

DEFAULT_SCHEDULE = "dynamic"

def default_schedule(workers):
    # A single worker cannot benefit from work stealing.
    return DEFAULT_SCHEDULE if workers==4 else "static"

def plan(lengths):
    """Return zero-based record-index batches. No training data or timings."""
    if not lengths or any(type(v) is not int or v<=0 for v in lengths):
        raise ValueError("non-empty lengths required")
    order=sorted(range(len(lengths)),key=lambda i:(-lengths[i],i))
    long=[i for i in order if lengths[i]>=100]
    short=[i for i in order if lengths[i]<100]
    chunks=[(i,) for i in long[:4]+long[4:][::-1]]
    chunks.extend(tuple(short[i:i+8]) for i in range(0,len(short),8))
    if sorted(i for chunk in chunks for i in chunk)!=list(range(len(lengths))):
        raise RuntimeError("invalid query partition")
    return chunks

def _validate(log_path,keys):
    log=log_path.read_bytes()
    if not log.rstrip().endswith(b'[ok]'):
        raise RuntimeError(f"missing [ok] marker in {log_path}")
    reported=[k.decode('ascii') for k in re.findall(rb'^Query:\s+(\S+)',log,re.M)]
    if reported!=keys:
        raise RuntimeError(f"incomplete or reordered records from {log_path}")

def _run(tasks,slots):
    """One supervisor, at most four single-threaded child processes. No retries on failure."""
    if slots not in (1,4):raise ValueError("expected one or four slots")
    todo=iter(tasks)
    active={}
    rows=[]
    peak=0
    epoch=time.perf_counter()
    exhausted=False
    try:
        while active or not exhausted:
            while not exhausted and len(active)<slots:
                item=next(todo,None)
                if item is None:
                    exhausted=True
                    break
                label,argv,target,keys=item
                args=list(map(str,argv))
                with target.open('xb') as out,Path(str(target)+'.err').open('xb') as err:
                    t=time.perf_counter()
                    p=subprocess.Popen(args,stdout=out,stderr=err,env=dict(os.environ,INFERNAL_NCPU='1'))
                active[p]=(target,dict(label=label,pid=p.pid,cmd=args,keys=keys,start_s=t-epoch,
                                    threads=1,max_rss_kib=0))
            peak=max(peak,len(active))
            completed=False
            for p,(target,row) in list(active.items()):
                try:
                    status=Path(f'/proc/{p.pid}/status').read_text()
                    nt=int(status.split("Threads:")[1].split()[0])
                    row['threads']=max(row['threads'],nt)
                    if nt>1:raise RuntimeError("cmscan child is not single-threaded")
                    if "VmHWM:" in status:
                        row["max_rss_kib"]=max(row["max_rss_kib"],int(status.split("VmHWM:")[1].split()[0]))
                except (FileNotFoundError,ProcessLookupError):
                    pass
                rc=p.poll()
                if rc is None:continue
                completed=True
                end=time.perf_counter()-epoch
                row.update(returncode=rc,end_s=end,seconds=end-row['start_s'])
                del active[p]
                if rc:raise RuntimeError(f"failed {row['label']} exit={rc} {target}.err")
                _validate(target,row['keys'])
                rows.append(row)
            if active and not completed:
                time.sleep(.002)
    finally:
        for child in active:
            if child.poll() is None:child.terminate()
        for child in active:
            try:child.wait(timeout=2.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return dict(wall_s=time.perf_counter()-epoch,peak_children_threads=peak,log=rows)

def scan(assets,out,fasta,seqs,n,cpu,schedule=None):
    """Static uses the frozen implementation. Only dynamic changes the scan batches."""
    schedule=default_schedule(n) if schedule is None else schedule
    if cpu!=0:raise ValueError("--cpu 0 required")
    if schedule=="static":
        return _infernal.scan(assets,out,fasta,seqs,n,cpu)
    if schedule!="dynamic":raise ValueError("unknown Rfam schedule")
    entries=list(seqs.items())
    batches=plan([len(seq) for _,seq in entries])
    todo=[]
    for i,indices in enumerate(batches):
        subset=[entries[j] for j in indices]
        path=out/f'batch{i}.fa'
        _infernal.make_fa(path,subset)
        args=[assets.RB/'cmscan','--cpu','0','--noali','--rfam','--cut_ga','--toponly',
              '--tblout',out/f'scan{i}.tbl',assets.M/'rfam/Rfam.cm',path]
        todo.append((f'scan{i}',args,out/f'scan{i}.log',[key for key,_ in subset]))
    stats=_run(todo,n)
    if len(stats['log'])!=len(batches):raise RuntimeError("incomplete scan")
    groups=defaultdict(list)
    for label,_,log,keys in todo:
        for line in log.with_suffix('.tbl').read_text().splitlines():
            if not line or line.startswith('#'):continue
            v=line.split()[:17]
            if len(v)!=17 or v[16]!='!' or v[9]!='+' or v[2] not in keys:
                raise ValueError(f"unexpected hit in {label}")
            groups[v[2]].append(v)
    return [v for key in seqs for v in groups[key]],stats

