"""No lock access. Check launcher aggregation with artificial counters only."""
import ast,tempfile
from pathlib import Path
import launch
from common import *
def main():
    sources=sorted(Path('.').glob('*.py'))
    for p in sources:compile(ast.parse(p.read_text()),str(p),'exec')
    jobs=list(launch.jobs())
    allowed={k:set(a for p,a,w,t in jobs if p==k)for k in ['post22','val39_cut2021','val39_prior']}
    require(allowed['post22']==set(['G0','G1','R2','R1','R3']) and all(allowed[k]=={'G0','G1','R2','R1'}for k in allowed if k!='post22'),'arms')
    require(len(jobs)==len(set(jobs))==104,'jobs')
    tests=0
    with tempfile.TemporaryDirectory(dir='tmp')as work:
        d=Path(work);times=d/'timings.jsonl'
        records=[]
        for p,a,w,k in jobs:
            for s in (['warmup']+['warm']*3 if k=='warm'else ['cold']):
                records.append(dict(panel=p,arm=a,workers=w,stage=s,legacy_calls={'file':0},semantic_sha256=p+a,
                  **{name:1.0 for name in ('wall_s','batch_s','matcher_s','native_s','matching_process_s','sequence_s','rerank_rebuild_s','write_sync_s')}))
        def fixture(rows):times.write_text(''.join(json.dumps(r)+'\n'for r in rows))
        fixture(records);launch.audit(d)
        require(json.loads((d/'audit.jsonl').read_bytes())['n_observations']==182,'measurements')
        for bad in [records[1:],[dict(records[0],semantic_sha256='different')]+records[1:],[dict(records[0],legacy_calls={'file':1})]+records[1:],[dict(records[0],stage='warm')]+records[1:]]:
            fixture(bad)
            try:launch.audit(d)
            except RuntimeError:tests+=1
            else:raise RuntimeError('audit accepted bad observation')
    export('plan_checks.json',dict(status='PASS',python_sources=[p.name for p in sources],panels={k:sorted(x)for k,x in allowed.items()},
        jobs=104,measurements_including_warmups=182,synthetic_negative_checks=tests,formal_runs=0,lock_accesses=0))
if __name__=='__main__':main()
