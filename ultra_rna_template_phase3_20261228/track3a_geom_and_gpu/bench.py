"""AB/BA hot-batch tests. One fresh, prewarmed engine per side to keep <=6 threads."""
import os,sys,json,subprocess,time
from locked import now,verify_lock,HERE
from checks import MF,PANEL,GeometryEngine,prepare_panel,resources,no_cuda,digest
clock=time.perf_counter_ns
protocol=MF['fixed_search3d_protocol']
pat=protocol['order_pattern'].split(',')
ref=json.loads((HERE/'geom_parity.json').read_text())
assert ref["verdict"]=="PASS"
assert pat==['AB','BA']*3 and protocol['n_warmup']==1 and protocol['n_paired_reps']==6

def call(g,b,rep,phase,key=-1):
    utc=now()
    start=clock()
    if phase=='copy':
        d=g.search_copy(b)
        elapsed=clock()-start
        end=now()
        times=d.pop('timings_ms')
        generation=d.pop('provenance')['generation']
        sha={k:digest(x)for k,x in d.items()}
    else:
        with g.search_borrowed(b)as v:
            elapsed=clock()-start
            end=now()
            times=dict(v.timings_ms)
            generation=v.generation
            sha={k:v[k].sha256() for k in v}
    if key==-1:assert sha==ref['sha']
    if g.backend=='cuda':
        assert g.last_stats['device']<16*2**30 and g.last_stats['fallbacks']==0
        if phase!='warmup':assert g.last_stats['grows']==0
    else:no_cuda()
    return dict(backend=g.backend,rep=rep,phase=phase,key_index=key,
        q_rows=b.q_rows,dp_cells=b.cells*12,pairs=len(b.pairs),input_sha256=b.input_sha256,
        pid=os.getpid(),start=utc,end=end,wall_ms=elapsed/1e6,init_ms=g.init_ms,
        times=times,sha=sha,stats=dict(g.last_stats),generation=generation,**resources())

def worker(backend,rep):
    b=prepare_panel(PANEL)
    assert b.source_sha256==MF['pinned_artifacts']['phase1/frozen_inputs/mode2_panel_12x8199.npz']['sha256']
    with GeometryEngine(backend)as g:
        assert g.backend==backend
        records=[call(g,b,rep,'warmup')]
        if rep>=0:
            records.append(call(g,b,rep,'borrowed'))
        else:
            singles=[b.single(k)for k in range(b.nq)]
            for i in range(6 if backend=='cuda' else 1):
                if backend=='cuda':records.append(call(g,b,i,'copy'))
                records.extend(call(g,s,i,'single',k)for k,s in enumerate(singles))
    if backend=='cpu4':no_cuda()
    for r in records:print(json.dumps(r,allow_nan=False))

def run(fd,backend,i,f):
    p=subprocess.run([sys.executable,'-Bu',__file__,backend,str(i)],
        pass_fds=(fd,),capture_output=True,text=True)
    if p.stderr:print(p.stderr,flush=True)
    p.check_returncode()
    rows=[json.loads(s) for s in p.stdout.splitlines()]
    for r in rows:print(json.dumps(r,sort_keys=True,allow_nan=False),file=f)
    f.flush()
    os.fsync(f.fileno())
    print(now(),i,backend,[(r['phase'],round(r['wall_ms'],3))for r in rows if r['phase']!='single'],flush=True)
    return rows

def main():
    fd=verify_lock()
    if sys.argv[1]=='paired':
        with open('paired.jsonl','x')as f:
            for i,order in enumerate(pat):
                for side in order:
                    rows=run(fd,{'A':'cpu4','B':'cuda'}[side],i,f)
                    assert [r['phase']for r in rows]==['warmup','borrowed']
    elif sys.argv[1]=='extra':
        with open('extra.jsonl','x')as f:
            cpu=run(fd,'cpu4',-1,f)
            gpu=run(fd,'cuda',-1,f)
        refs={r['key_index']:r['sha']for r in cpu if r['phase']=='single'}
        assert len(refs)==12
        assert all(r['sha']==refs[r['key_index']] for r in gpu if r['phase']=='single')
        assert len(cpu)==13 and len(gpu)==79
    else:worker(sys.argv[1],int(sys.argv[2]))
if __name__=='__main__':main()
