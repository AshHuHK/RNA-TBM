"""Paired end-to-end calls. No instrumentation of inner functions or answer reuse."""
from windows import *
from contextlib import ExitStack

def trial():
    # Explicitly check the installed package location. No import from the source tree.
    import ultra_rtbm as pkg
    from ultra_rtbm.search import Dispatch
    from ultra_rtbm.pack_opt_adapter import PARTS
    kind,w,option,position,stamp,installation=sys.argv[1:]
    assert Path(pkg.__file__).resolve().parent==Path(installation)/"ultra_rtbm"
    w=int(w)
    choices=['off','all'] if kind=='warm' else [option]
    group='S' if kind=='std' else 'A'
    with ExitStack() as stack:
        engines=[stack.enter_context(pkg.RTBMEngine(workers=w,out_dir=W/'pack_runs',
                 pack_options=None if name=='default' else name)) for name in choices]
        if kind=='warm':
            sessions=[e._prepare('cpu-exact') for e in engines]
            d=Dispatch(w,sessions)
            for i,e in enumerate(engines):
                e._slot=i
                e._dispatch=d
        for rep in (range(-1,5) if kind=='warm' else [0]):
            for pos,index in enumerate(([1,0] if rep in [1,3] else [0,1]) if kind=='warm' else [0]):
                e=engines[index]
                arm=choices[index]
                phase='warmup' if rep<0 else kind
                begin=utc()
                t=time.perf_counter()
                res=e.search_std(export=True) if group=='S' else e.search_full()
                stop=time.perf_counter()
                m=res.manifest
                cache=Path(m['cache_dir'])
                assert m['cache_source']=='accepted_default' and cache==Path(mf['reference_baselines']['default_mmap_dev'])
                assert m['workers']==w and m['resolved_backend']=='cpu-exact'
                assert len(res.records)==len(m['query_keys'])==60
                assert sum(m['rss_peak_kib'])<64*1024**2
                assert all(k not in Path('/proc/self/maps').read_text() for k in ('libcuda.so','libcudart','libtorch','librigid_gpu.so'))
                assert m['pack_options']==(list(PARTS) if arm=='all' else [])
                if group=='A':
                    assert sum(v['n_nom'] for v in res.records)==1218
                    if arm=='all':
                        assert sum(v['uid_misses'] for v in res.records)==19728
                        assert sum(v['uid_hits'] for v in res.records)==1218
                files={p.name for p in res.directory.iterdir() if p.name!='run_manifest.json'}
                assert len(files)==(180 if group=='A' else 60)
                row=dict(run=m['run_id'],workers=w,arm=arm,phase=phase,rep=rep,ref=group,
                    pos=pos if kind=='warm' else int(position),utc=begin,batch_s=stop-t,
                    wall_s=stop-(t if kind=='warm' else float(stamp)),inner_s=m['worker_s'],
                    query_pack_s=sum(v.get('pack_s',0.) for v in res.records),
                    cache=m['cache_source'],rss_peak_sum_kib=sum(m['rss_peak_kib']),queries=res.records)
                append("pack_trials.jsonl",row)
                print(utc(),w,arm,phase,rep,pos,round(row['wall_s'],4),round(row['query_pack_s'],4),flush=True)
                del res
def invoke(tag,n,arm,pos):
    site=W/'offline/measured'
    args=[sys.executable,'-B',str(W/'pack_trials.py'),tag,str(n),arm,str(pos)]
    environment=dict(os.environ,PYTHONPATH=str(site))
    subprocess.run(args+[str(time.perf_counter()),str(site)],env=environment,cwd=W/'offline/empty',check=True)
def main():
    for n in [4,1]:
        with locked('pack-cold-w'+str(n)):
            for pos,arm in enumerate((['off','all'] if n==4 else ['all','off'])):invoke('cold',n,arm,pos)
        with locked('pack-warm-w'+str(n)):
            invoke('warm',n,'both',0)
        with locked('std-w'+str(n)):
            invoke('std',n,'default',0)
if __name__=='__main__':
    if len(sys.argv)>1:trial()
    else:main()
