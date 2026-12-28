"""Verify clean, installed defaults and explicit opt-out with no live GPU imports."""
from windows import *
from pack_audit import rows
import ultra_rtbm
from ultra_rtbm import RTBMEngine
from ultra_rtbm.pack_opt_adapter import PackAdapter,parse,PARTS
from ultra_rtbm.rfam_dynamic_adapter import default_schedule
from ultra_rtbm.search import array_summary
from ultra_rtbm.assets import signature

install=W/'offline/release'
assert Path(ultra_rtbm.__file__).parent==install/'ultra_rtbm'
p1=P/'phase1_exec/track1_cpu_exact'
defaults=read('defaults.json')
def byte_check(root,n,ref,subset=None):
    base=p1/'runs'/str(n)/ref
    if not subset:subset={p.name for p in base.iterdir() if p.suffix in ('.json','.npz')}
    files={p.name for p in root.iterdir() if p.name!='run_manifest.json'}
    assert files==subset,(len(files),len(subset),list(files^subset)[:4])
    for f in files:
        assert (base/f).read_bytes()==(root/f).read_bytes(),f
    return len(files)
def cli(base,n,args):
    dest=W/'release_checks'/base
    job=[install/'bin/ultra-tbm',*args,'--workers',str(n),'--out-dir',dest]
    subprocess.run(job,cwd=W/'offline/empty',env=dict(os.environ,PYTHONPATH=str(install)),check=True)
    file,=dest.glob('*/run_manifest.json')
    return file.parent,read(file)
def panel(k,n):
    root,m=cli(f'{k}-default-{n}',n,['rfam','--panel',k])
    sch=defaults[f'rfam_{n}w']
    assert m['schedule']==sch==default_schedule(n)
    assert m['stats']['batches']==((69 if k=='dev240' else 22) if sch=='dynamic' else n)
    assert m['outputs']==read("rfam_metrics.json")[k]['hashes']
    ref=next(W/x['run'] for x in rows('rfam_runs.jsonl') if x['panel']==k and x['arm']=='static')
    for f in m['outputs']:
        assert (ref/f).read_bytes()==(root/f).read_bytes()
    return dict(panel=k,n=n,run=m['run_id'],schedule=sch,outputs_equal=4,empty=m['stats']['empty'])
def cpu(n):
    full,m=cli('full-default-'+str(n),n,['search','--contract','full_evidence'])
    assert m['pack_options']==list(parse(defaults['pack_cpu_exact']))
    assert m['cache_source']=='accepted_default'
    assert byte_check(full,n,'A')==180
    with RTBMEngine(workers=n,out_dir=W/'release_checks'/f'std-default-{n}') as e:
        std=e.search_std(export=True)
        assert std.manifest['pack_options']==[] and len(std.arrays)==60
        assert byte_check(std.directory,n,'S')==60
        for k,v in std.arrays.items():
            assert len(v)==9 and signature(array_summary(v))==std.manifest['outputs'][k]
    return dict(n=n,full=m['run_id'],std=std.run_id,pack=m['pack_options'],files_equal=240)
def controls():
    d=read('source_identity.json')['candidate']
    assert d=={p.name:digest(p) for p in (install/'ultra_rtbm').glob('*.py')}
    for path in (W/'rfam_dynamic_adapter.py',W/'pack_opt_adapter.py'):
        assert d[path.name]==digest(path)
    assert (default_schedule(1),default_schedule(4))==(defaults['rfam_1w'],defaults['rfam_4w'])
    assert parse(None)==parse(defaults['pack_cpu_exact'])
    q=read(P/'phase1_exec/audit/frozen_inputs/dev60_manifest.json')['queries'][0]
    files={str(q['row'])+e for e in ('.npz','.evidence.npz','.json')}
    for k,args in [('off',[]),('all',['--no-reuse-q']),('uid,features',[])]:
        root,m=cli('flag-'+k,1,['search','--contract','full_evidence','--key',q['key'],'--pack',k,*args])
        assert m['pack_options']==list(parse(k))
        assert byte_check(root,1,'A',files)==3
    with RTBMEngine(workers=1,pack_options='all',out_dir=W/'release_checks') as e:
        a=e._prepare("cpu-exact").packer
        try:
            with a.query(('uid','uid')):raise AssertionError("duplicate option accepted")
        except ValueError:
            assert not a.active
    sample,=(W/'smoke').iterdir()
    assert byte_check(sample,1,'A',set(read(sample/'run_manifest.json')['outputs']))==6
    for word in ['libtorch','libcuda.so','libcudart','librigid_gpu.so']:
        assert word not in Path('/proc/self/maps').read_text()
    assert not set(sys.modules)&{'torch','cupy','pycuda'}
    return dict(flags=['off','all with no-reuse-q','uid,features'],duplicate_rejected=True,
                cpu_only=True,source_files_exact=len(d),smoke_files=6)
if __name__=='__main__':
    results=dict(cpu=[],rfam=[])
    with locked('release-controls'):results['controls']=controls()
    for n in (4,1):
        with locked(f'release-full-std-{n}'):results['cpu'].append(cpu(n))
    for k,n in [('dev60',4),('dev240',4),('dev60',1)]:
        with locked(f'release-rfam-{k}-{n}'):results['rfam'].append(panel(k,n))
    save('release_checks.json',results)
    print(results)
