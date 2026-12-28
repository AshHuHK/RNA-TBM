"""Apply the measured gates to explicit defaults. No change to timed algorithm bodies."""
from windows import *
import shutil,difflib
pkg=W/'pkg/ultra_rtbm'
measured=W/'offline/measured/ultra_rtbm'
rfam=W/'offline/site/ultra_rtbm'

def decide():
    s=read(W/'rfam_metrics.json')
    p=read(W/'pack_metrics.json')
    assert read(W/'pack_parity.json')['bad']==0
    assert read(W/'adversarial.json')['count']==39 and read(W/'adversarial.json')['passed']
    log=(W/'logs/tests.log').read_text()
    assert 'Ran 31 tests' in log and '\nOK\n' in log and 'skipped=' not in log
    r_default='dynamic' if s['passed'] else 'static'
    p_default='all' if p['time_gate'] else 'off'
    for v in ['rfam_dynamic_adapter.py','rfam.py','_infernal.py']:
        assert digest(rfam/v)==digest(measured/v)
    # Start from the measured sources and modify only the default branch.
    for v in ['cache.py','geometry.py','native.py','reference.py','standard.py']:
        assert digest(pkg/v)==digest(measured/v)==digest(src/'ultra_rtbm'/v)
    def change(name,pairs):
        body=(measured/name).read_text()
        for old,new in pairs:
            assert body.count(old)==1,old
            body=body.replace(old,new)
        (pkg/name).write_text(body)
    change('rfam_dynamic_adapter.py',[
        ('DEFAULT_SCHEDULE = "static"   # Promote only if the audited release meets both panel gates.',
         f'''DEFAULT_SCHEDULE = "{r_default}"

def default_schedule(workers):
    # A single worker cannot benefit from work stealing.
    return DEFAULT_SCHEDULE if workers==4 else "static"'''),
        ('schedule=DEFAULT_SCHEDULE if schedule is None else schedule',
         'schedule=default_schedule(n) if schedule is None else schedule')])
    change('rfam.py',[('if schedule is None:schedule=scheduler.DEFAULT_SCHEDULE',
                       'if schedule is None:schedule=scheduler.default_schedule(workers)')])
    change('pack_opt_adapter.py',[
        ('Opt-in exact postprocessing','Configurable exact postprocessing'),
        ('DEFAULT_PACK="off"',f'DEFAULT_PACK="{p_default}"'),
        ('if not set(parts)<=set(PARTS):raise ValueError("unknown pack component")',
         'if len(set(parts))!=len(parts) or not set(parts)<=set(PARTS):raise ValueError("unknown or duplicate pack component")')])
    save('defaults.json',dict(rfam_4w=r_default,rfam_1w='static',pack_cpu_exact=p_default,
                              std_only='off',cpu_ref='off'))
    for name in ['rfam_dynamic_adapter.py','pack_opt_adapter.py']:
        shutil.copyfile(pkg/name,W/name)
    patch=''
    for name in ['api.py','assets.py','cli.py','rfam.py','search.py']:
        old=(src/'ultra_rtbm'/name).read_text().splitlines(True)
        new=(pkg/name).read_text().splitlines(True)
        patch+=''.join(difflib.unified_diff(old,new,fromfile='a/ultra_rtbm/'+name,tofile='b/ultra_rtbm/'+name))
    (W/'track4b_hooks.patch').write_text(patch)
    # Exercise the patch on a fresh copy in the private workspace.
    root=W/'offline/patch-test'
    shutil.copytree(src/'ultra_rtbm',root/'ultra_rtbm',ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    subprocess.run(['patch','--fuzz=0','-p1','-i',str(W/'track4b_hooks.patch')],cwd=root,check=True)
    for name in ['rfam_dynamic_adapter.py','pack_opt_adapter.py']:
        shutil.copyfile(W/name,root/'ultra_rtbm'/name)
    def sourcehash(d):
        return {v.name:digest(v) for v in d.glob('*.py')}
    assert sourcehash(root/'ultra_rtbm')==sourcehash(pkg)
    save('source_identity.json',{k:sourcehash(v)for k,v in [('phase3',src/'ultra_rtbm'),('rfam_measured',rfam),
                                                            ('pack_measured',measured),('candidate',pkg)]})
    print('Verified hook patch and independent modules',read('defaults.json'),flush=True)
if __name__=='__main__':
    with locked('promote-candidate'):decide()
