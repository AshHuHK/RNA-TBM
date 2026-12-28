"""Node-local Python and PyTorch libraries only. No model, feature, or trajectory in this cache."""
from cache_utils import *
import tempfile,shutil
guard()
assert active()
src=Path(os.environ['GPY']).resolve().parents[1];site=src/'lib/python3.12/site-packages'
assert src.name=='protenix'
prefix='m2_codex2_py_'
reg=Path('tmp/local_dir')
if '--clean'in sys.argv:
 if reg.exists():
  d=Path(reg.read_text().strip())
  assert d.parent==Path('/tmp') and d.name.startswith(prefix) and d.is_dir() and not d.is_symlink()
  assert (d/'owner').read_text()==str(H)
  shutil.rmtree(d);reg.unlink();log('local runtime removed')
 sys.exit(0)
assert not reg.exists()
d=Path(tempfile.mkdtemp(prefix=prefix,dir='/tmp'))
reg.write_text(str(d));(d/'owner').write_text(str(H))
files={}
def cache(srcpath,target):
 assert srcpath.is_file() and srcpath.resolve().is_relative_to(src) and target.is_relative_to(d)
 target.parent.mkdir(exist_ok=True,parents=True);h=hashlib.sha256()
 with srcpath.open('rb')as a,target.open('xb')as b:
  for chunk in iter(lambda:a.read(2**20),b''):h.update(chunk);b.write(chunk)
 target.chmod(0o500)
 assert h.hexdigest()==sha(target)
 files[str(srcpath)]={'sha256':h.hexdigest(),'size':target.stat().st_size,'local':str(target.relative_to(d))}
 if target.stat().st_size>10000000:log('verified',target.name,target.stat().st_size)
cache(Path(os.environ['GPY']).resolve(),d/'bin/python')
(d/'torch/lib').mkdir(parents=True)
for p in sorted((site/'torch').iterdir()):
 t=d/'torch'/p.name
 if p.name in ('lib','__pycache__'):continue
 if p.name=='__init__.py'or(p.name.startswith('_C.') and p.name.endswith('.so')):cache(p,t)
 else:t.symlink_to(p)
for p in sorted((site/'torch/lib').glob('*.so*')):cache(p,d/p.relative_to(site))
for package in (site/'nvidia').iterdir():
 libs=package/'lib'
 if not libs.is_dir():continue
 dst=d/'nvidia'/package.name/'lib';dst.parent.mkdir(exist_ok=True,parents=True)
 if package.name not in ('cublas','cuda_runtime','cuda_nvrtc'):dst.symlink_to(libs);continue
 dst.mkdir(exist_ok=True)
 for p in sorted(libs.glob('*.so*')):cache(p,d/p.relative_to(site))
if (site/'cusparselt').is_dir():(d/'cusparselt').symlink_to(site/'cusparselt')
dump('RUNTIME_CHECKS.json',dict(utc=now(),src=src,files=files,bytes=sum(x['size']for x in files.values())))
log('verified runtime',len(files),sum(x['size'] for x in files.values()))
