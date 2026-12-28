"""Portable M2 v1 delivery with per-member verification and complete producer receipts."""
from mcommon import *
import gzip,tarfile,io,subprocess
active()
man=load('m2_manifest.json')
assert digest('m2_manifest.json')==load('READER_QC.json')['manifest_sha256']==load('BUILD_QC.json')['manifest_sha256']
assert load('TIER_QC.json')['result']=='PASS'and load('REFIT_QC.json')['PDB_overlap']==0
assert load('logs/source_check_run.json')['rc']==0
files=man['artifact_sha256'].copy()
for q in man['entries']:
 for p,h in [('npz_relpath','npz_sha256'),('eligibility_ledger','ledger_sha256'),('evidence_relpath','evidence_sha256')]:
  assert q[p]not in files;files[q[p]]=q[h]
for name in ['m2_manifest.json','BUILD_QC.json','REFIT_QC.json','READER_QC.json','TIER_QC.json','STEP1_BUILD_SUMMARY.md','STEP1_COUNTS.json','reranker_refit/REFIT_REPORT.md']:
 files[name]=digest(name)
def listing(d):
 return ''.join(d[p]+'  '+p+'\n'for p in sorted(d))
Path('M2_RUNTIME.sha256').write_text(listing(files))
files['M2_RUNTIME.sha256']=digest('M2_RUNTIME.sha256')
tar=Path('M2_STEP1_m2_v1.tar.gz')
with open(tar,'wb')as f,gzip.GzipFile(filename='',mode='wb',fileobj=f,mtime=0,compresslevel=3)as gz,tarfile.open(fileobj=gz,mode='w|',format=tarfile.PAX_FORMAT)as out:
 for fn in sorted(files):
  p=Path(fn)
  assert p.resolve()==Path.cwd()/p and not p.is_absolute()and '..'not in p.parts
  b=p.read_bytes()
  assert hashlib.sha256(b).hexdigest()==files[fn],fn
  t=tarfile.TarInfo(fn);t.size=len(b);t.mode=0o644;t.mtime=0
  out.addfile(t,io.BytesIO(b))
print('portable',len(files),tar.stat().st_size,digest(tar),now())
seen=set()
with tarfile.open(tar,'r|gz')as archive:
 for t in archive:
  assert t.isfile()and t.name in files and t.name not in seen
  assert hashlib.sha256(archive.extractfile(t).read()).hexdigest()==files[t.name],t.name
  seen.add(t.name)
assert seen==files.keys()
save('PORTABLE_QC.json',dict(n_files=len(seen),tar=str(tar),verified_bytes=tar.stat().st_size,tar_sha256=digest(tar),runtime_sha256=digest('M2_RUNTIME.sha256'),manifest_sha256=digest('m2_manifest.json'),all_member_digests_verified=True))
print('archive verified',now())
skip={'logs/heart.log','logs/progress.txt','logs/END','logs/release.log','logs/release_run.json','SHA256SUMS'}
full={}
for p in sorted(Path('.').rglob('*')):
 if p.parts[0]in {'tmp','__pycache__'}or p.parts[0].startswith('.')or str(p)in skip:continue
 if p.is_dir():continue
 assert p.is_file()and not p.is_symlink(),p
 full[str(p)]=digest(p)
assert all(full[p]==h for p,h in files.items())
Path('SHA256SUMS').write_text(listing(full))
subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'],check=True)
print('all',len(full),digest('SHA256SUMS'),now())
