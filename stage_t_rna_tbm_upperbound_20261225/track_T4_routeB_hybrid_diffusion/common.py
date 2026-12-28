import os,sys,hashlib,time,json,csv,datetime,io
from pathlib import Path
H=Path(__file__).resolve().parent
assert H==Path.cwd()==Path(os.environ['STAGE'])
base=Path(os.environ['SYNC']);root=base.parent;tbm=Path(os.environ['TBM']);corpus=tbm/'shared_corpus'
W15=Path(os.getenv('W15'));tsck=W15/'runs/sweetspot_B_temporal_14k/best_scratch.pt'
weight=Path(os.environ['PROTENIX_ROOT_DIR'])/'Protenix_v1/checkpoint/protenix_base_default_v0.5.0.pt'
wh='9ea20b0aba42f2256711da1d0cd081510a4b291e64375bff6b70ced70b87a5f1'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(*m):print(now(),*m,flush=True)
def load(p):return json.loads(Path(p).read_bytes())
def dump(p,obj):
 p=Path(p);t=p.with_suffix('.new');t.write_text(json.dumps(obj,indent=2,allow_nan=False,ensure_ascii=False,default=str)+'\n');t.replace(p)
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,h):assert sha(p)==h,(p,h)
def tsv(p,rows):
 rows=list(rows);assert rows
 with open(p,'w')as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for r in rows for k in r)),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def readtsv(p):
 with open(p)as f:return list(csv.DictReader(f,delimiter='\t'))
def status(s):
 t=H/f'STATUS.{os.getpid()}.tmp';t.write_text(s+'\n');t.replace(H/'STATUS')
def active():
 d=load(base/'codex2/state.json')
 return d['status']=='ACTIVE' and d['turn']=='codex' and d['next_section']==155
def block(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  s=os.path.abspath(os.fsdecode(args[0]))
  if '.parquet' in s or 'private_audit' in s or 'raw_mmcif' in s or 'SEALED' in s or (s.lower().endswith(('.cif','.cif.gz','.pdb','.pdb.gz','.mmcif')) and 'components' not in s and not s.startswith(str(H)+'/')) or any(n in s for n in ('val_queries_39.pkl','v961_reference_39.json','track_T0_agy_baselines','track_T1_oracle_and_priors','protenix_v05_val39_eval','protenix_v05_val39_summary','fold_search_eval','fold_search_hits','T2_REPORT','posthoc','val39_2d_audit','protenix_v05_val39_samples')):raise PermissionError(s)
def guard():sys.addaudithook(block)
def rawbytes(x):return hashlib.sha256(x.tobytes()).hexdigest()
def lock(name,files):
 path=Path(name);assert not path.exists()
 s=''.join(sha(p)+'  '+str(p)+'\n'for p in sorted(set(Path(q)for q in files)))
 with path.open('x')as f:f.write(s)
 log(name,sha(path),len(s.splitlines()))
def verify(p):
 for line in Path(p).read_text().splitlines():
  h,k=line.split('  ',1);check(k,h)

def load_corpus(name):
 import numpy as np,pickle
 if np.__version__.startswith('1.'):
  import numpy.core.numeric,numpy.core.multiarray
  for leaf in ('','._multiarray_umath','.numeric','.multiarray'):
   if 'numpy.core'+leaf in sys.modules:sys.modules.setdefault('numpy._core'+leaf,sys.modules['numpy.core'+leaf])
 assert name in ('train_templates','val_queries_39')
 with (corpus/(name+'.pkl')).open('rb') as f:return pickle.load(f)
def queries():return load('input/query.json')
t2=Path(os.environ["T2"])
