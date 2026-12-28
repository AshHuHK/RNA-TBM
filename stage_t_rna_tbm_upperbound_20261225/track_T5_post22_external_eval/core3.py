"""T5 read-only data adapter for the hash-locked T3 inference modules."""
from pathlib import Path
import os,sys,hashlib,pickle,json,datetime
import numpy as np
from functools import lru_cache
E=Path(os.environ['E']);T=Path(os.environ['T']);CP=T/'shared_corpus'
T1=Path(os.environ['T1']);T2=E;T3=Path(os.environ['T3'])
assert Path.cwd()==E
def audit(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 p=os.fsdecode(args[0])
 if any(x in p for x in ('post22_47_queries.pkl','post22_zero_shot','/ZEROSHOT','/evaluation/','SEALED','val_queries_39.pkl','/oracle_4layer','rinalmo_val39.npz','rfam_soft_pp_anchors.json','/track_T2_protenix_and_ts14k/protenix_v05_preds','v961_reference','t3_val39','t3_ablation_summary')):raise PermissionError(p)
if os.environ.get('T5_MODE','blind')=='blind':sys.addaudithook(audit)
sys.path.insert(1,str(T3));sys.path.insert(2,str(T/'scripts'));sys.path.insert(3,str(T1))
import tbm_metrics as M,tbm_geometry_ext as G
import priors as P
if int(np.__version__.split('.')[0])<2:
 sys.modules['numpy._core.numeric']=np.core.numeric
 sys.modules['numpy._core.multiarray']=np.core.multiarray
def save(p,d):
 path=Path(p);tmp=path.with_suffix('.new')
 tmp.write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
 tmp.replace(path)
def load(p):return json.loads(Path(p).read_bytes())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for buf in iter(lambda:f.read(2**20),b''):h.update(buf)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
lock_path=T3/'LOCKED_T3_CONFIG.json'
assert digest(lock_path)=='1d4dc6490bcca293a3873d44d9c89fbd12a9c8372cae3e35e7996b1c7c566b4c'
config=load(lock_path)['payload']
assert config['ridge']==load(T3/'ridge.json')
for n in ['align3.py','fold.py','predict.py','omni.py','blindmosaic.py','ridge.json']:
 assert digest(T3/n)==config['inputs'][n]
assert digest('affine.so')==config['inputs']['affine.so']
A=[a for a in pickle.loads((CP/'train_templates.pkl').read_bytes())if a['release_date']and a['release_date']<='2021-09-30']
ids=[a['tid']for a in A]
idx={k:j for j,k in enumerate(ids)}
seqs=sorted({a['seq']for a in A},key=lambda s:(len(s),s))
ui={s:i for i,s in enumerate(seqs)}
units=np.array([ui[a['seq']]for a in A])
Q=load('input/query.json')
assert len(ids)==4966 and len(seqs)==2362 and len(Q)==47
assert not {a['pdb_id']for a in A}&{x['pdb']for x in Q}
@lru_cache(1)
def pre2021_pool():
 z=np.load(T1/'rinalmo_train_unique_pooled.npz')
 ix={s:i for i,s in enumerate(z['seq_sha1'])}
 rows=[ix[hashlib.sha1(s.encode()).hexdigest()]for s in seqs]
 assert len(rows)==len(set(rows))==2362
 return z['mean'][rows],z['max'][rows]
