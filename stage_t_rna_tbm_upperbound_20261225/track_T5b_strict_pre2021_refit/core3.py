from pathlib import Path
import os,sys,hashlib,pickle,json,datetime
import numpy as np
from functools import lru_cache
E=Path(os.environ['E']);T=Path(os.environ['T']);CP=T/'shared_corpus'
T1=Path(os.environ['T1']);T2=Path(os.environ['T2'])
assert Path.cwd()==E
def guard(event,args):
 if event!='open' or not isinstance(args[0],(str,bytes)):return
 name=os.fsdecode(args[0])
 if any(k in name for k in ('post22_47_queries.pkl','/evaluation/','/t5_post22_','/t3_ablation','/t3_val39','/post22_zero_shot','val_queries_39.pkl','v961_reference_39.json','test_post2021_primary_SEALED','posthoc','/evaluated/','oracle_4layer','_eval.tsv')):
  raise RuntimeError('unavailable in blind path '+Path(name).name)
 if not Path('LOCKED_T5B_PRE2021.json').exists()and ('rinalmo_val39.npz'in name or 'rfam_soft_pp_anchors.json'in name or 'seq_score_unique'in name or 'geometry_full'in name):
  raise RuntimeError('no val assets before lock')
if os.environ.get('T3_MODE','blind')=='blind':sys.addaudithook(guard)
sys.path.insert(0,str(T/'scripts'))
sys.path.insert(0,str(T1))
import tbm_metrics as M,tbm_geometry_ext as G
import priors as P
if int(np.__version__.split('.')[0])<2:
 sys.modules['numpy._core.numeric']=np.core.numeric
 sys.modules['numpy._core.multiarray']=np.core.multiarray
def save(p,d):
 Path(p).write_text(json.dumps(d,indent=1,ensure_ascii=False,allow_nan=False)+'\n')
def load(p):return json.loads(Path(p).read_bytes())
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for x in iter(lambda:f.read(2**20),b''):h.update(x)
 return h.hexdigest()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
A=[a for a in pickle.loads((CP/'train_templates.pkl').read_bytes()) if a['release_date'] and a['release_date']<='2021-09-30']
ids=[a['tid']for a in A]
idx={k:j for j,k in enumerate(ids)}
seqs=sorted({a['seq']for a in A},key=lambda s:(len(s),s))
ui={s:i for i,s in enumerate(seqs)}
units=np.array([ui[a['seq']]for a in A])
assert len(ids)==4966 and len(seqs)==2362
def metadata(q):
 return dict(tid=q['tid'],length=len(q['seq']),seq=q['seq'],pdb_id=q['pdb_id'],release_date=q['release_date'])

T3=Path(os.environ['T3']);T5=Path(os.environ['T5'])
