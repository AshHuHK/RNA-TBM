from pathlib import Path
import os,sys,json,hashlib,time,datetime as dt
import numpy as np
from collections import defaultdict,Counter
E=Path(os.environ['E']); assert E.resolve()==Path.cwd()
def guard(event,args):
 if event=='open' and isinstance(args[0],(str,bytes)):
  s=os.fsdecode(args[0])
  if any(x in s for x in ['test_post2021_primary_SEALED','/evaluation/','post22_47_queries.pkl','val_queries_39.pkl','train_templates.pkl','/track_T5b_strict_pre2021_refit/ridge','v961_reference_39.json','/protenix-v1.0']):raise RuntimeError('blocked '+s)
sys.addaudithook(guard)
def load(p):return json.loads(Path(p).read_bytes())
def save(p,x):
 p=Path(p);tmp=p.with_suffix('.partial')
 tmp.write_text(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n');tmp.replace(p)
def sha(s):return hashlib.sha256(s.encode('ascii')).hexdigest()
def digest(p):
 h=hashlib.sha256()
 with Path(p).open('rb')as f:
  for b in iter(lambda:f.read(1<<22),b''):h.update(b)
 return h.hexdigest()
def now():return dt.datetime.now(dt.timezone.utc).isoformat()
def active():
 d=load(Path(os.environ['CH'])/'state.json');assert (d['turn'],d['status'],d['next_section'])==('codex','ACTIVE',169)
def ri_load():
 f=np.load('prior/ri_pool.npz',allow_pickle=False)
 H=np.load('prior/ri.npy',mmap_mode='r',allow_pickle=False)
 off=f['off']
 assert np.array_equal(np.diff(off),list(map(len,S))) and H.shape==(off[-1],1280)
 return [H[a:b]for a,b in zip(off,off[1:])],f['means'],f['maxes']
S=load('meta/sequences.json');uid={s:i for i,s in enumerate(S)}
