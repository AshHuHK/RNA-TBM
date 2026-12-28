import sys,hashlib,os,json,datetime
from pathlib import Path
H=Path.cwd()
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def log(*args):print(now(),*args,flush=True)
def dump(p,obj):Path(p).write_text(json.dumps(obj,indent=2,default=str)+'\n')
def sha(p):
 with open(p,'rb')as f:return hashlib.file_digest(f,'sha256').hexdigest()
def guard():assert H==Path(os.environ['STAGE'])and H.name=='step2_bridge_and_audit'
def active():
 s=json.loads((Path(os.environ['SYNC'])/'codex2/state.json').read_bytes())
 return s['status']=='ACTIVE'and s['turn']=='codex'and s['next_section']==161
