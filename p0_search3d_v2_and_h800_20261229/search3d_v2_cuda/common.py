import json,hashlib,os
from pathlib import Path
import numpy as np
def sha(p):
    with Path(p).open('rb')as f:
        h=hashlib.sha256()
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
        return h.hexdigest()
def digest(a):return hashlib.sha256(a.tobytes()).hexdigest()
def require(ok,*msg):
    if not ok:raise RuntimeError(*msg)
def source(name):
    p=Path(os.environ['BA'])/'P0_V2_FROZEN_INPUTS.sha256'
    require(sha(p)=='66d0ff069310843ae886ef2c566b181f73fc475a8fa3a6783ac454fc927f4fe8','ledger')
    (x,src),=[line.split('  ',1)for line in p.read_text().splitlines()if line.endswith('/'+name)]
    require(sha(src)==x,'pin',src)
    return Path(src)
def export(name,d):
    p=Path(name);tmp=p.with_suffix('.pending')
    with tmp.open('w')as f:
        json.dump(d,f,allow_nan=False,ensure_ascii=False,separators=(',',':'),default=lambda x:x.tolist())
        f.write('\n');f.flush();os.fsync(f.fileno())
    tmp.replace(p)
    print(name,sha(name),flush=True)
