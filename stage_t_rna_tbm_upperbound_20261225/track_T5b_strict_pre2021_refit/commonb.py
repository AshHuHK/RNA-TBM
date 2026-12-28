from core3 import *
import subprocess,csv
panels={'POST22':load(T5/'input/query.json'),'VAL39':load(T2/'input/query.json')}
assert len(panels['POST22'])==47 and len(panels['VAL39'])==39
def active():
 a=load(Path(os.environ['CH'])/'state.json')
 assert (a['turn'],a['status'],a['next_section'])==('codex','ACTIVE',163)
def tsv(name,rows):
 with Path(name).open('w')as f:
  w=csv.DictWriter(f,list(dict.fromkeys(k for e in rows for k in e)),delimiter='\t',lineterminator='\n');w.writeheader();w.writerows(rows)
def verify(path):
 p=Path(path)
 subprocess.run(['sha256sum','-c','--quiet',p.name],check=True,cwd=p.parent)
def seal(file,items):
 txt=''.join(digest(p)+'  '+str(p)+'\n'for p in sorted(set(Path(n)for n in items)))
 with Path(file).open('x')as h:h.write(txt);h.flush();os.fsync(h.fileno())
 verify(file)
 print(file,len(txt.splitlines()),digest(file),now())
