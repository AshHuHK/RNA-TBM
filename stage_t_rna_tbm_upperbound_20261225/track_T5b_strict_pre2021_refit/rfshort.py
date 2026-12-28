"""Apply the immutable alignment length range before two large CM searches."""
from core3 import *
from collections import defaultdict
import subprocess
root=Path('rfdev');out=Path('rfshort');out.mkdir(exist_ok=True)
need=defaultdict(list);retained={}
for l in (root/'dev.tbl').read_text().splitlines():
 if l.startswith('#'):continue
 r=l.split();need[r[1]].append(A[idx[r[2]]]['length'])
raw=(root/'train.fa').read_text().splitlines()
db=dict(zip(raw[::2],raw[1::2]))
size=sum(map(len,db.values()))/1e6
rb=Path(os.environ['RB'])
def allowed(s,f):return any(n<=2*len(s)and len(s)<=2*n for n in need[f])
def hits(p,kept):
 return sorted(tuple(l.split()[:17])for l in Path(p).read_text().splitlines()if not l.startswith('#')and '>'+l.split()[0]in kept)
for f in ['RF02541','RF02546','RF03013','RF03054','RF00005']:
 cm=out/(f+'.cm')
 with cm.open('wb')as b:subprocess.run([rb/'cmfetch',root/'Rfam.cm',f],stdout=b,check=True)
 fa=out/(f+'.fa');sub=f in ['RF02541','RF02546','RF00005']
 data={k:s for k,s in db.items()if not sub or allowed(s,f)}
 assert all(k in data for k,s in db.items()if allowed(s,f))
 fa.write_text(''.join(k+'\n'+v+'\n'for k,v in data.items()))
 args=['-Z',str(size),'--FZ',str(size)]if sub else []
 tbl=out/(f+'.tbl')
 with (out/(f+'.log')).open('wb')as log:
  subprocess.run([rb/'cmsearch','--cpu','1','--noali','--cut_ga','--toponly',*args,'--tblout',tbl,cm,fa],stdout=log,check=True)
 if f=='RF00005':
  assert hits(tbl,data)==hits(root/(f+'.tbl'),data)
 retained[f]=dict(all_db=len(db),kept=len(data),size_Mb=size,n_hits=len(hits(tbl,data)),lengths=need[f],all_valid_included=True)
 print(now(),f,retained[f])
save('RF_LENGTH_QC.json',retained)
