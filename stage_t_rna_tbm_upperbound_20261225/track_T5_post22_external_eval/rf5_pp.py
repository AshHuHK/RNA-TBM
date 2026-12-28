from common import *
guard()
import numpy as np
A=[a for a in load_corpus('train_templates')if a['release_date']<='2021-09-30']
U=sorted({a['seq']for a in A},key=lambda s:(len(s),s))
row={s:i for i,s in enumerate(U)}
ui=np.array([row[a['seq']]for a in A])
ids=[a['tid']for a in A]
def sha(s):return hashlib.sha1(s.encode()).hexdigest()
Q=queries();qids=[q["id"]for q in Q]
save=dump
import subprocess as sp
root=Path('rfam');out=Path('sto');out.mkdir(exist_ok=True)
def hits(file,train=False):
 for line in file.read_text().splitlines():
  if not line or line.startswith('#'):continue
  b=line.split()
  assert b[16]=='!' and b[9]=='+'
  if train:
   src,acc,fam=b[0],b[3],b[2]
   u=int(src[1:]);seq=U[u];info=dict(seq_sha1=sha(seq),row=u,tids=[ids[k]for k in np.where(ui==u)[0]])
  else:
   src,acc,fam=b[2],b[1],b[0]
   seq=Q[qids.index(src)]['seq'];info=dict(qid=src)
  a,c=int(b[7])-1,int(b[8])
  yield dict(**info,accession=acc,family=fam,lo=a,hi=c,bit_score=float(b[14]),e_value=float(b[15]),trunc=b[10],mdl_from=int(b[5]),mdl_to=int(b[6]),sequence=seq[a:c].replace('X','N'))
qhit=list(hits(root/'query.tbl'))
queries={k:[]for k in qids}
for a in qhit:queries[a['qid']].append(a)
bins={str(i):[max(0,(2*i-1)/20),min(1,(2*i+1)/20)] for i in range(10)}
bins['*']=[.95,1.]
d=dict(pp_bins=bins,indices='0-based; lo inclusive, hi exclusive. pp[k] belongs to sequence[lo+k]. match_col[k] is 0-based CM consensus coordinate or -1 for inserts. Pair only identical accession and nonnegative match_col between query and train. PP is the midpoint of the original symbol interval.',thresholds='cmscan --toponly --rfam --cut_ga val; cmsearch --toponly --cut_ga train_unique for all hit families. E values use their own search spaces. No query to query anchors.',queries=queries,train={},model={})
for f in sorted({r['accession']for r in qhit}):
 tr=list(hits(root/(f+'.tbl'),True));d['train'][f]=tr
 qf=[a for a in qhit if a['accession']==f]
 entries=qf+tr
 it={f'h{i}':a for i,a in enumerate(entries)}
 fa=root/(f+'.fa');sto=out/(f+'.sto')
 fa.write_text(''.join('>'+k+'\n'+a['sequence']+'\n' for k,a in it.items()))
 sp.run([os.environ['RB']+'/cmalign','--cpu','1','--mxsize','2048','--outformat','Pfam','-o',str(sto),str(root/(f+'.cm')),str(fa)],stdout=sp.DEVNULL,check=True)
 seq={};pps={};rf=None
 for line in sto.read_text().splitlines():
  v=line.split()
  if not v:continue
  if v[0]=='#=GR'and v[2]=='PP':pps[v[1]]=v[3]
  if v[0]=='#=GC'and v[1]=='RF':rf=v[2]
  if v[0]in it:seq[v[0]]=v[1]
 assert rf and it.keys()==seq.keys()==pps.keys()
 match=np.array([c not in '.~-_'for c in rf])
 mp=np.where(match,match.cumsum()-1,-1)
 clen=int(next(x.split()[1]for x in (root/(f+'.cm')).read_text().splitlines() if x.startswith('CLEN')))
 assert match.sum()==clen,(f,rf,clen)
 for k,a in it.items():
  ix=[j for j,c in enumerate(seq[k])if c.isalpha()]
  s=''.join(seq[k][j]for j in ix).upper().replace('T','U')
  assert s==a['sequence'] and len(rf)==len(pps[k])==len(seq[k])
  pp=''.join(pps[k][j]for j in ix)
  a.update(sto_id=k,match_col=mp[ix].tolist(),pp_raw=pp,pp=[round(sum(bins[c])/2,3) for c in pp])
 d['model'][f]=dict(family=qf[0]['family'],clen=clen,query_hits=len(qf),train_hits=len(tr))
 print(f,len(qf),len(tr),clen)
save('rf5_pp.json',d)
