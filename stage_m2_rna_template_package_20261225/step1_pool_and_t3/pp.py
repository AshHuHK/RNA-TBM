"""Compute sequence-local match-state posteriors without using a reference alignment."""
from mcommon import *
import subprocess as sp
active()
folder=Path('rfam');rb=Path(os.environ['RB'])
def hits(table):
 assert Path(str(table).replace('.tbl','.log')).read_text().rstrip().endswith('[ok]')
 for l in table.read_text().splitlines():
  if not l or l.startswith('#'):continue
  b=l.split();assert b[16]=='!' and b[9]=='+'
  yield b[:17]
a=list(hits(folder/'library.tbl'));q=list(hits(folder/'target.tbl'))
fids=set(l[1:] for l in (folder/'target.fa').read_text().splitlines()if l.startswith('>'))
assert [b for b in a if b[2]in fids]==q
by=defaultdict(list);out=defaultdict(list)
for b in a:
 fam,f,src=b[:3];u=int(src[1:]);lo=int(b[7])-1;hi=int(b[8])
 assert 0<=lo<hi<=len(S[u])
 rec=dict(accession=f,family=fam,row=u,lo=lo,hi=hi,bit_score=float(b[14]),sequence=S[u][lo:hi],trunc=b[10])
 by[f].append(rec);out[str(u)].append(rec)
bins={str(i):[max(0,(2*i-1)/20),min(1,(2*i+1)/20)]for i in range(10)};bins['*']=[.95,1.]
for f in sorted(by):
 recs=by[f];cm=folder/(f+'.cm');fa=folder/(f+'.fa');sto=folder/(f+'.sto')
 with cm.open('wb')as h:sp.run([rb/'cmfetch',folder/'Rfam.cm',f],stdout=h,check=True)
 it={f'h{i}':r for i,r in enumerate(recs)}
 fa.write_text(''.join('>'+k+'\n'+r['sequence']+'\n'for k,r in it.items()))
 sp.run([rb/'cmalign','--cpu','1','--mxsize','2048','--outformat','Pfam','-o',sto,cm,fa],stdout=sp.DEVNULL,check=True)
 seq={};pps={};rf=None
 for l in sto.read_text().splitlines():
  v=l.split()
  if not v:continue
  if v[0]=='#=GR'and v[2]=='PP':pps[v[1]]=v[3]
  if v[0]=='#=GC'and v[1]=='RF':rf=v[2]
  if v[0]in it:seq[v[0]]=v[1]
 assert rf and it.keys()==seq.keys()==pps.keys()
 match=np.array([c not in '.~-_'for c in rf]);mp=np.where(match,match.cumsum()-1,-1)
 clen=int(next(x.split()[1]for x in cm.read_text().splitlines()if x.startswith('CLEN')))
 assert match.sum()==clen
 for k,r in it.items():
  ix=[j for j,c in enumerate(seq[k])if c.isalpha()]
  assert ''.join(seq[k][j]for j in ix).upper().replace('T','U')==r['sequence'] and len(rf)==len(pps[k])==len(seq[k])
  pp=''.join(pps[k][j]for j in ix)
  r.update(sto_id=k,match_col=mp[ix].tolist(),pp_raw=pp,pp=[round(sum(bins[c])/2,3)for c in pp])
 print(f,len(recs),clen)
save('prior/rfam_pp.json',dict(procedure='cmscan --rfam --cut_ga --toponly for all. PP from cmalign, no alignment input. Match states zero-based.',hits=out,n_families=len(by),n_sequences=len(out),n_hits=len(a),n_query_hits=len(q),cm_sha256=digest(os.environ['CM'])))
print(now(),len(by),len(out),len(a),len(q))
