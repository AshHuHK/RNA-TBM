"""Select pilot queries deterministically without reading query coordinates or evaluating errors."""
from common import *
guard()
from geom_search import nw,cseq,check_align
import numpy as np
assert active();check_align()
st=load(t2/'input/source.json')['hashes']
check(corpus/'train_templates.pkl',st[str(corpus/'train_templates.pkl')]);check(weight,wh)
check(tbm/'scripts/tbm_metrics.py',st[str(tbm/'scripts/tbm_metrics.py')])
D=sorted(load_corpus('train_templates'),key=lambda r:r['tid'])
T={}
for r in D:
 if r['release_date']<='2021-09-30':T.setdefault(cseq(r['seq']),r)
def rank(s):return hashlib.sha256(('pilot/20261225/'+s).encode()).hexdigest()
Q={}
for r in sorted(D,key=lambda u:rank(u['tid'])):
 # Selection on training metadata. Query atomic coordinates never passed to the model.
 if '2021-09-30'<r['release_date']<'2025-06-04'and r['c1_cov']>=.80 and set(r['seq'])<=set('AUCG')and cseq(r['seq'])not in T:
  Q.setdefault(r['seq'],{k:r[k]for k in ('tid','pdb_id','seq','length','release_date','c1_cov')})
def retrieve(r):
 a=r['seq'];n=len(a)
 score,s,t=max(((nw(a,b,False)[0],b,x)for b,x in T.items() if n<=2*len(b)and len(b)<=2*n),key=lambda z:z[0])
 _,m=nw(a,s);i=np.where(m>=0)[0];j=m[i]
 mask=np.isfinite(t['coords_3bead'][j,2]).all(1)
 ident=sum(a[u]==s[v]for u,v in zip(i,j))/len(i)
 return dict(id=r['tid'],pdb=r['pdb_id'],release=r['release_date'],seq=a,L=n,tid=t['tid'],pdb_t=t['pdb_id'],date_t=t['release_date'],aligned_id=float(ident),align_cover=len(i)/n,direct=float(mask.sum()/n),score=score,mapping=np.stack([i,j],1).tolist())
bins=[(28,50,.90,.75),(51,75,.60,.55),(76,98,.92,.77),(99,135,.70,.57),(136,199,.84,.66),(200,279,.75,.61),(280,365,.92,.75),(366,480,.66,.55)]
rows=[]
for lo,hi,cov,ident in bins:
 opts=[q for q in Q.values()if lo<=q['length']<=hi and q['pdb_id']not in [x['pdb']for x in rows]]
 cand=[]
 for x in opts[:14]:
  z=retrieve(x);cand.append(z)
 if not cand:log('empty stratum',lo,hi);continue
 z=min(cand,key=lambda y:abs(y['direct']-cov)+.7*abs(y['aligned_id']-ident)+.5*(y['direct']==1)+.3*(y['tid']in [r['tid']for r in rows]))
 rows.append(z);log(z['id'],z['L'],z['tid'],z['aligned_id'],z['direct'])
assert 6<=len(rows)<=8 and len(set(r['pdb']for r in rows))==len(rows)
assert not {r['pdb']for r in rows}&{r['pdb_t']for r in rows}
dump('input/pilot.json',rows)
dump('input/protenix.json',[{'name':q['id'],'sequences':[{'rnaSequence':{'sequence':q['seq'],'count':1}}]}for q in rows])
tsv('input/pilot_manifest.tsv',[{k:v for k,v in r.items()if k not in ('seq','mapping')}for r in rows])
sources=[tbm/'scripts/tbm_metrics.py',tbm/'scripts/tbm_geometry_ext.py',root/'Obsidian Vault/routeB_tbm_edm_math_design_report.md',Path(os.environ['PT'])/'protenix/model/generator.py',Path(os.environ['PT'])/'protenix/model/protenix.py',corpus/'train_templates.pkl',weight,Path(os.environ['PROTENIX_ROOT_DIR'])/'common/components.cif.rdkit_mol.pkl']
dump('input/pilot_sources.json',{str(f):sha(f)for f in sources})
lock('PILOT_INPUT.sha256',['pilot_draw.py','geom_search.py','align.cpp','tmp/affine.so','common.py',*Path('input').glob('*')])
status('Train-only 先导集已锁定，日期晚于模型截止，模板全为更早 PDB，准备无重训扩散消融')
