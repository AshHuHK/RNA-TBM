"""Freeze a fixed cross-modal control from the locked predictions. No target structures or references."""
from common import *
guard()
import numpy as np
def qc_prediction(q):
 k=q['id'];n=q['L'];base=Path('protenix_v05_preds')/k;p=load(base/'done.json')
 assert len(p['conf'])==5 and len(p['hashes'])==7 and p['seed']==20261225 and p['N_msa']==1
 x=np.load(base/'coords.npz');d=np.load(base/'distogram.npz')
 y=x['coords_3bead']
 assert y.dtype=='f4' and y.shape==(5,n,3,3)and x['plddt_res'].shape==(5,n)
 assert all(np.isfinite(x[a]).all()for a in ('plddt_res','ptm','plddt','ranking_score'))
 assert np.argmax(x['plddt'])==p['plddt_j'] and np.argmax(x['ranking_score'])==p['ranking_j']
 assert str(x['sequence'])==q['seq'] and ((x['plddt_res']>=0)&(x['plddt_res']<=100)).all()
 c=y[:,:,2,:];d1=d['sample_c1_distance']
 assert np.allclose(np.linalg.norm(c[:,:,None]-c[:,None,:],axis=-1),d1)
 assert np.allclose(d1.mean(axis=0),d['mean_sample_c1_distance'])
 p16=d['p'];assert p16.shape==(n,n,64)and np.isfinite(p16).all()and np.isfinite(d['expected_rep_distance']).all()
 assert np.max(abs(p16.sum(-1,dtype='f4')-1))<.0006
 assert np.max(abs((p16.astype('f4')@d['bin_centers'])-d['expected_rep_distance']))<.025
 for j in range(5):
  f=base/f'sample_{j}.cif'
  assert f.stat().st_size>1500
  nc=sum(line.startswith(('ATOM ','HETATM ')) for line in f.open())
  assert nc==p['n_atom'],(k,nc,p['n_atom'])
 x.close();d.close()
 return d1
def controls(q,res,ts,ds,D,seqs):
 path=res['coords'];check(path,res['coords_hash']);data=dict(np.load(path))
 n=q['L'];i,j=np.triu_indices(n,4)
 # All medium and long-range pairs, without dense local-backbone contacts.
 # Work on a deterministic grid on the longest chains.
 step=max(1,int(np.ceil(len(i)/45000)));i=i[::step];j=j[::step]
 dd=ds[:,i,j];levels=3.+.12*dd
 hits=[]
 for name,field in [('geom','top20'),('same_nw','top20'),('nw','nw_top20')]:
  for rank,r in enumerate(res[field]):
   tid=r['tid'];t=D[tid]
   assert str(data[name+'_tid'][rank])==tid and r['date']<res['released_before']<=q['release']
   a,b=np.array(r['mapping'if name=='geom'else'nw_mapping']).T
   assert np.all(np.diff(a)>0) and np.all(np.diff(b)>0)
   inv=np.full(t['length'],-1);inv[b]=a
   tr=data[name+'_direct'][rank,:,2];ok=np.isfinite(tr).all(1);cov=float(ok.mean())
   assert np.isfinite(data[name][rank,:,2]).all()
   s=seqs[tid]
   ident=sum(q['seq'][ii]==s[jj]and s[jj]!='N'for ii,jj in zip(a,b))/n
   valid=ok[i]&ok[j]
   d=np.linalg.norm(tr[i[valid]]-tr[j[valid]],axis=1)
   z=(d[None,:]-dd[:,valid])/levels[:,valid]
   dist=float(np.sum(1/(1+z*z))/(len(i)*len(ds))) if len(i)else 0.
   # Template pairs transferred by that candidate's register.
   h=inv[np.asarray(t['bp_cww'],int).reshape(-1,2)]
   h=h[(h>=0).all(1)]
   support=2*float(ts[h[:,0],h[:,1]].sum())/max(1.,float(ts.sum())*.5+len(h))
   sc=.44*ident+.24*support+.24*dist+.08*cov
   hits.append(dict(tid=tid,arm=name,rank=rank+1,score=float(sc),matched_fraction=float(ident),predicted_distance_support=dist,ts14k_overlap=support,direct_cov=cov))
 data.clear()
 byscore=sorted(hits,key=lambda r:-r['score'])
 first=[h for h in hits if h['rank']==1 and h['arm']=='nw'][0]
 chosen=[];seen=set()
 for h in [byscore[0],first,hits[0],*byscore]:
  if seqs[h['tid']]in seen:continue
  chosen.append(h);seen.add(seqs[h['tid']])
  if len(chosen)==4:break
 assert len(chosen)==4
 gate='hybrid' if first['matched_fraction']>=.60 and first['direct_cov']>=.80 else 'native'
 return dict(hybrid=byscore[0],top4=chosen,gate=gate,all_candidates=hits)
def main():
 assert active()and not Path('UNLOCK.json').exists()
 manifests=['INPUT.sha256','INDEX.sha256','PRED2D.sha256','PRED3D.sha256','RETRIEVAL.sha256']
 for f in manifests:verify(f)
 status('盲态核验 195 份 CIF 与 2D/3D 预测，锁定两种时间条件下的对齐、Top4 和融合对照')
 D={r['tid']:r for r in load_corpus('train_templates')}
 seqs={k:r['seq'].replace('X','N').replace('T','U')for k,r in D.items()}
 rows=[]
 for q in queries():
  assert active()
  k=q['id'];n=q['L'];t=time.monotonic()
  res=load(Path('fold_search')/(k+'.json'))
  ds=qc_prediction(q)
  u=Path('ts14k_val39_2d')/k
  ts=np.load(u/'p_cww.npy').astype('f4')
  a=np.load(u/'p_lw18.npy')
  with np.load(u/'p_lw18_sparse.npz')as b:
   assert np.all(b['p']>.05) and np.array_equal(a[b['i'],b['j'],b['channel']],b['p'].astype('f2'))
   assert len(b['p'])>=int((a.astype('f4')>.05002).sum())
  ss={key:controls(q,res[key],ts,ds,D,seqs) for key in ('prior','cut2021')}
  rows.append(dict(id=k,**ss));log(k,n,'blind controls',time.monotonic()-t)
 dump('BLIND_CONTROLS.json',rows)
 dump('RULES.json',dict(utc=now(),primary='ranking_score rank-1, unweighted query means. Best by minimum full three-bead RMSD. Cluster bootstrap by PDB, seed 20261225.',homology='v961_ident < 0.55 for query strata. Novel geometric hit also requires NW identity <0.55, NW score strictly below top20 distinct-sequence floor and PDB not in NW top20.',geometric_hit='Coverage >= 0.70 directly mapped C1, full TM >=0.45 and raw observed correspondence TM >=0.45 normalized by resolved target. Operational proxy only.',register='compare same template 3-bead RMSD, TM, lDDT, and shared direct C1 residual at matched positions under same target chain. Macro by query.',pair_eval='i<j separation >=3, resolved C1 primary. cWW reference implementation MW at 0.45, coarse nc_any threshold 0.5. Nonempty per-query AP and pooled AP, full mask secondary. BPfold is auxiliary only.',hybrid='0.44*same-base fraction + 0.24*TS14k contact soft Dice + 0.24*five-sample C1 distance support + 0.08*direct C1 coverage. Pick highest. Diverse 4 templates: hybrid, NW1, geom1, then hybrid order (unique sequences). Gate uses hybrid when NW1 has >=60% matching full-query bases and >=80% direct coverage, else native ranking_score.'))
 lock('BLIND.sha256',manifests+['decide.py','validate_search.py','CHECK_GEOMETRY.tsv','temporal_check.py','TEMPORAL.json','cif_audit.py','CIF_roundtrip.tsv','BLIND_CONTROLS.json','RULES.json','eval_shared.py','eval_a.py','eval_b.py','eval_c.py'])
if __name__=='__main__':main()
