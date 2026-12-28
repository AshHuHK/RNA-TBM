"""One-way label access after a complete manifest check. No fitted values returned to inference."""
import os,subprocess
assert os.environ.get('T5_MODE')=='evaluation'
subprocess.run(['sha256sum','-c','--quiet','BLIND_POST22.sha256'],check=True)
from core3 import *
from align3 import coords
import multiprocessing as mp
from common import active
plan=load('PLAN.json')
assert digest(T/'scripts/tbm_metrics.py')==plan['metric_sha256']
assert digest(T/'scripts/tbm_geometry_ext.py')==plan['geometry_sha256']
assert digest('PRED3D.sha256') and digest('BLIND_POST22.sha256')
def single(q):
 k=q['tid'];blind=load('blind/'+k+'.json');pool=blind['pool'];n=len(q['seq'])
 out=Path('evaluation')/(k+'.json')
 assert not out.exists()
 cache={}
 def score(t,m):
  sig=t,tuple(m)
  if sig not in cache:
   y,valid=coords(idx[t],np.array(m),True)
   cache[sig]=M.evaluate_prediction_against_query(y,q,valid)
   assert np.isfinite(cache[sig]['rmsd_3bead'])
  return cache[sig]
 # Identical (template, alignment) pairs share scores. Only the declared policy uses a score to select Best@K.
 row={t:[score(t,m) for m in z['maps']]for t,z in pool['rows'].items()}
 pred=Path('protenix_v05_post22_preds')/k
 with np.load(pred/'coords.npz')as x:
  idxs=np.argsort(-x['ranking_score'],kind='stable')
  pt=[dict(M.evaluate_prediction_against_query(x['coords_3bead'][i],q,np.ones(n,bool)),sample=int(i))for i in idxs]
 assert pt[0]['sample']==blind['sample']
 meta=dict(qid=k,pdb=q['pdb_id'],length=n,release=q['release_date'],n_chains_manifest=int(q['n_chains_manifest']),strictly_novel_vs_pre2021=bool(q['strictly_novel_vs_pre2021']),homomer_copies=len(q.get('all_chains')or [1]),plddt=blind['plddt'],ptm=blind['ptm'],route=blind['route'],sample=blind['sample'])
 save(out,dict(meta=meta,templates=row,protenix=pt,n_unique=len(cache),blind_hash=seal))
 return k,len(cache)
if __name__=='__main__':
 assert active()
 seal=digest('BLIND_POST22.sha256')
 path=Path(os.environ['C5'])/'post22_47_queries.pkl'
 assert not Path('UNLOCK.json').exists()
 stamp=now()
 data=path.read_bytes()
 print('Opened after verification',stamp,seal,len(data))
 labels=pickle.loads(data)
 if isinstance(labels,dict):labels=list(labels.values())
 print(len(labels),labels[0].keys())
 by_id={q['tid']:q for q in labels}
 assert len(labels)==len(by_id)==len({q['pdb_id']for q in labels})==47
 for r in Q:
  q=by_id[r['id']]
  assert q['seq']==r['seq']and q['length']==r['L']and q['pdb_id']==r['pdb']and q['release_date']==r['release'],r['id']
 assert sum(int(q['n_chains_manifest'])==1 for q in labels)==29
 assert sum(int(q['n_chains_manifest'])==1 and q['strictly_novel_vs_pre2021']for q in labels)==17
 save('UNLOCK.json',dict(utc=stamp,blind_sha256=seal,targets=hashlib.sha256(data).hexdigest(),scorer=digest(__file__),n_validated=47))
 Path('evaluation').mkdir()
 with mp.get_context('fork').Pool(4)as proc:
  for result in proc.imap_unordered(single,sorted(labels,key=lambda q:-q['length'])):print(now(),*result)
 assert len(list(Path('evaluation').glob('*.json')))==47
 subprocess.run(['sha256sum','-c','--quiet','BLIND_POST22.sha256'],check=True)
 print(now(),'Done',seal)
