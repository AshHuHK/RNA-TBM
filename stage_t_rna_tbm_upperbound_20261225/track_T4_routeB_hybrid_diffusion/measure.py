"""Evaluation only. Geometry is never used for selecting a val template, route or sample."""
from common import *
from physics import *
sys.path.insert(0,str(tbm/'scripts'))
import tbm_metrics as mt
def metrics(y,x,mask):
 z=mt.evaluate_prediction_against_query(y,x,mask)
 gt=next(c['coords_3bead']for c in x['all_chains']if c['chain_id']==z['chain_id'])if x.get('all_chains') else x['coords_3bead']
 a=y.reshape(-1,3);b=gt.reshape(-1,3);ok=np.isfinite(a).all(1)&np.isfinite(b).all(1)
 direct=np.repeat(mask,3)&ok;hole=np.repeat(~mask,3)&ok
 R,t,rr=mt.kabsch_fit(a[ok],b[ok]);assert abs(z['rmsd_3bead']-rr)<.000051
 error=lambda s:float(np.sqrt(np.mean(np.sum((a[hole].astype(float)@s[0]+s[1]-b[hole])**2,axis=1))))if np.any(hole)else None
 glob=error((R,t));core=error(mt.kabsch_fit(a[direct],b[direct]))if direct.sum()>=3 else None
 return dict(rmsd=z['rmsd_3bead'],tm=z['tm_c1'],lddt=z['lddt_c1'],gt_chain=z['chain_id'],resolved_c1=z['n_c1_eval'],n_hole_beads=int(hole.sum()),hole_rmsd=glob,hole_core_fit=core,mapped_rmsd=z['rmsd_mapped_3bead'])
def score_set(q,folder,x,features,phase):
 pred=read_pred(folder,phase)
 data=[]
 for z in features:
  src=z['src'];arm=z['arm'];j=z['j']
  y=indexer(pred,src,arm,j);mask=pred[4][src]['mask']
  data.append(dict(**z,**metrics(y,x,mask)))
 return data
def avg(rows,k):
 v=[float(r[k])for r in rows if r.get(k)is not None]
 return float(np.mean(v)) if v else None
keys=['rmsd','tm','lddt','hole_rmsd','hole_core_fit','mapped_rmsd','bond_rate','clashes','clash_per_k','obs_bond_rate','obs_clashes','obs_clash_per_k','proxy_bond_rate','proxy_clashes','plddt','ptm','sat','coverage','seqid']
def aggregate(rows):
 stats={k:avg(rows,k)for k in keys}
 for key,target in [('obs_links','obs_ok'),('n_links','bonds_ok'),('obs_seam_links','obs_ok_seam'),('obs_consecutive','obs_ok_consecutive')]:
  den=sum(x[key]for x in rows);num=sum(x[target]for x in rows)
  stats[key]=den;stats[target]=num;stats['micro_'+target]=num/den if den else None
 stats['n_queries']=len(rows);stats['n_hole']=sum(x['n_hole_beads']>0 for x in rows)
 return stats
