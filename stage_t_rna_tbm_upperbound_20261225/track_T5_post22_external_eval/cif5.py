"""Independent round-trip validation of coordinates and confidence sidecars."""
from common import *
guard()
import numpy as np,gemmi
def roundtrip(d,r,q,j,x):
 b=gemmi.cif.read_file(str(d/('sample_%d.cif'%j))).sole_block()
 col=lambda t:np.array([gemmi.cif.as_string(v)for v in b.find_values('_atom_site.'+t)])
 at=col('label_atom_id');rn=col('label_comp_id');ix=col('label_seq_id').astype(int)
 coords=np.array([col('Cartn_'+a).astype(float)for a in 'xyz']).T
 assert np.isfinite(coords).all() and coords.shape==(r['n_atom'],3)
 assert ''.join(rn[at=="C1'"])==q['seq']and set(col('label_asym_id'))=={'A'}
 ids=np.array([np.where(at==a)[0]for a in ('P',"C4'","C1'")]).T
 assert ids.shape==(q['L'],3) and np.all(ix[ids]==np.arange(1,q['L']+1)[:,None])
 error=float(abs(coords[ids]-x['coords_3bead'][j]).max())
 counts=np.bincount(ix,minlength=q['L']+1)[1:]
 p=x['plddt_res'][j];diff=abs(float(np.average(p,weights=counts))-r['conf'][j]['plddt'])
 assert error<.0001 and diff<.001
 return dict(id=q['id'],j=j,atoms=len(at),L=q['L'],max_3bead_error=error,weighted_plddt_error=diff)
def run():
 rows=[]
 if '--check'not in sys.argv:verify('PRED3D.sha256')
 for q in queries():
  assert active()
  d=Path('protenix_v05_post22_preds')/q['id']
  if '--check'in sys.argv and not (d/'done.json').exists():continue
  r=load(d/'done.json');x=dict(np.load(d/'coords.npz'))
  for j in range(5):rows.append(roundtrip(d,r,q,j,x))
 log('round trips',len(rows),'maximum coordinate error',max(r['max_3bead_error']for r in rows),'maximum pLDDT error',max(r['weighted_plddt_error']for r in rows))
 if '--check'in sys.argv:return
 assert len(rows)==235
 tsv('CIF_roundtrip.tsv',rows)
if __name__=='__main__':run()
