"""Physical comparisons on common directly measured atoms, plus the explicit CCD completion proxy."""
from common import *
import numpy as np
from scipy.spatial import cKDTree
def observed_atoms(phase,description,at,transfer):
 p=Path('observed_'+phase)/(description['tid']+'.npz')
 with np.load(p) as t:
  target=str(t['seq']);z={(int(i),str(a)):y for i,a,y in zip(t['i'],t['atom'],t['y'])}
 names=at['name'];seq=str(at['seq']);ix=transfer['index']
 xyz=np.full((len(names),3),np.nan,dtype='f4')
 for p,(i,atom)in enumerate(zip(at['idx'],names)):
  j=ix[i]
  if j<0 or not transfer['mask'][i]:continue
  # Match common sugar/phosphate atoms, and base atoms only for identical bases.
  if not (atom.endswith("'") or atom in ('P','OP1','OP2','OP3') or target[j]==seq[i]):continue
  if (j,atom)in z:xyz[p]=z[j,atom]
 obs=np.isfinite(xyz).all(1)
 assert np.allclose(xyz[at['bead']][transfer['observed']&transfer['mask'][:,None]],transfer['coords'][transfer['observed']&transfer['mask'][:,None]])
 return xyz,obs
def audit(x,obs,adj,at,tm):
 i,j,cov=adj
 use=obs[i]&obs[j];r=tm['index'];consec=use&(r[1:]==r[:-1]+1)
 d=np.linalg.norm(x[i].astype('f8')-x[j],axis=1)
 ok=(d>=1.40)&(d<=1.80)
 ids=np.where(obs)[0];a=x[ids].astype('f8')
 pairs=ids[cKDTree(a).query_pairs(r=2.,output_type='ndarray')]
 if len(pairs):
  pairs=pairs[np.linalg.norm(x[pairs[:,0]].astype('f8')-x[pairs[:,1]],axis=1)<2.]
  pairs=pairs[np.fromiter(((u,v)not in cov for u,v in pairs),dtype=bool)]
 sep=abs(at['idx'][pairs[:,0]]-at['idx'][pairs[:,1]])
 return dict(obs_links=int(use.sum()),obs_ok=int(ok[use].sum()),obs_bond_rate=float(ok[use].mean()) if use.any()else None,
             obs_atoms=len(ids),obs_clashes=len(pairs),obs_inter=int((sep>0).sum()),obs_nonlocal=int((sep>1).sum()),
             obs_clash_per_k=1000*len(pairs)/len(ids),obs_consecutive=int(consec.sum()),obs_ok_consecutive=int(ok[consec].sum()),
             obs_seam_links=int((use&~consec).sum()),obs_ok_seam=int((ok&use&~consec).sum()))
