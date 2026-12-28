"""Blind transfers. Standard CCD rigid completion is an explicit proxy for unavailable template heavy atoms."""
from common import *
import numpy as np
sys.path.insert(0,str(tbm/'scripts'))
from tbm_geometry_ext import coords_from_alignment_compact
def transfer(q,t,src,mapping):
 n=q['L'];a,b=np.array(mapping,dtype=int).T
 assert np.all(np.diff(a)>0) and np.all(np.diff(b)>0) and a.min()>=0 and a.max()<n and b.min()>=0 and b.max()<t['length']
 assert t['pdb_id']!=q['pdb']and t['release_date']<q['release']
 c=t['coords_3bead']
 y,ma=coords_from_alignment_compact(n,c,mapping)
 assert np.isfinite(y).all()
 # Always restrict guidance to directly observed C1', including intervals with missing side beads.
 obs=np.zeros((n,3),bool);obs[a]=np.isfinite(c[b]).all(2)
 mask=obs[:,2];assert np.all(mask<=ma)
 match=np.zeros(n,bool)
 s=t['seq'].replace('X','N').replace('T','U')
 match[a]=[q['seq'][i]==s[j]and s[j]!='N'for i,j in zip(a,b)]
 # Local matched fraction over 7 positions, taper within 2 nt of alignment breaks.
 ix=np.full(n,-1);ix[a]=b
 hit=(match&mask).astype(float)
 loc=np.convolve(hit,np.ones(7),'same')/np.convolve(np.ones(n),np.ones(7),'same')
 seam=np.zeros(n,bool);edge=(np.diff(ix)!=1)|(~mask[1:])|(~mask[:-1])
 seam[:-1]|=edge;seam[1:]|=edge
 weak=np.convolve(seam.astype(float),np.ones(3),'same')>0
 conf=mask*(.30+.45*loc+.25*hit)*np.where(weak,.55,1.)*np.where(obs.all(1),1.,.75)
 assert not conf[~mask].any()
 return dict(src=src,tid=t['tid'],date=t['release_date'],seqid=float(match.sum()/len(a)),matched_frac=float(hit.mean()),coverage=float(mask.mean()),holes=int((~mask).sum()),coords=y,mask=mask,observed=obs,confidence=conf.astype('f4'),index=ix)
def describe(v):return {k:x for k,x in v.items() if not isinstance(x,np.ndarray)}
def packed(v):return {k:x for k,x in v.items() if isinstance(x,np.ndarray)}
def atoms(at,f,seq):
 ids=np.stack([np.flatnonzero(at.atom_name==tag)for tag in ['P',"C4'","C1'"]],axis=1)
 n=len(seq);a=f['atom_to_token_idx'].cpu().numpy().astype(int)
 assert ids.shape==(n,3)and np.all(a[ids]==np.arange(n)[:,None])
 assert ''.join(at.res_name[ids[:,2]])==seq
 o3=np.where(at.atom_name=="O3'")[0]
 assert len(o3)==n and np.all(a[o3]==np.arange(n))
 bonds=at.bonds.as_array()[:,:2].astype('i4')
 assert len(bonds)>len(at)*.7
 assert not np.isin(at.element,['H','D']).any()
 p=f['ref_pos'].cpu().numpy()
 assert np.isfinite(p).all()
 return dict(bead=ids,o3=o3,idx=a,ref=p,bonds=bonds,name=at.atom_name.astype(str),element=at.element.astype(str))
def complete(y,info):
 # CCD reference per residue, least-squares rigid fit onto 3 beads. Keep the requested beads exact.
 ids=info['bead'];ref=info['ref'].astype(float);i=info['idx']
 x=ref[ids];y=y.astype(float)
 X=x.mean(1,keepdims=True);Y=y.mean(1,keepdims=True)
 u,s,v=np.linalg.svd((x-X).swapaxes(1,2)@(y-Y))
 assert np.isfinite(s).all()and np.all(s[:,0]>1.e-6)
 u[:,:,-1]*=np.sign(np.linalg.det(u@v))[:,None]
 R=u@v
 r=np.einsum('ij,ijk->ik',ref-X[i,0],R[i])+Y[i,0]
 r[ids]=y
 assert np.isfinite(r).all()
 return r.astype('f4')
def views(q,D,phase):
 if phase=='pilot':
  t=D[q['tid']]
  assert t['release_date']<='2021-09-30'<q['release']
  v=transfer(q,t,'nw',q['mapping'])
  assert abs(v['coverage']-q['direct'])<1e-8
  return {'nw':v}
 # T3 extension contract is a JSON keyed by query ID with {tid,mapping}. It needs its own prospective lock.
 cfg=load('LOCKED_T4_CONFIG.json')
 out={}
 for key in cfg['sources']:
  spec=q['templates'][key]
  out[key]=transfer(q,D[spec['tid']],key,spec['mapping'])
 return out
