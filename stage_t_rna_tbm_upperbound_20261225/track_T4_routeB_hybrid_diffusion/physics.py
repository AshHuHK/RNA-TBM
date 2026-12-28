"""All-atom physical audit and blind prediction features. No label access."""
from common import *
import numpy as np
from scipy.spatial import cKDTree
from anchors import complete
from audit_transfer import observed_atoms,audit
def adjacency(at):
 i=at['o3'][:-1];j=at['bead'][1:,0]
 cov={tuple(sorted(map(int,b)))for b in at['bonds']}
 cov.update(zip(np.minimum(i,j),np.maximum(i,j)))
 return i,j,cov
def physical(x,at,adj):
 i,j,cov=adj;L=len(at['bead']);res=at['idx']
 d=np.linalg.norm(x[i].astype('f8')-x[j],axis=1)
 assert len(d)==L-1 and np.isfinite(x).all()
 ok=(d>=1.40)&(d<=1.80)
 pairs=cKDTree(x).query_pairs(r=2.,output_type='ndarray')
 if len(pairs):
  pairs=pairs[np.linalg.norm(x[pairs[:,0]].astype('f8')-x[pairs[:,1]],axis=1)<2.]
  pairs=pairs[np.fromiter(((a,b)not in cov for a,b in pairs),dtype=bool)]
 sep=abs(res[pairs[:,0]]-res[pairs[:,1]])
 return dict(n_links=len(d),bonds_ok=int(ok.sum()),bond_rate=float(ok.mean()),max_O3P=float(d.max()),min_O3P=float(d.min()),clashes=len(pairs),clashes_inter=int((sep>0).sum()),clashes_nonlocal=int((sep>1).sum()),clash_per_k=1000*len(pairs)/len(x))
def pairsat(y,ss):
 i,j,p=ss['i'],ss['j'],ss['p']
 if len(i)==0:return .5
 d=np.linalg.norm(y[i,2]-y[j,2],axis=-1)
 return float(np.average(1/(1+((d-10.6)/2.0)**2),weights=p))
def agree(y,z,mask):
 c=np.where(mask)[0]
 i,j=np.triu_indices(len(c),1);use=(c[j]-c[i])>=5
 a,b=c[i[use]],c[j[use]]
 if len(a)==0:return 0.
 r=np.linalg.norm(y[a,2]-y[b,2],axis=-1)
 s=np.linalg.norm(z[a,2]-z[b,2],axis=-1)
 return float((1/(1+((r-s)/(3+.08*r))**2)).mean())
def read_pred(folder,phase):
 d=load(folder/'done.json');at=dict(np.load(folder/'atoms.npz'));adj=adjacency(at)
 ss=dict(np.load(Path('ss_'+phase)/(d['id']+'.npz')))
 raw={s:dict(np.load(folder/(s+'_raw.npz')))for s in d['templates']}
 models={k:dict(np.load(folder/k/'coords.npz'))for k in d['arms']}
 return d,at,adj,ss,raw,models
def blind_features(folder,phase):
 d,at,adj,ss,raw,models=read_pred(folder,phase)
 nat=models['native']['coords_3bead'][d['arms']['native']['j']]
 meas={s:observed_atoms(phase,d["templates"][s],at,v)for s,v in raw.items()}
 rows=[]
 def sample(arm,j,src,y,x,plddt,ptm,rank,conf):
  m=raw[src]['mask'];t=raw[src]['coords']
  direct=physical(x,at,adj)
  proxy=physical(complete(y,at),at,adj) if arm!='raw'else direct
  rows.append(dict(id=d['id'],L=d['L'],src=src,arm=arm,j=j,primary=int(rank==j),score=conf,plddt=plddt,ptm=ptm,n_rnafold=len(ss['p']),sat=pairsat(y,ss),nat_agreement=agree(t,nat,m),agreement=agree(t,y,m)))
  rows[-1].update({k:v for k,v in d['templates'][src].items()if k!='src'})
  rows[-1].update(direct);rows[-1].update({'proxy_'+k:v for k,v in proxy.items()})
  obs,keep=meas[src];rows[-1].update(audit(obs if arm=='raw'else x,keep,adj,at,raw[src]))
 for src,p in raw.items():
  sample('raw',0,src,p['coords'],p['full'],None,None,0,None)
  for name,f in models.items():
   if name!='native'and not name.startswith(src+'__'):continue
   for j,y in enumerate(f['coords_3bead']):
    sample(name.split('__')[-1],j,src,y,f['full'][j],float(f['plddt'][j]),float(f['ptm'][j]),d['arms'][name]['j'],float(f['ranking_score'][j]))
 return rows
def indexer(pred,src,arm,j):
 d,at,adj,ss,raw,models=pred
 if arm=='raw':return raw[src]['coords']
 return models[arm if arm=='native'else src+'__'+arm]['coords_3bead'][j]
