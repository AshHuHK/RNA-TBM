from align3 import *
def unique(sequence,limit,used=None):
 if used is None:used=(set(),set())
 keys,pdbs=used;out=[]
 for j in sequence:
  j=int(j);p=A[j]['pdb_id']
  if units[j]in keys or p in pdbs:continue
  out.append(j);keys.add(units[j]);pdbs.add(p)
  if len(out)==limit:break
 return out
def order(values,valid):
 jj=np.flatnonzero(valid)
 return jj[np.argsort(-values[jj],kind='stable')]
def retrieval(z,sim,fam,n,weight,pw):
 # Z-score within valid range is avoided to keep scores invariant under the date filter.
 return z+weight*(sim-.5)+pw*fam-.06*abs(np.log(lens/n))
@lru_cache(1)
def dbdev():return load('rfdev_pp.json')
@lru_cache(1)
def rawh():
 # All rows are template embeddings; no validation data.
 return P.template_keys()
def pp_rows(db,key,a=0,b=100000):
 # Domain start and end in original query numbering.
 ans={};fam=np.zeros(len(ids),'f');domains=[]
 for h in db['queries'][key]:
  if min(h['hi'],b)<=max(h['lo'],a):continue
  f=h['accession']
  domains.append((max(0,h['lo']-a),min(h['hi'],b)-a,f,float(h['bit_score'])))
  cols={c:(h['lo']+z-a,h['pp'][z]) for z,c in enumerate(h['match_col'])if c>=0 and a<=h['lo']+z<b}
  for t in db['train'][f]:
   lst=[]
   for z,c in enumerate(t['match_col']):
    if c not in cols:continue
    i,p=cols[c];u=t['pp'][z]
    if min(p,u)>=.70:lst.append((i,t['lo']+z,(p*u)**2))
   for tid in t['tids']:
    j=idx[tid]
    fam[j]=max(fam[j],min(1.,len(lst)/max(1,len(cols))))
    if lst:ans.setdefault(j,[]).extend(lst)
 return ans,fam,domains
def edges(ts,v,alpha):
 p=alpha*ts+(1-alpha)*v
 i,j=np.where(np.triu(p,4)>=.15)
 w=p[i,j]
 k=np.argsort(-w)[:len(p)*2]
 return i[k],j[k],w[k]
def pair2d(ts,v,alpha):
 i,j,w=edges(ts,v,alpha)
 st=G.extract_stem_blocks(len(ts),list(zip(i.tolist(),j.tolist(),w.tolist())))
 return i,j,w,st
def makeq(q,h,ts,v,db,alpha,a=0,b=None):
 k=q['tid'];b=b if b is not None else q['length']
 ap,fam,domains=pp_rows(db,k,a,b)
 ts=ts[a:b,a:b].astype('f');v=v[a:b,a:b].astype('f')
 return dict(key=k,seq=q['seq'][a:b],h=unit(h[a:b]),raw=h[a:b],pp=ap,fam=fam,domains=domains,ts=ts,v=v,e=pair2d(ts,v,alpha),offset=a)
def getdev(q,alpha=.6,withpp=True):
 k=q['tid']
 z=np.load('dev2d/'+k+'.npz')
 db=dbdev()if withpp else {'queries':{k:[]}}
 return makeq(q,P.template(k),z['ts'],z['vienna'],db,alpha)
def compact_score(pred,j):
 g=A[j]['coords_3bead'];v=np.isfinite(pred).all(-1)&np.isfinite(g).all(-1)
 return float(M.kabsch_rmsd(pred[v],g[v]))
def tplgraph(j):
 a=A[j];L=a['length'];b=a['bp_cww'].astype(int)
 adj=np.zeros((L,L),bool)
 if len(b):adj[b[:,0],b[:,1]]=True;adj|=adj.T
 return adj,G.extract_stem_blocks(L,b)
def pre(q,j):
 s=q['seq'];t=A[j]['seq'];h=unit(P.template(ids[j]))
 cos=q['h']@h.T
 centered=cos-.5*(cos.mean(1,keepdims=True)+cos.mean(0,keepdims=True))
 pp=np.zeros_like(cos)
 for a,b,w in q['pp'].get(j,[]):pp[a,b]=max(pp[a,b],w)
 base=matrix(s,t)
 return dict(cos=cos,center=centered,pp=pp,base=base)
def corridor(q,j,h):
 adj,st=tplgraph(j)
 i,k,w,blocks=q['e']
 cor,sk=G.stem_skeleton_corridor_bonus(len(q['seq']),blocks,A[j]['length'],st,bonus_strength=1.)
 return cor,sk,adj
def pairmap(q,j,start,c,adj,wc,wp):
 e=q['e']
 x=A[j]['coords_3bead'][:,2,:]
 orig=start+wc*c
 m=align(orig)
 ii,kk,ww=e[:3]
 a=np.r_[ii,kk];b=np.r_[kk,ii];w=np.r_[ww,ww]
 for rep in range(2):
  valid=(m[b]>=0)&np.isfinite(x[m[b]]).all(1)
  if not valid.any():break
  u=a[valid];v=m[b[valid]]
  d2=((x[v,None]-x[None])**2).sum(-1)
  bonus=.62*adj[v]+.38*np.exp(-((np.sqrt(d2)-10.5)/3.5)**2)-.22*(d2>18**2)
  bonus=np.nan_to_num(bonus,nan=0.)
  sc=orig.copy()
  np.add.at(sc,u,(wp*w[valid,None]*bonus).astype('f'))
  m=align(sc)
 return m
def views(q,j,params):
 h=pre(q,j)
 sr=h['base']+params['ri']*h['center']
 sp=sr+params['pp']*h['pp']
 c,sk,adj=corridor(q,j,h)
 m0=align(h['base']);m1=align(sr);m2=align(sp)
 m3=pairmap(q,j,sp,c,adj,params['stem'],params['pair'])
 return [m0,m1,m2,m3],h,sk,adj
def safe(x,denom):return float(x/max(1e-8,float(denom)))
def pairphysics(pred,e,mask=None):
 i,k,w=e[:3]
 if mask is not None:w=w*(mask[i]&mask[k])
 d=np.linalg.norm(pred[i,2]-pred[k,2],axis=-1)
 return safe(w@np.exp(-((d-10.5)/3.5)**2),w.sum()),safe(w@((d>18)|(d<5)),w.sum())
def features(q,j,m,h,sk,adj,nw_score,p,mask):
 ii=np.flatnonzero(m>=0);jj=m[ii];s=q['seq'];t=A[j]['seq']
 i,k,w,st=q['e']
 support=(m[i]>=0)&(m[k]>=0)
 exact=adj[m[i],m[k]]&support
 cos=h['cos'][ii,jj];sat,viol=pairphysics(p,q['e'])
 seqid=sum(s[a]==t[b]!='X'for a,b in zip(ii,jj))/max(len(ii),1)
 gap=np.diff(np.r_[-1,np.flatnonzero(mask),len(s)])-1
 steps=np.linalg.norm(np.diff(p[:,2],axis=0),axis=1)
 lengths=min(len(s),len(t))/max(len(s),len(t))
 return dict(nw_norm=float(nw_score),seq_id=float(seqid),coverage=float(mask.mean()),rinalmo_aligned_mean_cos=float(cos.mean()),rfam_soft_pp_support=float(h['pp'][ii,jj].sum()/len(s)),pair_geom_sat=sat,pair_bp_exact=safe(w@exact,w.sum()),pair_severe_viol=viol,stem_skeleton_cov=float(sk),pair_support_frac=safe(w@support,w.sum()),paired_stem_mean=float(w.sum()/len(s)),length_ratio=lengths,max_unmapped=float(gap.max()/len(s)),step_viol=float(((steps>9)|(steps<3)).mean()),template_cov=float(A[j]['c1_cov']),log_length=float(np.log(len(s))))

def medoid(pred):
 # All pairwise TM-like scores, same register, 3 deterministic seeds and 3 weighted updates.
 # SVD batched explicitly, excluding each self-comparison. Pools already PDB-deduplicated.
 X=np.array([p[:,2] for p in pred],dtype='d')
 n,L,_=X.shape
 assert np.isfinite(X).all()
 a,b=np.triu_indices(n,1)
 d=M.rna_tm_d0(L)
 mat=np.zeros((n,n))
 def fitpair(p,g,w):
  w=w[:,:,None];w=w/w.sum(1,keepdims=True)
  x=(p*w).sum(1,keepdims=True);y=(g*w).sum(1,keepdims=True)
  u,s,vt=np.linalg.svd(((p-x)*w).swapaxes(1,2)@(g-y))
  u[:,:,-1]*=np.sign(np.linalg.det(u@vt))[:,None]
  delta=(p-x)@(u@vt)-(g-y)
  return (delta*delta).sum(-1)
 for z in range(0,len(a),96):
  i=a[z:z+96];j=b[z:z+96]
  p,g=X[i],X[j]
  val=np.zeros(len(p))
  for sl in [slice(None),slice(0,L//2+1),slice(L//2,None)]:
   w=np.zeros((len(i),L));w[:,sl]=1.
   for step in range(4):
    r2=fitpair(p,g,w);val=np.maximum(val,(1/(1+r2/d**2)).mean(1))
    w=1/(1+r2/max(d,5.-step)**2)**2
  mat[i,j]=mat[j,i]=val
 return mat.sum(0)/max(1,n-1)
def feature_score(model,f):
 x=np.array([f[k]for k in model['keys']])
 return float((x/np.array(model['std']))@np.array(model['coef']))
