"""M2 alignment. Every candidate is evaluated with its own sequence-local inputs."""
from mcommon import *
from functools import lru_cache
sys.path.append(str(Path(os.environ['T'])/'scripts'))
import tbm_geometry_ext as G,tbm_metrics as M
import ctypes as ct
import multiprocessing as mp
dp=ct.CDLL('./affine.so').affine
dp.argtypes=[ct.c_int]*3+[ct.c_char_p]*2+[ct.c_void_p]*2+[ct.c_float]*3+[ct.c_void_p]
dp.restype=ct.c_float
mt=M
def nw(s,t,path=False):
 m=np.empty(len(s),'i4')if path else None
 val=dp(0,len(s),len(t),s.replace('X','N').encode(),t.replace('X','N').encode(),None,None,1.,8.,.4,m.ctypes.data if path else None)
 return val/(len(s)+len(t)),m
def align(S):
 z=np.ascontiguousarray(S,dtype='f')
 m=np.empty(len(S),'i4')
 dp(1,*z.shape,None,None,z.ctypes.data,None,1.,8.,.4,m.ctypes.data)
 return m
def matrix(s,t):
 a=np.frombuffer(s.replace('X','N').encode(),dtype='u1')
 b=np.frombuffer(t.replace('X','N').encode(),dtype='u1')
 return np.where((a[:,None]==b)&(a[:,None]!=ord('N')),2.,-1.5).astype('f')
def unit(h):
 h=h.astype('f')
 return h/np.maximum(np.linalg.norm(h,axis=-1,keepdims=True),1e-10)

R=Path('reranker_refit')
A=load('meta/input_pool.json');den=load('meta/deny.json')
reject=np.zeros(len(A),'u2')
bits={'GLOBAL_RNA_DENY':1,'global_date':2,'length_gt738':4,'alphabet':8,'self':16,'late':32,'length_ratio':64,'geometry':128,'dev_component':256}
for a in A:
 for why in a['excluded']:reject[a['row']]|=bits[why]
obs=np.load('pool/observed.npy',mmap_mode='r',allow_pickle=False)
for r in load('pool/registry.json'):
 j=r['row'];a=A[j];assert not a['excluded']and r['pdb']==a['pdb']
 a.update(r)
 if r['reject']:reject[j]|=128;continue
 xyz=obs[r['offset']:r['offset']+a['length']]
 a.update(coords_3bead=xyz[:,:3],xyz=xyz,c1_cov=r['n_direct']/a['length'],bp_cww=np.array(r['bp_cww'],dtype='i4').reshape(-1,2))
assert sum(reject==0)==8205
pdbs=np.array([r['pdb']for r in A])
lens=np.array([r['length']for r in A])
dates=np.array([r['release_date']for r in A])
units=np.array([r.get('seq_index',-1)for r in A])
devdeny=np.ones(len(A),bool);devdeny[load(R/'split.json')['pool_rows']]=False
denyset=set(den['GLOBAL_RNA_DENY'])
assert all(a['pdb']not in denyset for a in A if not reject[a['row']])
def reasons(q,dev):
 s=q['seq'];p=q.get('target_pdb',q.get('pdb'));cut=q['query_cutoff']
 assert cut==min('2021-09-30',str(dt.date.fromisoformat(q['query_date'])-dt.timedelta(days=60)))
 r=reject.copy()
 r[pdbs==p]|=16
 r[dates>cut]|=32
 r[(lens*2<len(s))|(lens>2*len(s))]|=64
 if dev:r[devdeny&(reject==0)]|=256
 return r
H,means,maxes=ri_load()
@lru_cache(1)
def family():
 return {int(k):v for k,v in load('prior/rfam_pp.json')['hits'].items()}
def pp_rows(qi,eligible):
 db=family()
 ans={};fam={}
 for h in db.get(qi,[]):
  cols={c:(h['lo']+z,h['pp'][z])for z,c in enumerate(h['match_col'])if c>=0}
  for u in eligible:
   for t in db.get(u,[]):
    if t['accession']!=h['accession']:continue
    lst=[]
    for z,c in enumerate(t['match_col']):
     if c not in cols:continue
     i,p=cols[c];v=t['pp'][z]
     if min(p,v)>=.70:lst.append((i,t['lo']+z,(p*v)**2))
    fam[u]=max(fam.get(u,0.),min(1.,len(lst)/max(1,len(cols))))
    if lst:ans.setdefault(u,[]).extend(lst)
 return ans,fam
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

def prep(a,dev,alpha=.6):
 s=a['seq'];u=uid[s];L=len(s);rr=reasons(a,dev);js=np.flatnonzero(rr==0)
 assert (units[js]>=0).all()
 U,inv=np.unique(units[js],return_inverse=True)
 net=np.load('prior/mono/'+sha(s)+'.npz',allow_pickle=False);ts=net['ts'].astype('f');v=net['vienna'].astype('f');net.close()
 ap,fam=pp_rows(u,U)
 # No candidate-derived rescaling. All cosines and retrieval scores are pairwise.
 sim=.5*((means[U]*means[u]).sum(-1)+(maxes[U]*maxes[u]).sum(-1))
 vals=np.array([nw(s,S[i])[0]for i in U])
 z=np.zeros((len(A),3),'f8')
 z[js,0]=vals[inv];z[js,1]=sim[inv];z[js,2]=[fam.get(t,0.)for t in units[js]]
 return dict(key=a.get('key',a.get('template_id')),seq=s,h=unit(H[u]),pp=ap,ts=ts,v=v,e=pair2d(ts,v,alpha),js=js,reasons=rr,z=z,dev=dev)
def retrieve(q,p):
 js=q['js'];z=q['z'][js];L=len(q['seq'])
 score=z[:,0]+p['pool']*(z[:,1]-.5)+p['family']*z[:,2]-.06*abs(np.log(lens[js]/L))
 return score
def shortlist(js,score,limit,mask=None,deny=(),distinct_seq=True):
 used=set(deny);seqs=set();out=[]
 for i in np.argsort(-score,kind='stable'):
  if mask is not None and not mask[i]:continue
  j=int(js[i]);p=A[j]['pdb'];u=units[j]
  if p in used or distinct_seq and u in seqs:continue
  used.add(p);seqs.add(u);out.append(j)
  if len(out)==limit:break
 return out
@lru_cache(512)
def tplgraph(j):
 a=A[j];L=a['length'];b=a['bp_cww'].astype(int)
 adj=np.zeros((L,L),bool)
 if len(b):adj[b[:,0],b[:,1]]=True;adj|=adj.T
 return adj,G.extract_stem_blocks(L,b)

def pre_u(q,u):
 s=q['seq'];t=S[u]
 cos=q['h']@unit(H[u]).T
 centered=cos-.5*(cos.mean(1,keepdims=True)+cos.mean(0,keepdims=True))
 pp=np.zeros_like(cos)
 for a,b,w in q['pp'].get(u,[]):pp[a,b]=max(pp[a,b],w)
 return dict(cos=cos,center=centered,pp=pp,base=matrix(s,t))
def pre(q,j):
 assert not q['reasons'][j]
 return pre_u(q,units[j])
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

def direct(j,m):
 x=A[j]['coords_3bead'][m].copy()
 x[m<0]=np.nan
 return x,np.isfinite(x[:,2,0])
def dev_loss(j,m,tg):
 # All evaluation positions come from one isolated development chain. No imputed atoms.
 P,_=direct(j,m);Q=A[tg]['coords_3bead'];ok=np.isfinite(Q).all(-1)
 v=np.isfinite(P).all(-1)&ok
 if v.sum()<3:return 50.
 rms=M.kabsch_rmsd(P[v],Q[v])
 return float(np.sqrt((rms*rms*v.sum()+12.**2*(ok.sum()-v.sum()))/ok.sum()))
def features(q,j,m,h,sk,adj):
 p,mask=direct(j,m)
 ii=np.flatnonzero(m>=0);jj=m[ii];s=q['seq'];t=A[j]['seq']
 assert len(ii)>0
 i,k,w,st=q['e'];support=(m[i]>=0)&(m[k]>=0)
 exact=adj[m[i],m[k]]&support
 dist=np.linalg.norm(p[i,2]-p[k,2],axis=-1);vv=np.isfinite(dist)
 sat=safe(w[vv]@np.exp(-((dist[vv]-10.5)/3.5)**2),w.sum())
 viol=safe(w@((dist>18)|(dist<5)),w.sum())
 seqid=sum(s[a]==t[b]!='N'for a,b in zip(ii,jj))/len(ii)
 gap=np.diff(np.r_[-1,np.flatnonzero(mask),len(s)])-1
 steps=np.linalg.norm(np.diff(p[:,2],axis=0),axis=1)
 f=dict(nw_norm=float(q['z'][j,0]),seq_id=float(seqid),coverage=float(mask.mean()),rinalmo_aligned_mean_cos=float(h['cos'][ii,jj].mean()),rfam_soft_pp_support=float(h['pp'][ii,jj].sum()/len(s)),pair_geom_sat=sat,pair_bp_exact=safe(w@exact,w.sum()),pair_severe_viol=viol,stem_skeleton_cov=float(sk),pair_support_frac=safe(w@support,w.sum()),length_ratio=min(len(s),len(t))/max(len(s),len(t)),max_unmapped=float(gap.max()/len(s)),step_viol=safe(((steps>9)|(steps<3)).sum(),np.isfinite(steps).sum()),template_cov=float(A[j]['c1_cov']))
 return f,p
def medoid(pred):
 # Same-register overlap only. Missing atoms have zero weight and zero score contribution.
 X=np.array([p[:,2]for p in pred],dtype='d');n,L,_=X.shape
 if n<=1:return np.zeros(n)
 valid=np.isfinite(X).all(2);X=np.nan_to_num(X)
 a,b=np.triu_indices(n,1);d=M.rna_tm_d0(L);mat=np.zeros((n,n))
 def fitpair(p,g,w):
  w=w[:,:,None];w=w/np.maximum(w.sum(1,keepdims=True),1.e-20)
  x=(p*w).sum(1,keepdims=True);y=(g*w).sum(1,keepdims=True)
  u,s,vt=np.linalg.svd(((p-x)*w).swapaxes(1,2)@(g-y))
  u[:,:,-1]*=np.sign(np.linalg.det(u@vt))[:,None]
  delta=(p-x)@(u@vt)-(g-y)
  return (delta*delta).sum(-1)
 for z in range(0,len(a),96):
  i=a[z:z+96];j=b[z:z+96];p,g=X[i],X[j]
  overlap=valid[i]&valid[j];good=overlap.sum(1)>=3;val=np.zeros(len(p))
  for sl in [slice(None),slice(0,L//2+1),slice(L//2,None)]:
   w=np.zeros((len(i),L));w[:,sl]=overlap[:,sl]
   for step in range(4):
    r2=fitpair(p,g,w)
    val=np.maximum(val,(overlap/(1+r2/d**2)).mean(1))
    w=overlap/(1+r2/max(d,5.-step)**2)**2
  mat[i,j]=mat[j,i]=val*good
 return mat.sum(0)/(n-1)
def feature_score(model,f):
 x=np.array([f[k]for k in model['keys']])
 return float((x/np.array(model['std']))@np.array(model['coef']))
