from fold import *
from scipy.optimize import minimize
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
def trigger(q,one,rule):
 n=len(q['seq']);a,b,w,_=q['e'];m=min(rule['min_side'],n//2)
 if n<2*rule['min_side']:return None,'short'
 def cross(c):return (a<c)&(b>=c)
 def suitable(c):return rule['min_side']<=c<=n-rule['min_side']
 intervals=sorted(q['domains'])
 choices=[]
 for i,x in enumerate(intervals):
  for y in intervals[i+1:]:
   if x[1]<=y[0]and x[2]!=y[2]:
    c=(x[1]+y[0])//2
    if suitable(c):choices.append((-(x[3]+y[3]),c))
 if choices:return min(choices)[1],'two_rfam'
 bad=np.convolve(one['cos']*one['mask'],np.ones(9)/9,mode='same')<rule['cos_low']
 starts=np.flatnonzero(np.diff(np.r_[0,bad.astype(int),0])==1)
 stops=np.flatnonzero(np.diff(np.r_[0,bad.astype(int),0])==-1)
 for x,y in zip(starts,stops):
  if y-x<rule['bad_run']:continue
  for c0 in (x,y):
   if c0==0 or c0==n:continue
   for c in range(c0-4,c0+5):
    if not suitable(c)or (w[cross(c)]>=.5).any():continue
    choices.append((float(w[cross(c)].sum())+.03*abs(c-c0),c))
 if choices:return int(min(choices)[1]),'local_gap'
 return None,'no_trigger'
def segments(meta,q,src,cut,legal,config):
 p=config['align'];model=config['ridge'];choices=[]
 for a,b in ((0,cut),(cut,len(q['seq']))):
  sq=makeq(meta,q['raw'],q['ts'],q['v'],P.db(),p['alpha'],a,b)
  f=localfold(src,a,b,config)
  v=valid_range(b-a)&legal
  z,sim=score1d(sq['seq'],sq['raw'],v)
  values=retrieval(z,sim,sq['fam'],b-a,p['pool'],p['family'])
  js=unique(order(values,v),config['mosaic']['segment_k'])
  if len(js)<2:return None
  cand=[one_template(sq,f,j,p,z[j])for j in js]
  _,scores,_=rate(cand,model,f)
  choices.append([(cand[i],float(scores[i]))for i in np.argsort(-scores)])
 pairs=[(i,j,x,y)for i,(x,_)in enumerate(choices[0])for j,(y,_)in enumerate(choices[1])if A[x['j']]['pdb_id']!=A[y['j']]['pdb_id']and units[x['j']]!=units[y['j']]]
 if not pairs:return None
 _,_,x,y=min(pairs,key=lambda z:(sum(z[:2]),z[0]))
 return x,y
def pose(x,y,q,fold,cut,original,rule):
 X=x['coords'].astype('d');Y=y['coords'].astype('d')
 ref=fold['x'];n=len(ref)
 l=X[:,2];r=Y[:,2];anchor=l[-1]
 # Initialization uses a common predicted reference, converted back to the left template frame.
 R1,t1=fit(l,ref[:cut]);R2,t2=fit(r,ref[cut:])
 B=R2@R1.T
 v0=r[0]@B+(t2-t1)@R1.T-anchor
 def normalize(x):return x/max(np.linalg.norm(x),1.e-9)
 axis=normalize(l[-1]-l[-2])
 # Stratified landmarks for the layout loss, full cross-block sterics.
 il=np.unique(np.linspace(0,len(l)-1,20).round().astype(int))
 ir=np.unique(np.linspace(0,len(r)-1,20).round().astype(int))
 prob=fold['pl']/fold['pl'].sum()
 ds=0
 for i,p in enumerate(prob):
  h=fold['t'][i]
  ds+=p*np.linalg.norm(h[il,None]-h[cut+ir][None],axis=-1)
 ii,jj,w,_=q['e'];cross=(ii<cut)&(jj>=cut);u=ii[cross];v=jj[cross]-cut;cw=w[cross]
 def sat(a,b):
  if not len(cw):return 1.
  return float(cw@np.exp(-((np.linalg.norm(a[u]-b[v],axis=1)-10.5)/3.5)**2)/cw.sum())
 origsat=sat(original[:cut,2],original[cut:,2])
 def layout(a,b):return float(np.mean(np.log1p(((np.linalg.norm(a[il,None]-b[ir][None],axis=-1)-ds)/8.)**2)))
 origdist=layout(original[:cut,2],original[cut:,2])
 tree=cKDTree(X.reshape(-1,3));ctree=cKDTree(l)
 def compute(z,base):
  rot=base@Rotation.from_rotvec(z[:3]).as_matrix()
  tran=anchor+z[3:]-r[0]@rot
  return rot,tran
 def info(z,base):
  rot,tran=compute(z,base)
  right=Y@rot+tran
  h=right[:,2]
  bond=np.linalg.norm(right[0]-X[-1],axis=1)
  # Compare the angle across the seam to local segment directions.
  a0=normalize(h[0]-anchor)
  b0=normalize(h[1]-h[0])
  turn=float(max(0.,-.35-axis@a0)**2+max(0.,-.35-a0@b0)**2)
  d=tree.query(right.reshape(-1,3),workers=1,distance_upper_bound=3.4)[0]
  cd=ctree.query(h,workers=1,distance_upper_bound=5.)[0]
  clash=float(np.sum(np.maximum(0.,3.4-d)**2)+np.sum(np.maximum(0.,5.-cd)**2))
  dm=layout(l,h);pair=sat(l,h)
  loss=18*(bond[2]-5.85)**2+4*(bond[1]-5.85)**2+.2*(bond[0]-6.)**2+4*turn+1.5*clash+(1+4*fold['blend'])*dm+5*(1-pair)
  return float(loss),dict(seam_c1=float(bond[2]),seam_c4=float(bond[1]),min_bead=float(min(3.4,d.min())),min_c1=float(min(5.,cd.min())),layout=dm,sat=pair,old_sat=origsat,old_layout=origdist)
 tested=[]
 for i,vv in enumerate([normalize(v0),axis,normalize(normalize(v0)+axis)]):
  base=B@Rotation.from_rotvec(vv*2*np.pi*i/3).as_matrix()
  z=np.r_[np.zeros(3),5.85*vv]
  opt=minimize(lambda a:info(a,base)[0],z,method='L-BFGS-B',options=dict(maxiter=55,ftol=1e-7,maxls=15))
  loss,stats=info(opt.x,base);R,t=compute(opt.x,base)
  good=bool(5.5<=stats['seam_c1']<=6.2 and 4.5<=stats['seam_c4']<=7. and stats['min_bead']>=rule['min_bead'] and stats['min_c1']>=rule['min_c1'] and stats['sat']+1.e-7>=origsat and (not fold['gate'] or stats['layout']<=origdist))
  tested.append((not good,loss,R,t,stats))
 bad,loss,R,t,stats=min(tested,key=lambda z:z[:2])
 return R,t,{**stats,'accepted':not bad,'loss':loss,'R':R.tolist(),'t':t.tolist()}
def try_mosaic(meta,q,src,f,top,legal,config,cache):
 rule=config['mosaic'];cut,why=trigger(q,top,rule)
 if cut is None:return dict(cut=None,trigger=why,accepted=False),None
 if cut not in cache:cache[cut]=segments(meta,q,src,cut,legal,config)
 if cache[cut]is None:return dict(cut=cut,trigger=why,accepted=False,reason='too few distinct templates'),None
 x,y=cache[cut];R,t,stats=pose(x,y,q,f,cut,top['coords'],rule)
 details=dict(cut=cut,trigger=why,**stats,left=ids[x['j']],right=ids[y['j']],left_map=x['maps'][4].tolist(),right_map=y['maps'][4].tolist())
 if not stats['accepted']:return details,None
 return details,dict(coords=np.vstack([x['coords'],y['coords']@R+t]).astype('f'),mask=np.r_[x['mask'],y['mask']],conf=np.r_[x['conf'],y['conf']],tid=ids[x['j']]+'+'+ids[y['j']])
