"""Proof checks for tm_mode=1: full-table recurrence independent of C++, LAPACK SVD and degeneracies."""
import numpy as np
import json,sys,hashlib,collections
from pathlib import Path
from scalar_tm1 import run,compare_six,compact,check,DIR
import dev54_usalign as dev
sys.path.insert(0,str(DIR.parent))
from wave1b_check import shapes
def independent_dp(x,y,scale):
 # Full table FP32 on anti-diagonals. Keep the three state predecessors separately.
 n,m=len(x),len(y);neg=np.float32(-1.e12);g=np.float32(.6)
 h=np.zeros((n+1,m+1),'f4');down=np.full_like(h,neg);across=down.copy()
 src=np.zeros(h.shape,'u1');dv=np.zeros(h.shape,bool);dh=dv.copy()
 delta=(x[:,None,:]-y[None,:,:])**2
 val=1./(1.+((delta[:,:,0]+delta[:,:,1])+delta[:,:,2])*scale)
 check(val.dtype==np.float32,'dtype')
 for z in range(2,n+m+1):
  i=np.arange(max(1,z-m),min(n,z-1)+1);j=z-i
  dv[i,j]=down[i-1,j]>=h[i-1,j]-g
  dh[i,j]=across[i,j-1]>=h[i,j-1]-g
  down[i,j]=np.maximum(down[i-1,j],h[i-1,j]-g)
  across[i,j]=np.maximum(across[i,j-1],h[i,j-1]-g)
  options=np.stack([h[i-1,j-1]+val[i-1,j-1],down[i,j],across[i,j]])
  h[i,j]=np.max(options,axis=0);src[i,j]=np.argmax(options,axis=0)
 k=int(np.argmax(np.r_[h[n,1:],h[1:n,m]]))
 i,j=(n,k+1) if k<m else (k-m+1,m)
 result=(i,j,h[i,j]);state=0;path=np.full(n,-1,'i4')
 while i*j>0:
  if state==0:state=int(src[i,j])
  if state==1:state=1 if dv[i,j] else 0;i-=1
  elif state==2:state=2 if dh[i,j] else 0;j-=1
  else:i-=1;j-=1;path[i]=j
 return result,path
def lapack(x,y,scale,den):
 w=np.ones(len(x));result=[]
 for _ in range(4):
  w=w/w.sum();a=w@x;b=w@y
  h=((x-a)*w[:,None]).T@(y-b)
  u,s,vt=np.linalg.svd(h);eps=max(s[0],1.)*1e-10
  if s[1]<=eps:return result
  if np.linalg.det(u@vt)<0:
   if s[2]>eps and s[1]-s[2]<=eps:return result
   u[:,-1]*=-1
  err=(x-a)@(u@vt)+b-y
  inv=1./(1.+(err*err).sum(1)*float(scale));w=inv**2
  result.append(float(inv.sum()/den))
 return result
def independent_rounds(key,z,x,y):
 a,ix=compact(x);b,iy=compact(y)
 trials=0;replayed=0;worst=0.
 for k in np.flatnonzero(z['steps']['active']):
  step=z['steps'][k];rnd=z['rounds'][k]
  if k==0 or int(step['iter'])>0 or k==18:
   if k==0:xp=a
   else:
    prev=z['steps'][z['base'] if k==18 else k-1]['pose'].reshape(4,3)
    src=a.astype('d')
    xp=(((src[:,0,None]*prev[:3,0]+src[:,1,None]*prev[:3,1])+src[:,2,None]*prev[:3,2])+prev[3]).astype('f4')
   (i,j,score),path=independent_dp(xp,b,z['scale'])
   check((i,j)==(rnd['end_i'],rnd['end_j']) and score.tobytes()==step['dp'].tobytes() and path.tobytes()==z['maps'][k].tobytes(),'independent DP',key,k)
   replayed+=1
  p=z['maps'][k];valid=p>=0
  if rnd['trials']==4:
   scores=lapack(a[valid].astype('d'),b[p[valid]].astype('d'),z['scale'],z['den'])
   check(len(scores)==4,'SVD rank',key,k)
   delta=float(np.max(np.abs(np.array(scores)-rnd['scores'])))
   worst=max(worst,delta)
   check(delta<1.e-9,'LAPACK',key,k,delta)
   trials+=4
 return dict(dp_endpoint_path_bit_checks=replayed,lapack_irls_steps=trials,max_abs_lapack_difference=worst)
def main():
 counts=collections.Counter();results=[]
 for n in range(3):
  for a,b in [(n,8),(8,n)]:
   try:run(np.zeros((a,3)),np.zeros((b,3)))
   except ValueError as e:check(str(e)=='too_few');counts['invalid_rejected']+=1
   else:raise RuntimeError('short accepted')
 rng=np.random.default_rng(241)
 core=rng.normal(size=(8,3)).astype('f4')
 rows=shapes()+[('tie_bottom_smallest',np.zeros((5,3)),np.zeros((11,3))),
    ('tie_bottom_beats_right',np.zeros((11,3)),np.zeros((5,3))),
    ('free_right',np.vstack([core,core+200]),core),('free_left',np.vstack([core+200,core]),core),
    ('free_bottom',core,np.vstack([core,core+200])),('free_top',core,np.vstack([core+200,core])),
    ('interior_gap',core,np.vstack([core[:4],core+300,core[4:]]))]
 d,p=dev.load();idx={q['tid']:q['pool_row_id'] for q in d['queries']}
 table=compare_six()
 old=json.loads((DIR.parent.parent/'codex1_gpu0_search3d_v2/dev54_search3d_v2_results.json').read_bytes())
 ex={v['tid']:v['exhaustive'] for v in old['queries']}
 for q in table:
  k=q['tid'];i=q['row']
  x=p[idx[k]]['coords_3bead'][:,2];y=p[i]['coords_3bead'][:,2]
  rows.append((k,x,y))
  e=ex[k];winner=e['top4_rows'][0];best=max(e['fine_tm'])
  check(q['legacy']==e['fine_tm'][e['rows'].index(i)],'legacy score')
  q.update(legacy_exhaustive_top1_row=winner,legacy_exhaustive_top1_score=best,original_template_length=len(y),
           observed_template_length=len(compact(y)[0]),tm1_matches_4dp=bool(abs(q['spec_delta'])<.00005),
           legacy_spec_matches_pair=bool(abs(q['legacy_spec']-q['legacy'])<.00005),
           legacy_spec_matches_max=bool(abs(q['legacy_spec']-best)<.00005))
 for key,x,y in rows:
  n,m=len(compact(x)[0]),len(compact(y)[0]);z=run(x,y,den=n);coarse=run(x,y,False,den=n)
  st=z['steps'];rd=z['rounds'];path=z['maps']
  check(st[:18].tobytes()==coarse['steps'][:18].tobytes() and path[:18].tobytes()==coarse['maps'][:18].tobytes(),'prefix')
  check(st[:18]['active'].all() and z['base']==coarse['best'] and st[z['best']]['tm']>=st[z['base']]['tm'],'incumbent')
  check(int(np.argmax(np.where(st['active'],st['tm'],-1.)))==z['best'],'tie')
  for a in np.flatnonzero(st['active']):
   r=rd[a];s=st[a];P=path[a];i=int(r['end_i']);j=int(r['end_j']);isvalid=P>=0;v=P[isvalid]
   check(i==n or j==m,'endpoint');check(1<=i<=n and 1<=j<=m and np.all(P[i:]==-1),'tails')
   check(np.all(np.diff(v)>0) and np.all(v<j) and len(v)==s['matched'],'map')
   u=int(r['trials'])
   if u:
    w=int(np.argmax(r['scores'][:u]));check(w==r['winner'] and s['tm']==r['scores'][w],'winner')
    counts['best_before_last']+=int(w<u-1)
   else:check(r['winner']==-1 and r['stopped'] in [1,2,3,4],'degenerate')
   if u<4:counts['early_stop']+=1
   mat=s['pose'].reshape(4,3);check(abs(np.linalg.det(mat[:3])-1.)<1e-9,'rotation')
   left=np.asarray(x,'f4')[z['ix'][isvalid]].astype('d');right=np.asarray(y,'f4')[z['iy'][v]].astype('d')
   residual=left@mat[:3].T+mat[3]-right
   replay=(1./(1.+(residual**2).sum(1)*float(z['scale']))).sum()/n
   check(abs(replay-s['tm'])<1.e-10,'pose/path pairing')
   counts['iterations']+=1;counts['weighted_fits']+=u
  counts['valid']+=1
  if key in ['free_right','free_bottom','tie_bottom_smallest','tie_bottom_beats_right']:
   goal={'free_right':(8,8),'free_bottom':(8,8),'tie_bottom_smallest':(5,5),'tie_bottom_beats_right':(11,5)}[key]
   check((rd[0]['end_i'],rd[0]['end_j'])==goal,'edge order',key)
  if key=='free_left':check(np.all(path[0,:8]==-1) and np.all(path[0,8:]==np.arange(8)),'left start')
  if key=='free_top':check(np.all(path[0]==np.arange(8)+8),'top start')
  if key=='interior_gap':check(np.array_equal(path[0],np.r_[0:4,12:16]),'interior gap')
  if key in ['tie_bottom_smallest','tie_bottom_beats_right']:
   check(np.isfinite(st['tm']).all() and int(rd[0]['stopped'])==2,'zero variance')
  detail={}
  if key in idx or key.startswith(('free_','tie_','interior_')):
   detail=independent_rounds(key,z,x,y)
   counts['numpy_full_dp_checks']+=detail['dp_endpoint_path_bit_checks'];counts['numpy_svd_steps']+=detail['lapack_irls_steps']
  sig=hashlib.sha256(st.tobytes()+path.tobytes()+rd.tobytes()).hexdigest()
  results.append(dict(case=key,n=n,m=m,base=z['base'],best=z['best'],all_rounds_sha=sig,**detail))
  print(key,counts['valid'],flush=True)
 out=dict(mode=1,spec_sha=dev.sha(DIR.parents[1]/'audit/WAVE1A_DIAGNOSTIC_AND_WAVE1B_SPEC.md'),source_sha=dev.sha(DIR/'scalar_tm1.cpp'),
      library_sha=dev.sha(DIR/'libscalar_tm1.so'),counts=counts,contract_selftest_pass=True,
      normalization='n finite matching legacy ABI; six examples additionally show full query normalization using original n for scale and TM denominator',
      convention='binary32 free-end DP bottom then right, f64 weight/sum normalized before centering, x*(y*w), strict best of 4. If no successful fit, retain input and score same path. Coarse seeds unweighted; geometry duplicate suppression within additional fragments.',
      examples_match_4dp=sum(q['tm1_matches_4dp'] for q in table),example_values_reproduced=all(q['tm1_matches_4dp'] for q in table),
      anomalies='Section 2 legacy examples on final three rows are per-query maxima, not the stated pairs. Section 3 implementation audited independently. No tuning or substitution.',
      pairs=table,cases=results)
 (DIR/'scalar_tm1_selftest.json').write_text(json.dumps(out,sort_keys=True,indent=1)+'\n')
 print(counts)
if __name__=='__main__':main()
