"""Exhaustive frozen alignment of every qualified pair. No top-k or normalization here."""
from engine import *
work=Path('work_align');work.mkdir(exist_ok=True)
lock=load(R/'LOCKED.json');params=lock['grid_choice']
def validate_lock():
 active()
 for f,h in lock['sha256'].items():assert digest(f)==h,f
 assert load('prior/mono_target.json')['count']==686
 assert all(not any(d['intersection'].values())for d in load(R/'overlap_audit.json').values())
def alignall(a):
 t0=time.time()
 q=prep(a,False,params['alpha']);js=q['js'];n=len(a['seq']);s=q['seq']
 M=np.full((len(js),n),-1,'i2')
 al=np.zeros(len(js),'i2');ma=al.copy();di=al.copy();us=al.copy()
 tier=np.zeros(len(js),'u1')
 qry=np.frombuffer(s.encode('ascii'),'u1')
 # Group by template sequence for reuse of pair-local, sequence-only evidence.
 groups=defaultdict(list)
 for t,j in enumerate(js):groups[units[j]].append((t,int(j)))
 for u,rows in groups.items():
  h=pre_u(q,u);ts=S[u];tbytes=np.frombuffer(ts.encode('ascii'),'u1')
  sp=h['base']+params['ri']*h['center']+params['pp']*h['pp']
  for i,j in rows:
   c,sk,adj=corridor(q,j,h)
   m=pairmap(q,j,sp,c,adj,params['stem'],params['pair'])
   ok=m>=0;ii=np.flatnonzero(ok);z=m[ii]
   assert (np.diff(z)>0).all() and (z<len(ts)).all()
   M[i]=m;al[i]=len(z)
   if not al[i]:continue
   direct=np.isfinite(A[j]['xyz'][z,2,0])
   ma[i]=((qry[ii]==tbytes[z])&(qry[ii]!=78)).sum()
   di[i]=direct.sum()
   us[i]=(direct&(qry[ii]!=78)&(tbytes[z]!=78)&(h['cos'][ii,z]>-1)).sum()
   tier[i]=1 if int(ma[i])*20<=19*int(al[i])and ts!=s else 2
 # Scores are independent per candidate. Sorting and medoid aggregation are deferred to the two separate tiers.
 z=dict(reasons=q['reasons'],eligible_rows=js.astype('i4'),pair_map=M,n_aligned=al,n_match=ma,n_direct=di,n_usable=us,tier=tier,components=q['z'][js],retrieval=retrieve(q,params))
 f=work/(a['key']+'.npz')
 np.savez_compressed(f,**z)
 return a['key'],len(js),int((tier==1).sum()),int((tier==2).sum()),int((us<2).sum()),time.time()-t0
if __name__=='__main__':
 validate_lock();family()
 Q=list(load('meta/queries.json').values())
 Q.sort(key=lambda a:(-a['L'],a['key']))
 print(now(),len(Q),flush=True)
 if sys.argv[1]=='probe':
  for i in [0,120,280,450,670,888,963]:print(alignall(Q[i]))
 else:
  workers=int(sys.argv[1]);tot=np.zeros(4,'i8');t=time.time()
  with mp.get_context('fork').Pool(workers)as pool:
   for i,r in enumerate(pool.imap_unordered(alignall,Q,1)):
    tot+=r[1:5]
    if i%15==0 or i==len(Q)-1:
     active();print(now(),i+1,tot,r[0][:4],round(r[-1],3),'elapsed',round(time.time()-t,2))
  assert tot[0]==1503912
  save('meta/classify.json',dict(n=len(Q),eligible=int(tot[0]),standard=int(tot[1]),high=int(tot[2]),fewer_than_two_usable=int(tot[3]),code=digest('classify.py'),lock=digest(R/'LOCKED.json')))
