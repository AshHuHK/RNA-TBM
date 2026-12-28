from mcommon import *
R=Path('reranker_refit')
model=load(R/'pairridge.json')
dev=load(R/'dev_queries.json');grid=load(R/'grid_candidates.json');rows=load(R/'fit_data.json')
D=load('meta/deny.json');pool=load('meta/input_pool.json')
gridinfo=load(R/'grid.json')
A=np.array(gridinfo['ret_by_query']).mean(0);j=int(np.argmin(A))
B=np.array(gridinfo['ri_by_query'])[:,j].mean(0)
P=np.array([x[0]for x in gridinfo['pp_by_query']]).mean(0)
S0=np.array([x[0]for x in gridinfo['pair_by_query']]).mean(0)
p=gridinfo['retrieval'][j]|dict(ri=gridinfo['ri'][int(np.argmin(B))],pp=gridinfo['pp'][int(np.argmin(P))])|gridinfo['pair'][int(np.argmin(S0))]
assert p==gridinfo['choice']
keys=model['keys'];x=np.array([[[f[k] for k in keys]for f in r['features']]for r in rows])
err=np.array([[z[3] for z in r['rmsd']]for r in rows]);f=np.array([r['fold']for r in rows])
assert x.shape==(60,32,15)and err.shape==(60,32)
assert np.isfinite(x).all() and np.isfinite(err).all()
x=x-x.mean(axis=1,keepdims=True);y=-np.log1p(err);y=y-y.mean(axis=1,keepdims=True)
def fit(mask,rho):
 X=x[mask].reshape(-1,15);Y=y[mask].reshape(-1)
 sd=np.maximum(.025,X.std(0));A=X/sd
 # Independent augmented least-squares solution.
 beta=np.linalg.lstsq(np.vstack((A,np.sqrt(len(A)*rho)*np.eye(15))),np.r_[Y,np.zeros(15)],rcond=None)[0]
 return sd,beta
v=[]
for rho,rec in zip([.003,.03,.3,3.],load(R/'cv.json')['cv']):
 pred=np.empty_like(y)
 for k in range(5):
  scale,beta=fit(f!=k,rho)
  pred[f==k]=(x[f==k]/scale)@beta
 e=np.take_along_axis(err,(-pred).argsort(axis=1,kind='stable'),axis=1)
 val=np.mean(np.log1p(e[:,0])+.5*np.log1p(e[:,:4].min(1)))
 assert abs(val-rec['objective'])<1.e-9
 v.append((val,rho))
rho=min(v)[1];assert rho==model['rho']
sd,b=fit(np.ones(60,dtype=bool),rho)
diff=float(abs(b-model['coef']).max());assert diff<1.e-9
assert np.max(abs(sd-model['std']))<1.e-10
a={r['seq_sha256']for r in dev}
g={pool[t['row']]['seq_sha256']for r in grid for li in r['lists']for t in li}
t={pool[h['row']]['seq_sha256']for r in rows for h in r['candidates']}
assert not a&(g|t)
target={q['seq_sha256']for q in load('meta/queries.json').values()}
diags={key:len(ss&target)for key,ss in [('dev',a),('grid',g),('fit',t),('union',a|g|t)]}
assert all(not any(r['intersection'].values())for r in load(R/'overlap_audit.json').values())
result=dict(PDB_overlap=0,n_ridge_dev=60,n_grid_lists=360,n_fit_pairs=1920,canonical_sequence_intersections=diags,cv_objectives=v,reg=rho,alternative_solver_max_abs_diff=diff,grid=p)
save('REFIT_QC.json',result)
print(result)
