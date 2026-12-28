from eval_shared import *
from sklearn.metrics import average_precision_score,roc_auc_score
def measure(y,p,c):
 y=y.astype(bool);c=c.astype(bool)
 n=int(y.sum());tt=int(c.sum());tp=int((c&y).sum())
 pr=tp/max(1,tt);rec=tp/max(1,n)
 return dict(n_pairs=len(y),n_pos=n,prev=n/max(1,len(y)),n_pred=tt,tp=tp,prec=pr,rec=rec,f1=2*tp/max(1,n+tt),ap=float(average_precision_score(y,p))if n else None,auc=float(roc_auc_score(y,p))if 0<n<len(y)else None)
def main():
 D=val();folder=Path('ts14k_val39_2d')
 rows=[];groups=defaultdict(list)
 for k,x in D.items():
  assert active()
  d=folder/k;n=x['length']
  cww=np.load(d/'p_cww.npy').astype('f4');coarse=np.load(d/'p_c3.npy').astype('f4')
  nc=coarse[:,:,0];nc=(nc+nc.T)*.5
  aux=np.load(d/'p_lw18.npy')[:,:,1:].max(-1).astype('f4')
  mw=np.load(d/'cww_mw045.npy')
  predc=np.zeros((n,n),bool);predc[mw[:,0],mw[:,1]]=True
  fold=np.load(d/'rnafold_bpp.npy').astype('f4');bp=np.load(d/'bpfold.npy').astype('f4')
  assert cww.shape==bp.shape==fold.shape==aux.shape==nc.shape==(n,n)
  valid=np.isfinite(x['coords_3bead'][:,2]).all(1)
  for label,method,prob,pred in [('bp_cww','ts_cww',cww,predc),('bp_nc','ts_nc',nc,nc>=.5),('bp_nc','max_lw17',aux,aux>=.5),('bp_cww','RNAfold',fold,fold>=.5),('bp_cww','BPfold_cache',bp,bp>=.9)]:
   truth=x[label].astype('i4').reshape(-1,2);y=np.zeros((n,n),bool)
   assert ((truth[:,1]-truth[:,0])>=3).all()
   y[truth[:,0],truth[:,1]]=True
   ii,jj=np.triu_indices(n,3)
   for scope in ('resolved','full'):
    use=(valid[ii]&valid[jj])if scope=='resolved'else np.ones(len(ii),bool)
    i,j=ii[use],jj[use];a,b,c=y[i,j],prob[i,j],pred[i,j];assert int(a.sum())==len(truth)
    rank=np.argsort(-b,kind='stable')
    z=measure(a,b,c)
    rows.append(dict(id=k,L=n,scope=scope,labels=label,method=method,**z,precision_at_L=float(a[rank[:n]].mean()) if len(a) else None,precision_at_L2=float(a[rank[:n//2]].mean()) if len(a) else None))
    groups[(scope,method)].append((a,b,c))
 summary={}
 for (scope,m),arr in groups.items():
  part=[r for r in rows if r['scope']==scope and r['method']==m]
  assert len(part)==len(arr)==39
  pooled=measure(*[np.concatenate(v)for v in zip(*arr)])
  macro=means(part,['ap','auc','prec','rec','f1','precision_at_L','precision_at_L2'])
  summary.setdefault(scope,{})[m]=dict(n_queries=len(part),n_pos_queries=sum(r['n_pos']>0 for r in part),micro=pooled,macro=macro)
  log(scope,m,'F1, AP, macro AP',pooled['f1'],pooled['ap'],macro['ap'])
 idx=readtsv(folder/'index.tsv')
 summary.update(utc=now(),gt='Geometry-derived proxy, representative chain, not class-specific annotation. i<j, j-i>=3. Primary mask both resolved C1. Full mask secondary. Macro AP excludes empty truth. Macro F1 includes zeros.',cuts={'ts_cww':'native max-weight matching >=.45','ts_nc':.5,'max_lw17':.5,'RNAfold':.5,'BPfold_cache':.90},note='BPfold precomputed score scale, source provenance and supervision cutoff unverified. Auxiliary only. nc_H/nc_S and directional LW18 individual labels unavailable.',bp_cache=load(folder/'ss_sources.json'),max_length=max(int(r['L']) for r in idx),peak_MiB=max(float(r['peak_alloc_mib'])for r in idx),max_lw_transpose_error=max(float(r['lw18_transpose_max_abs'])for r in idx),max_c3_asymmetry=max(float(r['coarse_asym'])for r in idx))
 tsv(folder/'per_query_2d.tsv',rows)
 for p in (folder,Path('.')):dump(p/'ts14k_val39_2d_audit.json',summary)
if __name__=='__main__':main()
