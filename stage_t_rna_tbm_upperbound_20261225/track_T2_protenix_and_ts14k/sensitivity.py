"""Descriptive sensitivity analyses after opening scores. No new candidates, parameter fitting or reranking."""
from eval_shared import *
import networkx as nx
def geometries():
 D=val();a=readtsv('protenix_v05_val39_eval.tsv');rows=[]
 for r in a:
  k=r['id'];x=D[k];pred=np.load(Path('protenix_v05_preds')/k/'coords.npz')['coords_3bead'][int(r['ranking_j']),:,2]
  gt=next(ch['coords_3bead'][:,2] for ch in x['all_chains'] if ch['chain_id']==r['native_chain'])
  ok=np.isfinite(gt).all(1)
  def size(c):
   c=c[ok].astype('f8');return float(np.sqrt(np.var(c,axis=0).sum())),float(np.linalg.norm(c[:,None]-c[None],axis=-1).max())
  g1,g2=size(gt);p1,p2=size(pred)
  graph=nx.Graph();graph.add_edges_from(x['bp_cww'])
  upper=len(nx.max_weight_matching(graph,maxcardinality=True))
  rows.append(dict(id=k,L=len(pred),matched_chain=r['native_chain'],valid_C1=int(ok.sum()),coverage=float(ok.mean()),Rg_C1_gt=g1,Rg_C1_pred=p1,diameter_gt=g2,diameter_pred=p2,n_cww=len(x['bp_cww']),n_nc=len(x['bp_nc']),cww_max_matching=upper,cww_conflicted_residues=sum(d>1 for v,d in graph.degree())))
 tsv('posthoc_extent.tsv',rows)
 return dict(max_cww_matching=sum(r['cww_max_matching']for r in rows),n_cww=sum(r['n_cww']for r in rows),n_nc=sum(r['n_nc']for r in rows),cww_conflicts=sum(r['cww_conflicted_residues']for r in rows),low_coverage=[r['id']for r in rows if r['coverage']<.70],empty_cww=[r['id']for r in rows if not r['n_cww']],empty_nc=[r['id']for r in rows if not r['n_nc']])
def budgets():
 hits=readtsv('protenix3d_fold_search_hits.tsv')
 g=defaultdict(list)
 for h in hits:g[h['scope'],h['id'],h['arm']].append(h)
 out={};allrows=[]
 for scope,tag in [('prior',''),('cut2021','_cut2021')]:
  stats=[]
  for q in readtsv('protenix3d_fold_search_eval'+tag+'.tsv'):
   k=q['id'];z={a:g[scope,k,a]for a in ['geom','nw','same_nw']}
   assert all(len(t)==20 for t in z.values())
   r=dict(scope=scope,id=k,pdb=q['pdb'],L=int(q['L']),gate=q['gate'],**{j:float(q[j])for j in ('v961_ident','v961_rmsd','native_rmsd','gate_rmsd','hybrid4','diverse4_native','common_delta','geom_avg_cov','same_nw_avg_cov')})
   r['zero']=0.
   for n in [4,20]:
    f=lambda a,m:min(float(h['rmsd_3bead'])for h in z[a][:m])
    r['geom'+str(n)]=f('geom',n);r['nw'+str(n)]=f('nw',n)
    r['mix'+str(n)]=min(f('nw',n//2),f('geom',n//2))
    r['mix'+str(n)+'_overlap']=len({h['tid']for h in z['nw'][:n//2]}&{h['tid']for h in z['geom'][:n//2]})
   for j,key in enumerate(['geom_top4','nw_top4','geom_best20','nw_best20']):assert r[['geom4','nw4','geom20','nw20'][j]]==float(q[key])
   stats.append(r);allrows.append(r)
  out[scope]={}
  for k,rows in strata(stats).items():
   comparisons=[('mix4','nw4'),('mix20','nw20'),('mix20','geom20'),('hybrid4','nw4'),('diverse4_native','nw4'),('gate_rmsd','v961_rmsd'),('common_delta','zero'),('geom_avg_cov','same_nw_avg_cov')]
   out[scope][k]=dict(n=len(rows),gate_hybrid=sum(r['gate']=='hybrid'for r in rows),means=means(rows,['geom4','nw4','mix4','geom20','nw20','mix20','mix4_overlap','mix20_overlap','gate_rmsd','native_rmsd','hybrid4','diverse4_native']),diffs={a+'-'+b:delta(rows,a,b)for a,b in comparisons})
 tsv('posthoc_budget.tsv',allrows)
 return out
assert active();x=geometries();z=budgets()
dump('posthoc.json',dict(extent=x,budgets=z,note='Exploratory sensitivity computed from locked candidates only. Equal slots. Same-template duplicate slots are not backfilled.'))
log(x);log(z['prior']['all'])

