from data import *
a=json.loads(Path('oracle_4layer_summary.json').read_text())
r=a['queries']
b=json.loads(Path('rinalmo_retrieval_vs_oracle.json').read_text())
ed={}
for s in ['rerank','recall_at_NW','recall_at_3D','same_template_register','within96_realign_and_reselect','mosaic','mosaic_join','date','nested_date']:
 ed[s]=np.array([h['gaps'][s] for h in r])
for name in ['pooled','maxsim','combo']:
 for k in ['1','4','96']:
  ed[f'seq_minus_{name}_NW_B{k}']=np.array([b['queries'][i]['seq']['nw'][k]['rmsd_3bead']-b['queries'][i][name]['nw'][k]['rmsd_3bead']for i in qids])
pdb,ix=np.unique([q['pdb_id'] for q in Q],return_inverse=True)
rng=np.random.default_rng(157)
z=rng.multinomial(len(pdb),np.full(len(pdb),1/len(pdb)),size=10000)[:,ix]
w=z/z.sum(1,keepdims=True)
ci={}
for name,x in ed.items():
 ci[name]=dict(mean=float(x.mean()),median=float(np.median(x)),improved=int((x>0).sum()),worse=int((x<0).sum()),cluster_ci95=np.quantile(w@x,[.025,.975]).tolist(),largest=[(qids[j],round(float(x[j]),4))for j in np.argsort(-x)[:6]])
 print(name,round(x.mean(),3),np.round(ci[name]['cluster_ci95'],3).tolist())
late={k:[qids[i]for i,h in enumerate(r)if A[ids.index(h['layers'][k]['tid'])]['release_date']>Q[i]['release_date']]for k in ['L1_rank1','L1_best96','L3','TMwinner_3D','nw_on_v961_tpl']}
late['L4_segments']=[qids[i] for i,h in enumerate(r)if h['mosaic_eligible']and any(A[ids.index(t)]['release_date']>Q[i]['release_date']for t in h['layers']['L4']['tid'].split('+'))]
print(late)
save('diagnostics.json',dict(cluster_unit='val PDB',n_pdb=len(pdb),replicates=10000,seed=157,paired_rmsd_ci=ci,train_after_query_picks=late,queries_earlier_than_last_template=sum(q['release_date']<max(x['release_date']for x in A)for q in Q)))
