from commonb import *
def read(path):
 with open(path)as f:return list(csv.DictReader(f,delimiter='\t'))
S=load('t5b_strict_pre2021_summary.json');verify('BLIND_T5B.sha256')
tab=read('t5b_per_query.tsv')
rows={(r['qid'],r['budget'],r['stage'],r['readout']):r for r in tab}
assert len(rows)==len(tab)==86*25*4
his={}
for r in read(T5/'t5_post22_per_query.tsv'):
 if r['stage']=='Reranker':his[r['qid'],r['budget'],r['readout']]=r['tid'],r['rmsd_3bead']
for r in read(T3/'t3_val39_per_query.tsv'):
 if r['scope']=='cut2021'and r['stage']=='Reranker' and r['selection']in ('rank1','best4'):his[r['qid'],r['budget'],'rank1'if r['selection']=='rank1'else 'best']=r['tid'],r['compact_rmsd_3bead']
assert len(his)==344
for (k,b,h),(t,v)in his.items():
 z=rows[k,b,'baseline.Reranker',h]
 assert z['tid']==t and float(v)==float(z['rmsd_3bead']),(k,b,h,t,v,z)
count=0;max_diff=0.
for c,g in S['cohorts'].items():
 keys=g['qids']
 pdb=[rows[k,'20','baseline.Reranker','rank1']['pdb']for k in keys];pp=sorted(set(pdb))
 ix=np.array([pp.index(j)for j in pdb]);n=len(pp)
 draws=np.random.default_rng(163).integers(n,size=(10000,n))
 den=np.bincount(ix)[draws].sum(1)
 for b,bb in g['budgets'].items():
  for h,ss in bb.items():
   def x(s):return np.array([float(rows[k,b,s,h]['rmsd_3bead'])for k in keys])
   for test,a in ss['paired'].items():
    l,r=test.split('->');diff=x(l)-x(r)
    t=a['rmsd_3bead']
    z=np.bincount(ix,diff)[draws].sum(1)/den
    dd=max(abs(diff.mean()-t['delta']),abs(np.percentile(z,2.5)-t['lo']),abs(np.percentile(z,97.5)-t['hi']))
    assert dd<1e-9;max_diff=max(max_diff,float(dd));count+=1
for p in Path('blindb').glob('*.json'):
 k=p.stem;z=load(p);s=z['budgets']['20']
 for f,m in [('swap','swap_only'),('strict','grid_branch')]:
  x=np.load(f+'_preds/'+k+'.npz')
  assert x['tid'].tolist()==s[m]['combo'][:4]
  assert np.isfinite(x['coords_3bead']).all() and np.all(x['per_res_confidence'][~x['mapped_mask']]==0)
  assert x['coords_3bead'].shape==(4,z['length'],3,3)
  assert np.isfinite(x['per_res_confidence']).all()and np.all(np.diff(x['rerank_score'])<=0)
 for b,rec in z['budgets'].items():
  for f in ['dual','seq','grid_dual','grid_seq']:
   assert len(rec[f])==len({A[idx[t]]['pdb_id']for t in rec[f]})==int(b)
   assert all(A[idx[t]]['release_date']<='2021-09-30' for t in rec[f])
out=dict(rows=len(rows),replayed_intervals=count,max_error=max_diff,baseline_tid_rmsd_replays=len(his),top4_npz=172,pass_all=True)
save('QC.json',out);print(out)
