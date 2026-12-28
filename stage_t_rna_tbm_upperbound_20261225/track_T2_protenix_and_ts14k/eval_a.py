from eval_shared import *
def summary(rows):
 akeys=['v961_rmsd','native_rmsd','native_tm','native_lddt','plddt_rmsd','plddt_tm','plddt_lddt','best_rmsd','best_tm','best_lddt','max_tm','max_lddt','union1','union5']
 return dict(n=len(rows),means=means(rows,akeys),medians={k:float(np.median([r[k]for r in rows]))for k in akeys},native_wins=sum(r['native_minus_hist']<0 for r in rows),native_ties=sum(r['native_minus_hist']==0 for r in rows),best5_wins=sum(r['best_rmsd']<r['v961_rmsd']for r in rows),ranking_differs_plddt=sum(r['ranking_j']!=r['plddt_j']for r in rows),native_minus_hist=delta(rows,'native_rmsd','v961_rmsd'),union1_minus_hist=delta(rows,'union1','v961_rmsd'),union5_minus_hist=delta(rows,'union5','v961_rmsd'),native_win_5A=[r['id']for r in rows if r['native_minus_hist']<=-5],history_win_5A=[r['id']for r in rows if r['native_minus_hist']>=5])
def main():
 D=val()
 train=load_corpus('train_templates')
 dates={r['tid']:r['release_date']for r in train}
 rows=[];preds=[]
 for k,x in D.items():
  assert active();d=Path('protenix_v05_preds')/k;c=load(d/'done.json')
  xyz=np.load(d/'coords.npz')['coords_3bead']
  metrics=[]
  for j in range(5):
   z=mt.evaluate_prediction_against_query(xyz[j],x)
   assert np.isfinite(z['rmsd_3bead'])
   preds.append(dict(id=k,L=x['length'],**c['conf'][j],**z));metrics.append(z)
  r=reference(x);r['n_chains']=len(x['all_chains'])
  r['v961_tpl_date']=dates[r['v961_tpl']];r['v961_prior']=int(r['v961_tpl_date']<x['release_date'])
  a=c['ranking_j'];b=c['plddt_j'];w=min(range(5),key=lambda j:metrics[j]['rmsd_3bead'])
  r.update(ranking_j=a,plddt_j=b,best_j=w,ranking_score=c['conf'][a]['ranking_score'],plddt=c['conf'][a]['plddt'],ptm=c['conf'][a]['ptm'])
  for prefix,j in [('native',a),('plddt',b),('best',w)]:pack(r,metrics[j],prefix)
  r.update(max_tm=max(z['tm_c1']for z in metrics),max_lddt=max(z['lddt_c1']for z in metrics),union1=min(r['native_rmsd'],r['v961_rmsd']),union5=min(r['best_rmsd'],r['v961_rmsd']),native_minus_hist=round(r['native_rmsd']-r['v961_rmsd'],4),peak_mib=c['max_allocated_mib'])
  rows.append(r);log(k,r['native_rmsd'],r['best_rmsd'])
 assert len(rows)==39 and len(preds)==195
 tsv('protenix_v05_val39_eval.tsv',rows);tsv('protenix_v05_val39_samples.tsv',preds)
 out={k:summary(v) for k,v in strata(rows).items()}
 out.update(utc=now(),ranking='ranking_score primary, plddt sensitivity. best=lowest RMSD with associated TM/lDDT. max_tm/lddt are separate oracles.',reference='historical reported rank 1 only. No per-query historical TM or lDDT available.',history_not_prior=[r['id'] for r in rows if not r['v961_prior']],biggest_native_gains=[r['id'] for r in sorted(rows,key=lambda r:r['native_minus_hist'])[:6]],biggest_reference_gains=[r['id'] for r in sorted(rows,key=lambda r:-r['native_minus_hist'])[:6]])
 dump('protenix_v05_val39_summary.json',out)
 log('summary',out['all'])
if __name__=='__main__':main()
