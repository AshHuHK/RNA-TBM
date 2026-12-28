from evaluate3 import *
from collections import defaultdict
import csv
def checks(q):
 k=q['tid'];ev=load('evaluation/'+k+'.json');rec=load('blind/'+k+'.json')
 n=0;maximum=0
 for folder,scope,stage,b in [('t3_best_pure_tbm_preds','prior','BlindMosaic2','40'),('cut2021_preds','cut2021','BlindMosaic2','40')]+[(f't3_rerank_controls/{sc}_{bn}',sc,'Reranker',bn) for sc in ['prior','cut2021']for bn in ['20','40']]:
  z=np.load(Path(folder)/(k+'.npz'));tags=z['tid'];scores=z['rerank_score'];coords0=z['coords_3bead'];mask=z['mapped_mask']
  assert len(tags)==4 and np.all(np.diff(scores)<=0)and np.isfinite(coords0).all()and np.isfinite(z['per_res_confidence']).all()
  actual=[];bucket=rec['pools'][scope]['budget'][b];ek=ev['scores'][scope]
  for i,t in enumerate(tags):
   a=M.evaluate_prediction_against_query(coords0[i],q,mask[i])
   if z['is_mosaic'][i]:old=ek['mosaic'][b]['compact']
   else:
    assert bucket['combo'][i]==t
    old=ek['templates'][t][4]['compact']
   check(old,a)
   for name in ['rmsd_3bead','rmsd_mapped_3bead','tm_c1','lddt_c1','coverage']:
    maximum=max(maximum,abs(old[name]-a[name]))
   n+=1;actual.append(a['rmsd_3bead'])
  for sel,x in [('rank1',actual[0]),('best4',min(actual))]:
   row=tab[k,scope,b,stage,sel]
   assert x==float(row['compact_rmsd_3bead'])
 return n,maximum
if __name__=='__main__':
 config,Q=activate()
 tab={(r['qid'],r['scope'],r['budget'],r['stage'],r['selection']):r for r in csv.DictReader(open('t3_val39_per_query.tsv'),delimiter='\t')}
 assert len(tab)==39*4*11*3
 with mp.get_context('fork').Pool(4) as p:out=p.map(checks,sorted(Q,key=lambda q:-q['length']),1)
 print('replay',sum(n for n,_ in out),max(z for n,z in out))
 d=load('train_dev.json');kept={idx[t]for t in d['kept']}
 keepseq=set(units[list(kept)])
 # Independent bitset LCS upper bound on global exact matches across the split.
 worst=0;tested=0;viol=0
 for q in d['dev']:
  a=q['seq'];masks={c:sum((1<<i)for i,x in enumerate(a)if x==c)for c in 'ACGUX'}
  assert all(A[j]['pdb_id']!=q['pdb_id']for j in kept)
  for u in keepseq:
   t=seqs[u]
   if min(len(a),len(t))*100<85*max(len(a),len(t)):continue
   mask=0
   for c in t:
    x=mask|masks[c];mask=x&~(x-((mask<<1)|1))
   ident=mask.bit_count()/min(len(a),len(t))
   worst=max(worst,ident);tested+=1;viol+=ident>=.85
 assert viol==0
 save('T3_QC.json',dict(time=now(),full_evaluator_archive_replays=sum(n for n,_ in out),max_abs_delta=max(z for n,z in out),index_rows=len(tab),archives=234,dev_independent_lcs_checks=tested,dev_max_lcs_over_shorter=worst,dev_violations=viol,full_dev_template_record_pairs=60*len(kept),guarded_blind_sha=digest('BLIND.sha256'),config_sha=digest('LOCKED_T3_CONFIG.json')))
 print('independent LCS',tested,worst,viol)
