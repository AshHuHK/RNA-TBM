"""Disaggregate the six cited development examples. Frozen four-step binary is not modified."""
from wave1b_dev54 import *
import scalar_tm1 as tm
import tempfile,subprocess,ctypes as ct
def unweighted():
 # Fixed ablation for the diagnostic middle column only, same seed bank, no model selection.
 with tempfile.TemporaryDirectory(dir=W/'tmp') as tmp:
  source=(W/'oracle/scalar_tm1.cpp').read_text()
  key='for(int k=0;k<4;k++){'
  check(source.count(key)==1,'controlled IRLS edit')
  cxx=Path(tmp)/'unweighted.cpp';lib=Path(tmp)/'unweighted.so'
  cxx.write_text(source.replace(key,'for(int k=0;k<1;k++){'))
  subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fno-fast-math','-fno-tree-vectorize','-shared','-fPIC',str(cxx),'-o',str(lib)],check=True)
  alt=ct.CDLL(str(lib)).oracle_tm1;normal=tm.fn
  alt.argtypes=normal.argtypes;alt.restype=normal.restype
  try:
   tm.fn=alt
   return {r['tid']:r['tm1'] for r in tm.compare_six()}
  finally:tm.fn=normal
def review():
 refs={}
 with (W/'dev54_usalign_structure_diagnostic.tsv').open() as f:
  next(f)
  for line in f:
   name,i,a,b,n=line.split()
   refs[name,int(i)]=(float(a),float(b))
 data=json.loads((W/'oracle/dev54_scalar_tm1.json').read_text())
 cases=json.loads((W/'oracle/scalar_tm1_selftest.json').read_text())
 check(cases['contract_selftest_pass'] and data['total']==39834,'incomplete')
 ablation=unweighted()
 bytid={x['tid']:x for x in data['queries']}
 for r in cases['pairs']:
  k=r['tid'];q=bytid[k]
  a,b=refs[k,r['row']]
  r.update(us_full=a,us_finite=b,one_fit_same_seeds=ablation[k],max_tm1=q['s']['exhaustive'],max_tm1_row=q['exhaustive'][0])
  check(abs(a-r['us_spec'])<.000051,'US-align row mismatch')
 tab={}
 for name,pred in [('all',lambda x:True),('n_le50',lambda x:x['n']<=50),('n51_100',lambda x:50<x['n']<=100),
   ('n_gt100',lambda x:x['n']>100),('finite',lambda x:x['n']==x['orig']),('missing',lambda x:x['n']!=x['orig'])]:
  v=[x for x in data['queries'] if pred(x)]
  if v:tab[name]=metrics(v)
 missed={k:[q['tid'] for q in data['queries'] if q[k][0] not in q['G1']['k']] for k in ('exhaustive','us0','us1')}
 parity=json.loads((W/'wave1b_a0_independent_parity.json').read_text())
 old=json.loads((W/'wave1b_dev54_reaudit.json').read_text())
 check(parity['mismatches']==0 and parity['n_cases']==125 and parity['n_runs']==385 and len(parity['rejections'])==6 and old['scores_mismatched']=={},'legacy parity')
 check(all(len(set(x['runs'].values()))==1 for x in parity['cases'].values()),'batch consistency')
 report=dict(scope='Wave1B independent scalar. No new GPU result consumed. Section 3 governs.',old_dev54_scores_bit_equal=old['n'],
  tm1_dp_numpy_checks=cases['counts']['numpy_full_dp_checks'],max_abs_lapack_delta=max(x.get('max_abs_lapack_difference',0) for x in cases['cases']),
  legacy_max_matches=sum(r['legacy_spec_matches_max'] for r in cases['pairs']),legacy_pair_matches=sum(r['legacy_spec_matches_pair'] for r in cases['pairs']),
  irls_pair_matches=cases['examples_match_4dp'],six=cases['pairs'],recall_threshold_pass=False,missed_top1=missed,strata=tab,
  note='G0_mean in this tm1 table denotes new P6 coarse, not legacy G0. One-fit control retains the same P6 and fine seed rules. No inference about unreported prototype settings.')
 (W/'wave1b_six_pair_review.json').write_text(json.dumps(report,sort_keys=True,indent=1)+'\n')
 for r in report['six']:
  print(r['tid'],r['row'],'one fit',round(r['one_fit_same_seeds'],5),'four',round(r['tm1'],5),'reference',r['tm1_spec'])
if __name__=='__main__':review()
