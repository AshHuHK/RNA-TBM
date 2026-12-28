"""Train-pool-only selection with a prespecified utility. No validation labels or outcomes are loaded."""
from common import *
guard()
from measure import *
from routing import *
def main():
 assert active()and not Path('LOCKED_T4_CONFIG.json').exists()
 for manifest in ('PILOT_INPUT.sha256','PILOT_PRED.sha256','OBS_pilot.sha256','SS_pilot.sha256','GATE_PLAN.sha256'):verify(manifest)
 status('Gate-P 仅以 8 条训练库留出 RNA 比较各臂首选，锁定两种引导和三个路由预设的选择')
 qs=load('input/pilot.json')
 D={r['tid']:r for r in load_corpus('train_templates')}
 grid=load('pilot/grid.json');scores=[];prim={};feat={}
 for q in qs:
  k=q['id'];p=Path('pilot')/k
  f=blind_features(p,'pilot');feat[k]=f
  results=score_set(q,p,D[k],f,'pilot')
  for r in results:r['utility']=gate_utility(r)
  prim[k]={r['arm']:r for r in results if r['primary']}
  scores+=results;log(k,len(results))
 tsv('pilot_samples.tsv',scores)
 arms={};mean={}
 for a in ['native','raw',*grid]:
  u=[d[a]for d in prim.values()]
  z=aggregate(u);z.update(utility=avg(u,'utility'),per_query_utility=[r['utility'] for r in u],win_native=sum(r['rmsd']<prim[r['id']]['native']['rmsd']for r in u),win_raw=sum(r['rmsd']<prim[r['id']]['raw']['rmsd']for r in u))
  arms[a]=z;mean[a]=z['utility']
 best={method:max((a for a,u in grid.items() if u['method']==method),key=mean.get)for method in ('B1','B2','B12')}
 order=sorted(best.values(),key=lambda a:-mean[a])
 preferred=order[0]
 deploy=[best['B1'],best['B2']]
 if preferred==best['B12']:deploy.append(preferred)
 presets=[]
 for rule in GRID:
  choices={k:choose(f,preferred,rule)for k,f in feat.items()}
  a=[prim[k][r['choice']]for k,r in choices.items()]
  presets.append(dict(rule=rule,choices=choices,metrics=aggregate(a),utility=avg(a,'utility')))
 # Central is first, so ties resolve toward central, including effectively identical decisions.
 router=max(presets,key=lambda r:round(r['utility'],8))['rule']
 tsv('pilot_primary.tsv',[v for d in prim.values()for v in d.values()])
 dump('pilot_train_dev_results.json',dict(n=len(prim),grid=grid,arms=arms,presets=presets,preferred=preferred,router=router,inputs=qs,pilot_sampling=3,utc=now(),selection='Mean per-query utility of model-ranked samples, 8 leave-PDB-out training RNAs. The single combined arm is retained for validation only if it wins.'))
 spec=dict(utc=now(),sources=['nw','geom'],template_policy='T2 prior distinct-sequence rank 1 for each source. Released before query. One shared source chosen without labels by source_scores. T3 input supported prospectively via tid and mapping.',grid={a:grid[a]for a in deploy},pilot_preference=order,preferred=preferred,router=router,
  val_N_sample=5,seed=20261225,n_cycle=4,n_step=200,dtype='bf16',weight=weight,weight_sha=wh,
  b1='Weighted proper Kabsch on observed mapped beads per step. Aligned CCD rigid completion plus independent sigma_next noise. alpha times a_i, linear final 18-step fade. Off at step 165.',b2='C1 distances, separation>=3, cutoff 80 A, pair weights a_i*a_j for d<25 A, 0.12 for d>=25 and separation>=12. Huber delta 3 A. Per-site degree-normalized translation capped at 1.65 A. Linear fade 18 steps to zero at step 155.',step_indexing='0..199',anchors='a_i = direct_C1*(.30+.45*local_matched_fraction+.25*match)*(.55 near seam else 1)*(.75 if incomplete beads else 1)',route='routing.py source and fixed three-preset grid. Use only blind confidence, hit coverage, mapped identity, RNAfold, agreement, physical flags. No learned SS input.',top4='native rank1, compact TBM, preferred guided rank1, remaining highest-pilot deployed guide rank1. Same source for all.',hard_ids=['9lel_1','9mme_1','9zcc_1','9e74_1','9e75_1','9kgg_1','9vtp_1','9rwz_4'],
  reliable_native='pLDDT > 60',weak_tbm='raw RMSD >=20 A, strictly post-hoc subgroup only',ci='PDB cluster bootstrap, 10000 resamples, seed 20261225, query-macro, primary full 3-bead RMSD. No imputation for empty holes.',pilot_sha256=sha('pilot_train_dev_results.json'),gate_plan_sha256=sha('GATE_PLAN.sha256'))
 dump('LOCKED_T4_CONFIG.json',spec)
 lock('LOCKED_T4.sha256',['LOCKED_T4_CONFIG.json','pilot_train_dev_results.json','pilot_primary.tsv','pilot_samples.tsv','PILOT_INPUT.sha256','PILOT_PRED.sha256','OBS_pilot.sha256','SS_pilot.sha256','GATE_PLAN.sha256',*load('GATE_PLAN.json')['scripts']])
 log('locked',order,router,{k:round(v,4)for k,v in mean.items()})
if __name__=='__main__':main()
