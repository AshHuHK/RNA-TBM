"""Assemble the portable index after all candidate files exist and all input bindings match."""
from mcommon import *
from compact import VERSION
active()
R=Path('reranker_refit')
Q=load('meta/queries.json')
records=[load(Path('work_entries')/(k+'.json'))for k in sorted(Q)]
samples=load('meta/samples.json')
assert len(records)==964 and len(samples)==790 and sum(len(a['copies'])for a in samples)==1237
for d,sfx in [('npz','npz'),('eligibility_ledger','json'),('evidence','npz')]:
 files=list(Path(d).iterdir())
 assert all(p.is_file() and not p.is_symlink() for p in files) and {f.name for f in files}=={k+'.'+sfx for k in Q}
for rec in records:
 assert all(rec[f]==val for f,val in Q[rec['key']].items())
for a in samples:
 for c in a['copies']:
  r=Q[c['key']]
  assert r['target_pdb']==a['target_pdb']and r['raw_seq']==c['raw_seq']and r['raw_seq_sha256']==c['raw_seq_sha256']and r['seq_sha256']==c['seq_sha256']
for mode in ['target','dev']:
 for k,t in load('prior/mono_'+mode+'.json')['records'].items():
  assert digest('prior/mono/'+k+'.npz')==t['sha256']
for f,h in load(R/'LOCKED.json')['sha256'].items():assert digest(f)==h
att=list(Path('meta').glob('*'))+list(R.glob('*'))+list(Path('pool').glob('*'))+list(Path('prior').glob('*.json'))+[Path(x)for x in ['STEP1_LAYOUT.md','query_dates_metadata.json','engine.py','pack.py','classify.py','refit.py','compact.py','parse_pool.py','mcommon.py']]
art={str(x):digest(x) for x in sorted(att)}
glob=load('meta/sources.json')
manifest=dict(**VERSION,spec_sha256=glob['sources'][str(Path(os.environ['M2'])/'M2_FROZEN_SPEC_v1.md')],sources=glob,artifact_sha256=art,
 deny_sha256=art['meta/deny.json'],query_dates_sha256=art['query_dates_metadata.json'],tpl_dates_sha256=art['meta/tpl_dates.json'],pool_sha256=art['meta/input_pool.json'],
 refit_lock_sha256=art['reranker_refit/LOCKED.json'],reranker_sha256=art['reranker_refit/pairridge.json'],grid_sha256=art['reranker_refit/grid.json'],
 policy=dict(known='ACGU',normalize='uppercase T->U X->N, N retained, other codes rejected',anchor="C1'",atom_order=['P',"C4'","C1'","N9(A/G)|N1(C/U)"],local6='-ACGUN',upper_bound='2021-09-30',lag_days=60,max_nominations_each=20,max_std=8,max_high=4,selection='late/self/deny/length before scoring; quality checks; independent integer identity tiers, stable raw-row ties, within-tier PDB and canonical sequence dedup, std priority across tiers',tie_break='retrieval DESC, pool_row ASC; then PairRidge DESC, nomination ASC',training_tier='std_le95',single_chain_priors=True,refit='single early-pool grid and ridge, 0 target PDB overlap, not rolling',status_on_empty='explicit_unmapped'),
 count=dict(samples=len(samples),copies=sum(len(r['copies'])for r in samples),keys=len(records),std=sum(r['n_std']for r in records),high=sum(r['n_high']for r in records)),
 samples=samples,entries=records)
save('m2_manifest.json',manifest)
print(now(),digest('m2_manifest.json'),manifest['count'])
