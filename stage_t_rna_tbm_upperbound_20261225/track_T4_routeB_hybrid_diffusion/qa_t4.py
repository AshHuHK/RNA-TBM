"""Cross-check reported metrics from every row, confirm locks, counts and paired-mask consistency."""
from common import *
guard()
import numpy as np,re
assert active()
for p in ['PILOT_INPUT','PILOT_PRED','SS_pilot','OBS_pilot','GATE_PLAN','LOCKED_T4','VAL_INPUT','VAL_PRED','OBS_val','SS_val','BLIND_T4']:verify(p+'.sha256')
cfg=load('LOCKED_T4_CONFIG.json')
assert sha('LOCKED_T4_CONFIG.json')=='9bebc4680adbbf8790e0cc4b6424a68e2bc499e6e1144b3fb9312edeadc12d6b'
assert sha('BLIND_T4.sha256')==load('OPEN_EVAL.json')['lock']
assert not Path('tmp/local_dir').exists()
cnt={'pilot_samples.tsv':248,'pilot_primary.tsv':88,'CIF_T4.tsv':1053,'T2_NATIVE_REPLAY.tsv':39,'routeB_blind_features.tsv':1248,'routeB_val39_eval.tsv':39,'routeB_val39_sources.tsv':78,'routeB_val39_all_samples.tsv':1248}
for p,n in cnt.items():assert len(readtsv(p))==n,p
assert len(list(Path('routeB_val39_preds').glob('*/*/sample_*.cif')))==975
assert len(list(Path('routeB_val39_preds').glob('*/*_ccd_proxy.cif')))==78
assert len(list(Path('routeB_val39_preds').glob('*/*/coords.npz')))==195
replay=readtsv('T2_NATIVE_REPLAY.tsv')
err={k:max(float(r[k])for r in replay)for k in ('coords_3bead','plddt','ptm','ranking_score')}
rows=readtsv('routeB_val39_eval.tsv');allr=readtsv('routeB_val39_all_samples.tsv')
s=load('routeB_val39_summary.json');ch={r['id']:r for r in load('routeB_blind_choices.json')}
assert len({r['pdb']for r in rows})==35 and len({r['id']for r in rows})==39
for r in rows:
 k=r['id'];z=ch[k]
 assert z['source']==r['src']and z['choice']==r['hybrid_arm']==r['route_choice']and r['hybrid_j']==str(z['primary_j'])
 a=[x for x in allr if x['id']==k and x['src']==r['src']]
 assert len(a)==16 and len(set(t['obs_links']for t in a))==len(set(t['obs_atoms']for t in a))==1
 b={(t['arm'],int(t['j'])):t for t in a}
 for name in ['raw','native','route','B1','B2','hybrid','hybrid_best4','route_best5']:
  arm=r[name+'_arm'];j=int(r[name+'_j']);v=b[arm,j]
  assert all(r[name+'_'+key]==v[key]for key in ('rmsd','tm','lddt','hole_rmsd','obs_bond_rate','clashes','obs_clashes','bond_rate'))
  if name in ('B1','B2','native','route'):assert v['primary']=='1'and float(v['score'])==max(float(t['score'])for t in a if t['arm']==arm)
 assert min(float(b[t['arm'],t['j']]['rmsd'])for t in z['top4'])==float(r['hybrid_best4_rmsd'])
 for name in ['native','route','B1','B2']:
  assert min(float(t['rmsd'])for t in a if t['arm']==r[name+'_arm'])==float(r[name+'_best5_rmsd'])
for m in s['all']['stats']:
 for key in ('rmsd','tm','lddt','hole_rmsd','obs_bond_rate','clashes','obs_clashes','bond_rate'):
  v=np.mean([float(r[m+'_'+key])for r in rows if r[m+'_'+key]])
  assert abs(v-s['all']['stats'][m][key])<1.e-7,(m,key)
for comp,d in s['all']['paired'].items():
 a,b=comp.split('-')
 for key,z in d.items():
  j,k=a+'_'+key,b+'_'+key
  v=[float(r[j])-float(r[k])for r in rows if r[j]and r[k]] if key!='obs_clash_per_k'else []
  if not v:continue
  assert sum(t<0 for t in v)==z['wins'if key in ('rmsd','mapped_rmsd','hole_rmsd','hole_core_fit','obs_clashes')else'losses']
  assert len(v)==z['n']and abs(np.mean(v)-z['delta'])<1.e-7
for name in ['T4_REPORT.md','T4_METHODS.md']:
 for ref in re.findall(r'\]\(([^)]+)\)',Path(name).read_text()):assert ref=='FINAL_T4_QA.json' or Path(ref).is_file(),ref
dump('FINAL_T4_QA.json',dict(utc=now(),sha256_config=sha('LOCKED_T4_CONFIG.json'),blind_sha256=sha('BLIND_T4.sha256'),rows=cnt,replay_max=err,replay_same_choice=sum(int(r['same_choice'])for r in replay),max_cif_error=max(float(r['xyz_err'])for r in readtsv('CIF_T4.tsv')),gpu_peak_allocated_mib=max(load(p)['peak_alloc_mib']for p in Path('routeB_val39_preds').glob('*/done.json')),status='passed'))
log('verified complete')
