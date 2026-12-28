"""Descriptive checks on prelocked predictions. No model, sampler, score or routing changes."""
from common import *
from summary_t4 import weights
from collections import Counter
import numpy as np
assert active()and load('OPEN_EVAL.json')['lock']==sha('BLIND_T4.sha256')
rows=[];cfg=load('LOCKED_T4_CONFIG.json')
for r in readtsv('routeB_val39_eval.tsv'):
 k=r['id'];src=r['src'];folder=Path('routeB_val39_preds')/k
 raw=dict(np.load(folder/(src+'_raw.npz')));i=np.flatnonzero(raw['mask']);g=np.diff(i)-1
 j=int(g.argmax());n=len(raw['mask']);c=raw['coords'][:,2];d=float(np.linalg.norm(c[i[j]]-c[i[j+1]]))
 assert n==int(r['L'])
 models=load(folder/'done.json')
 a={m:float(r[m+'_rmsd'])for m in ['raw','native','B1','B2','hybrid','hybrid_best4','native_best4']}
 rec=dict(id=k,pdb=r['pdb'],L=n,src=src,tid=r['template'],holes=n-len(i),left=int(i[0]),right=int(n-i[-1]-1),gap=int(g[j]),spacing_A=d/(g[j]+1) if g[j]>0 else None,native_pLDDT=float(r['native_plddt']),router=r['route_choice'],**a)
 rec['no_guide_best2']=min(a['raw'],a['native'])
 rec['best3_B1']=min(rec['no_guide_best2'],a['B1']);rec['best3_B2']=min(rec['no_guide_best2'],a['B2'])
 assert min(rec['best3_B1'],rec['best3_B2'])==a['hybrid_best4']
 rec['best4_winner']=r['hybrid_best4_arm']
 rec['saved_by_switch']=a['native']-a['hybrid']
 for method in ('B1','B2'):
  x=models['arms'][src+'__'+next(u for u,v in cfg['grid'].items()if v['method']==method)]
  assert x['j']==int(r[method+'_j'])
  rec[method+'_beats_both']=int(a[method]<rec['no_guide_best2'])
  rec[method+'_beats_all3']=int(rec[method+'_beats_both'] and all(float(r[method+'_'+m])>max(float(r[t+'_'+m])for t in ['native','raw'])for m in ('tm','lddt')))
  rec[method+'_joint_vs_raw']=int(a[method]<a['raw'] and r['raw_hole_rmsd']!='' and float(r[method+'_hole_rmsd'])<float(r['raw_hole_rmsd']) and all(float(r[method+'_'+m])>float(r['raw_'+m])for m in ['tm','lddt','obs_bond_rate']) and int(r[method+'_obs_clashes'])<=int(r['raw_obs_clashes']))
  rec[method+'_observed_clashes']=int(r[method+'_obs_clashes'])
  rec[method+'_template_support']=float(r[method+'_agreement'])
  rec[method+'_rmsd_delta']=a[method]-a['native']
 rec['native_template_support']=float(r['native_agreement'])
 rec['raw_proxy_clashes']=int(r['raw_clashes'])
 rec['raw_observed_clashes']=int(r['raw_obs_clashes'])
 rows.append(rec)
def summary(x):
 W,n=weights(tuple(r['pdb'] for r in x))
 stats=dict(n=len(x),pdb=n,winner_counts=dict(Counter(r['best4_winner']for r in x)))
 for m in ['native','raw','B1','B2','hybrid','hybrid_best4','native_best4','no_guide_best2','best3_B1','best3_B2','B1_template_support','B2_template_support','native_template_support','raw_proxy_clashes']:
  stats[m]=float(np.mean([r[m] for r in x]))
 for a,b in [('hybrid_best4','no_guide_best2'),('hybrid_best4','native_best4'),('hybrid','native'),('best3_B1','no_guide_best2'),('best3_B2','no_guide_best2')]:
  d=np.array([r[a]-r[b]for r in x]);stats[a+'__'+b]=dict(delta=float(d.mean()),ci95=np.quantile(W@d,[.025,.975]).tolist(),wins=int((d<0).sum()),loss=int((d>0).sum()),ties=int((d==0).sum()))
 for method in ('B1','B2'):
  for tail in ('beats_both','beats_all3','joint_vs_raw'):
   key=method+'_'+tail;stats[key]=[r['id'] for r in x if r[key]]
 return stats
z={'all':summary(rows),'hard8':summary([r for r in rows if r['id']in cfg['hard_ids']]),'without_9rwz_4':summary([r for r in rows if r['id']!='9rwz_4']),'without_9rwz_pdb':summary([r for r in rows if r['pdb']!='9rwz'])}
z['fraction_gain_single']=max(r['saved_by_switch']for r in rows)/sum(r['saved_by_switch']for r in rows)
dump('diagnostics.json',z);tsv('diagnostics.tsv',rows)
log(z['all']);log(z['hard8']);log(z['fraction_gain_single'],z['without_9rwz_pdb']['hybrid__native'])
