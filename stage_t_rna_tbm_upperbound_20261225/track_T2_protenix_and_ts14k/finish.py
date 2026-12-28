from common import *
guard()
import numpy as np,re,math
assert active()
for n in ['INPUT','INDEX','PRED2D','PRED3D','RETRIEVAL','BLIND']:verify(n+'.sha256')
assert sha('BLIND.sha256')==load('UNLOCK.json')['lock']
assert not Path('tmp/local_dir').exists()
for x in ['T2_REPORT.md','METHODS.md']:
 for p in re.findall(r'\]\(([^)]+)\)',Path(x).read_text()):assert Path(p).is_file(),p
files={'protenix_v05_val39_eval.tsv':39,'protenix_v05_val39_samples.tsv':195,'CIF_roundtrip.tsv':195,'protenix3d_fold_search_eval.tsv':39,'protenix3d_fold_search_eval_cut2021.tsv':39,'protenix3d_fold_search_hits.tsv':4680,'ts14k_val39_2d/per_query_2d.tsv':390,'CHECK_GEOMETRY.tsv':312,'posthoc_budget.tsv':78}
for f,n in files.items():assert len(readtsv(f))==n
assert len(list(Path('protenix_v05_preds').glob('*/*.cif')))==195
for nm in ['p_cww.npy','p_c3.npy','p_lw18.npy','p_lw18_sparse.npz','bpfold.npy','rnafold_bpp.npy']:assert len(list(Path('ts14k_val39_2d').glob('*/'+nm)))==39
assert sha('ts14k_val39_2d/ts14k_val39_2d_audit.json')==sha('ts14k_val39_2d_audit.json')
a=readtsv('protenix_v05_val39_eval.tsv');b=readtsv('protenix_v05_val39_samples.tsv')
ref=load('protenix_v05_val39_summary.json')['all']['means']
c=readtsv('protenix3d_fold_search_hits.tsv')
for q in a:
 r=[t for t in b if t['id']==q['id']]
 for name,key in [('ranking_j','ranking_score'),('plddt_j','plddt')]:assert q[name]==max(r,key=lambda x:float(x[key]))['i']
 assert float(q['best_rmsd'])==min(float(t['rmsd_3bead']) for t in r)
 assert float(q['union1'])==min(float(q[v]) for v in ('native_rmsd','v961_rmsd'))
 for scope in ['prior','cut2021']:
  s=[r for r in c if r['id']==q['id'] and r['scope']==scope];assert len(s)==60
  for m in ['geom','same_nw','nw']:
   t=[r for r in s if r['arm']==m];assert [int(r['rank']) for r in t]==list(range(1,21))
   for r in t:
    assert all(math.isfinite(float(r[k])) for k in ('rmsd_3bead','tm_c1','lddt_c1','c1_direct'))
    assert (int(r['hit'])==1)==(float(r['tm_c1'])>=.45 and float(r['c1_direct'])>=.70 and float(r['direct_tm_if_qualified']or 0)>=.45)
for name in ref:assert abs(ref[name]-np.mean([float(r[name])for r in a]))<1e-7
for n in ['BLIND_CONTROLS.json','protenix3d_fold_search_top20.json','protenix3d_fold_search_summary.json','ts14k_val39_2d_audit.json']:
 load(n)
dump('VERIFIED.json',dict(utc=now(),counts=files,checks='six manifests, output counts, CIF count, primary selection, pooled metrics, hit thresholds, table coverage, linked files, cleanup',native=ref,lock=sha('BLIND.sha256')))
log('passed all final checks')
