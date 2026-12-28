"""Partition function with ViennaRNA plus read-only BPfold sequence lookup."""
from common import *
guard()
import numpy as np,pickle,gc
sys.path.append(os.environ['PROTENIX_ROOT_DIR']+'/anaconda3/envs/vienna/lib/python3.12/site-packages')
import RNA
out=Path('ts14k_val39_2d')
verify('INPUT.sha256')
bpdir=Path(os.environ['PROTENIX_ROOT_DIR'])/'data/rebuilt_modified/bpfold_ss_prob.pkl'
log('lookup',bpdir,bpdir.stat().st_size)
with bpdir.open('rb')as f:bp=pickle.load(f)
log('cache records',len(bp))
rows=[]
for r in queries():
 assert active();s=r['seq'];n=r['L'];dest=out/r['id'];dest.mkdir(exist_ok=True)
 t=time.perf_counter()
 fc=RNA.fold_compound(s)
 dot,energy=fc.mfe();fc.exp_params_rescale(energy);pfd,G=fc.pf()
 z=np.array(fc.bpp(),np.float64)[1:,1:];z=z+z.T
 assert z.shape==(n,n)and np.isfinite(z).all()and z.min()>=0 and z.max()<=1.00001
 np.save(dest/'rnafold_bpp.npy',z.astype('f4'));(dest/'rnafold_mfe.dbn').write_text(dot+'\n')
 b=bp.get(s);mode='exact'
 if b is None and 'N'in s:b=bp.get(s.replace('N','X'));mode='N_as_X'
 row=dict(id=r['id'],L=n,rnafold=RNA.__version__,mfe=energy,free_energy=G,bpfold_hit=int(b is not None),mode=mode if b is not None else 'miss',secs=time.perf_counter()-t)
 if b is not None:
  arr=np.asarray(b);assert arr.shape==(n,n)and np.isfinite(arr).all()
  np.save(dest/'bpfold.npy',arr)
  row.update(bpfold_min=float(arr.min()),bpfold_max=float(arr.max()))
 rows.append(row);log(r['id'],n,row['secs'],row['mode'])
del bp;gc.collect();tsv(out/'rnafold_bp_lookup.tsv',rows)
dump(out/'ss_sources.json',dict(version=RNA.__version__,cache=bpdir,cache_sha256=sha(bpdir),hits=sum(x['bpfold_hit']for x in rows),n=len(rows),utc=now()))
