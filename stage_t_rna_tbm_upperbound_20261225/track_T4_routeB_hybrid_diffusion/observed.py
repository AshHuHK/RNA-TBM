"""Audit-only training template atom lookup. No query assemblies, no oracle data."""
from common import *
guard()
import numpy as np,gzip,pickle
BIO=Path(os.environ['PROTENIX_ROOT_DIR'])/'data/rebuilt_modified/protenix_prepared/rna_bioassembly'
def inspect(r):
 p=BIO/(r['pdb_id']+'.pkl.gz')
 with gzip.open(p,'rb')as f:d=pickle.load(f)
 assert d['sequences'][r['entity_id']].upper().replace('T','U')==r['seq'] and str(d['release_date'])==r['release_date']
 a=d['atom_array']
 sel=(a.chain_id.astype(str)==str(r['chain_id'])) & (a.label_entity_id.astype(str)==str(r['entity_id'])) & (a.is_resolved==1)
 I=a.label_seq_id[sel].astype(int)-1;A=a.atom_name[sel].astype(str);Y=a.coord[sel].astype('f4')
 good=(I>=0)&(I<len(r['seq']))&np.isfinite(Y).all(1)
 I,A,Y=I[good],A[good],Y[good]
 z=np.full_like(r['coords_3bead'],np.nan)
 for j,n in enumerate(['P',"C4'","C1'"]):
  u=A==n;z[I[u],j]=Y[u]
 assert np.array_equal(z,r['coords_3bead'],equal_nan=True)
 return dict(i=I,atom=A,y=Y,seq=np.array(r['seq'])),sha(p)
def main():
 assert active()
 phase=sys.argv[1];assert phase in ('pilot','val')
 if phase=='val':verify('VAL_INPUT.sha256');verify('LOCKED_T4.sha256')
 qs=load('input/'+phase+'.json')
 keys=set(r['tid'] for r in qs) if phase=='pilot'else {s['tid']for r in qs for s in r['templates'].values()}
 banned=set(q['pdb'] for q in qs)
 D={r['tid']:r for r in load_corpus('train_templates') if r['tid']in keys}
 assert len(D)==len(keys)and not banned&{r['pdb_id'] for r in D.values()}
 dest=Path('observed_'+phase);dest.mkdir(exist_ok=True)
 rec=[]
 for k,t in D.items():
  assert active()
  a,h=inspect(t);p=dest/(k+'.npz')
  np.savez(p,**a)
  rec.append(dict(tid=k,pdb=t['pdb_id'],chain=t['chain_id'],n_atoms=len(a['atom']),release=t['release_date'],assembly_sha256=h,sha256=sha(p)))
  log('matched exact training template beads',k)
 tsv(dest/'index.tsv',rec)
 lock('OBS_'+phase+'.sha256',['observed.py',*dest.glob('*')])
if __name__=='__main__':main()
