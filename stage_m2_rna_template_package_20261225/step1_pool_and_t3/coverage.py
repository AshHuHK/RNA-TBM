from probe import *
import numpy as np,sys
idx=read(c/'omni2d_index.json')
sm=read(c/'sealed_omni2d/sealed_omni2d_manifest.json')
req={r['pdb']:r['seqs']for n in ('_s1c_omni_req.json','_omni2d_req.json')for r in read(c/n)}
for n in ('_s1c_omni_req.json','_omni2d_req.json'):
 for r in read(c/n):assert req[r['pdb']]==r['seqs']
results={}
for k,rows in groups.items():
 checks=Counter()
 for r in rows:
  pdb=r['pdb'];m=sm.get(r.get('tag',''));fn=idx.get(pdb)
  if fn:checks['index_pdb']+=1
  if 'seqs'in r and fn:checks['index_pdb_seqs']+=int(req.get(pdb)==r['seqs'])
  if not m and not fn:continue
  if k.startswith('rnp'):
   known={(pdb,h(s),len(s))for s in req.get(pdb,[])}
   checks['identical_ordered_full_chains']+=int([(pdb,h(s),len(s))for s in req.get(pdb,[])]==keys0(r))
   checks['keys_hit']+=len(set(keys0(r))&known)
   continue
  L=r['L']
  if m:
   assert r['seqs_sha256']==m['seqs_sha256'] and sha(Path(m['npz_path']).read_bytes())==m['npz_sha256']
   assert m['ckpt_sha256']=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18'
   checks['sealed_tag_ok']+=1
  path=Path(m['npz_path']if m else fn)
  with np.load(path,allow_pickle=False)as z:
   assert set(z.files)>={'P_cww','P_c3','P_lw18'}
   y=z['P_cww']
   assert y.shape==(L,L)and np.isfinite(y).all()
   checks['cww_finite']+=1
   checks['single']+=int(len(r['seqs'])==1)
   checks['multi']+=int(len(r['seqs'])>1)
 results[k]=dict(checks)
print(results,flush=True)
Path('cache_qc.json').write_text(json.dumps(results,indent=1)+'\n')
