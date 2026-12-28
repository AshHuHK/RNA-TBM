"""Read-only frozen RNA token registration audit, no supervision, no coordinates."""
import os,sys,json,hashlib,pickle,gzip,collections
from pathlib import Path
import numpy as np
from frozen189 import MANIFEST_SHA,verified,feature_digest
from protenix.data.msa.msa_utils import map_to_standard
F=Path(os.environ['F189'])
traces=[];counts={}
for s in ('Train','Dev'):
 x=json.loads(verified(F/('M1b_RNP_'+s+'.json'),MANIFEST_SHA[s]))
 cnt=collections.Counter()
 for r in x['targets']:
  p=r['pdb'];cnt['targets']+=1
  tr=json.loads(verified(F/r['trace'],r['trace_sha256']))['summary']
  a=pickle.loads(gzip.decompress(verified(r['bioassembly_path'],r['bioassembly_sha256'])))
  assert a['pdb_id'].lower()==p
  centers=np.asarray(a['token_array'].get_annotation('centre_atom_index'));atoms=a['atom_array'];c=atoms[centers]
  assert feature_digest(centers)==tr['center_idx_sha']and feature_digest(c.asym_id_int)==tr['asym_sha']
  assert len(centers)==r['total_tokens']
  origin=0;per={};seen=set();meta={}
  for aid in dict.fromkeys(c.asym_id_int.tolist()):
   col=np.flatnonzero(c.asym_id_int==aid);z=c[col];eid,=set(z.label_entity_id.tolist())
   seq=a['sequences'].get(eid)or 'X'*int((atoms.asym_id_int==aid).sum())
   meta[aid]={'sequence':seq}
   if a['entity_poly_type'].get(eid)=='polyribonucleotide':
    key=hashlib.sha256(seq.encode()).hexdigest()
    row,=[k for k in r['chains']if k['kind']=='rna'and k['aid']==aid]
    idx=z.res_id.astype(int)-1;assert row['identity']==key and row['entity_id']==eid
    assert len(seq)==row['length']and len(idx)==row['n_tokens'] and set(idx)==set(range(len(seq)))
    assert row['index_sha256']==feature_digest(np.column_stack((col,idx)))
    assert np.all(z.is_rna==1)and np.all(np.diff(idx)>=0)
    per[aid]=(col,idx,origin)
    cnt['rna_copies']+=1;cnt['residues']+=len(seq);cnt['rna_tokens']+=len(idx)
    cnt['expanded']+=int(len(seq)!=len(idx));cnt['homo_copies']+=int(key in seen);seen.add(key)
    names=z.atom_name.tolist()
    c1_by_res=[[int(t)for t in col[(idx==i)&(z.atom_name=="C1'")]]for i in range(len(seq))]
    representatives=[cs[0] if len(cs)==1 else -1 for cs in c1_by_res]
    cnt['c1_rep']+=sum(x!=-1 for x in representatives)
    cnt['c1_multiple_tokens']+=sum((np.bincount(idx)>1)&(np.array(representatives)!=-1)).item()
    traces.append(dict(raw_seq=seq,token_cols=col.tolist(),res_idx=idx.tolist(),center_atom_names=names,representative_token_cols=representatives,center_idx_sha=tr['center_idx_sha'],asym_sha=tr['asym_sha'],bioassembly_sha256=r['bioassembly_sha256'],trace_sha256=r['trace_sha256'],split=s,pdb=p,entity=eid,aid=aid,seq_sha256=key,index_sha256=row['index_sha256'],length=len(seq),tokens=len(idx),alphabet=''.join(sorted(set(seq))),max_repeat=int(np.bincount(idx).max())))
   origin+=len(seq)
  vv=map_to_standard(c.asym_id_int,c.res_id,meta)
  assert len(per)==r['n_rna_chains']and sum(len(z[0])for z in per.values())==r['rna_tokens']
  for col,idx,origin in per.values():assert np.array_equal(vv[col],idx+origin)
  cnt['keys']+=len(seen)
  cnt['date_conflicts']+=int(r['release_date']!=a['release_date'])
  if cnt['targets']%15==0:print(s,cnt['targets'])
 print(s,cnt);counts[s]=dict(cnt)
Path('meta/rnp_copies.json').write_text(json.dumps(dict(counts=counts,chains=traces),indent=1)+'\n')
