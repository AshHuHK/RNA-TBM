"""Read-only integration test using the adjacent v1 reader. No model is loaded."""
from mcommon import *
import torch
torch.set_num_threads(1);torch.set_num_interop_threads(1)
r=Path(os.environ['M2'])/'step2_bridge_and_audit'
sys.path.insert(0,str(r))
from rna_template_bridge import RNATemplateIndex,TemplatePolicy,choose_rows,index_digest
bridge=digest(r/'rna_template_bridge.py')
pin=digest('m2_manifest.json')
ix=RNATemplateIndex(E,pin)
cnt=Counter()
for sample in ix.doc['samples']:
 split=sample['split'];p=sample['target_pdb'];tag=sample['tag_or_pdb']
 assert ix.sample(split,tag,p)==sample
 for cp in sample['copies']:
  q=ix.entries[cp['key']]
  b,x=ix.load(p,cp['raw_seq'],q['query_date_sources'].get('corpus',q['query_date']))
  if 'index_sha256'in cp:
   assert index_digest(cp['token_cols'],cp['res_idx'])==cp['index_sha256']
   cnt['rnp']+=1
  assert b==q
  if x is None:assert q['K']==0;continue
  std,_=choose_rows(q,TemplatePolicy(),17)
  both,_=choose_rows(q,TemplatePolicy(include_high=True),17)
  cnt['copies']+=1
  cnt['high_sensitivity_changes']+=int(set(std)!=set(both))
  if 'Train'in split:
   for seed in range(12):
    ids,_=choose_rows(q,TemplatePolicy(training=True),seed)
    assert all(q['hits'][i]['tier']=='std_le95'for i in ids)
    cnt['training_draws']+=1
 cnt['samples']+=1
 if cnt['samples']%150==0:print(now(),cnt['samples'],len(ix._checked))
assert len(ix._checked)==964 and cnt['samples']==790 and cnt['rnp']==152 and cnt['copies']==1237
assert digest(r/'rna_template_bridge.py')==bridge
rec=dict(reader=str(r/'rna_template_bridge.py'),reader_sha256=bridge,manifest_sha256=pin,verified_keys=len(ix._checked),counts=dict(cnt),step2_independent_audit=False)
save('READER_QC.json',rec)
print(now(),rec)
