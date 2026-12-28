from pathlib import Path
import os, json
import torch, numpy as np
torch.set_num_threads(1)
print(torch.__version__,np.__version__,torch.cuda.get_device_name())
from stage1f_omniv2_msa_train import *
from m0_rna_msa_eval import *
m=torch.load(os.environ['M1']+'/ckpt_best_ema.pt',weights_only=False,map_location='cpu')
print(m.keys(),m['step'],m['args'])
del m
D=json.load(open(CACHE/'STAGE1C_XRAY_CORPUS.json'))
idx=RNAMSABundleIndex()
for part in ('dev','train'):
 cases=[b for b in D[part]if len(b['seqs'])==1 and b['L']>=20 and b['pdb']not in DEV30_EXCLUDE]
 print(part,[(b['pdb'],b['L'],idx.entries.get(sha256_bytes(b['seqs'][0].encode()),{}).get('unique_depth'))for b in sorted(cases,key=lambda x:x['L'])[:12]])
 for b in sorted(cases,key=lambda x:x['L'])[:4]:
  print('checking',b['pdb'])
  x=load_bundles([b['pdb']])[0]
  ifd,meta=assemble_rna_msa_for_ifd(x['ifd'],x['seqs'],'M',idx)
  print('pure',b['pdb'],x['L'],meta['assembled_S'],x['rfm_pair']is not None,ifd['restype'].shape,list(x.keys())[:30])
from frozen189 import FrozenRNP
d=FrozenRNP('Dev')
for r in sorted(d.targets.values(),key=lambda r:r['total_tokens'])[:11]:
 print(r['pdb'],r['total_tokens'],r['rna_tokens'],[(c['kind'],c['length'],c['n_tokens'],c['actual_nonquery'])for c in r['chains']],[(k,v.get('retained')) for k,v in r['templates'].items()])
print('v2 init')
v2,cfg=load_frozen_protenix_v2(torch.device('cuda'))
print('v2',v2.template_embedder.linear_no_bias_a.weight.shape,len(v2.template_embedder.pairformer_stack.blocks),v2.template_embedder.pairformer_stack.blocks_per_ckpt, v2.template_embedder.linear_no_bias_a.weight.norm())

