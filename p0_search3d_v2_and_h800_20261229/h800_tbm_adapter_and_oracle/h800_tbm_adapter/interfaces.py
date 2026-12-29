"""Verified read-only ABI endpoints, strict crop postcondition and a synthetic host."""
from adapter import *
import importlib.util
import torch
from torch import nn
from torch.nn import functional as F
BR=VC/'core/v2_bridge.py'
NT=VC/'dev_post_waveB/t002_native_rna_tpl/t002_rna_template.py'
def endpoint(name,path,h,fixed=False):
 need(hashfile(path)==h,'reader version changed')
 spec=importlib.util.spec_from_file_location(name,path)
 mod=importlib.util.module_from_spec(spec);sys.modules[name]=mod
 if not fixed:spec.loader.exec_module(mod)
 else:
  # Isolated memory copy of the exact source, sharing the floor used in the full arm.
  # Compute frame validity identically, then zero only bins and vectors.
  txt=path.read_text()
  need(txt.count('if zero_geom:')==1 and txt.count('        aa = F.one_hot(')==1,'unexpected fix site')
  txt=txt.replace('if zero_geom:','if False:').replace('        aa = F.one_hot(',
   '        if zero_geom:\n            bins_f = torch.zeros_like(bins_f)\n            uv = torch.zeros_like(uv)\n        aa = F.one_hot(')
  mod.variant_sha256=digest(txt.encode())
  exec(compile(txt,'<wave1a_fixed_107>','exec'),mod.__dict__)
 return mod
B_SHA='59178ab9411d9820bd9f83135b7c00941bf94b1460b8bcadbce4c99dad4e5226'
N_SHA='55e1f54b213a85c4a16de17bd7af8cae2738420e2fbb477d8c8709719cb85e36'
B=endpoint('wave1a_legacy',BR,B_SHA)
N=endpoint('wave1a_native',NT,N_SHA)
Fixed=endpoint('wave1a_fixed_107',BR,B_SHA,True)
def verified_provider(root,rows=None,bid=None):
 if rows is None:rows=verify_pool()
 if bid is None:bid=(root/'BUILD_ID').read_text().strip()
 tree=validate_pack(root,bid,rows)
 obj=B.V2RNATemplateProvider(tree);obj.h3id=bid
 obj.expected={q['key']:q for q in lines(root/'ledger/query_ledger.jsonl')}
 return obj
def attach_verified(provider,ifd,*,query_bindings,**kw):
 need(getattr(provider,'h3id',None)==provider.cache_root.name,'uncertified')
 need(not kw['policy'].include_high,'high_id disabled')
 need(not any(name.startswith('rna_tpl_') for name in ifd),'stale_input')
 aid=np.asarray(kw['token_asym_id']);rna=np.asarray(kw['token_is_rna'],bool)
 pos=np.asarray(kw['token_orig_res_pos']);rep=np.asarray(kw['token_is_c1p_rep'],bool)
 need(np.array_equal(ifd['asym_id'].detach().cpu().numpy(),aid),'asym binding')
 need(len(kw['token_entity_seq_sha'])==len(aid) and aid.shape==rna.shape==pos.shape==rep.shape,'tokens')
 counts=Counter((int(a),int(i)) for a,i in zip(aid[rna&rep],pos[rna&rep]))
 for a in np.unique(aid[rna]):
  ixs=np.flatnonzero((aid==a)&rna)
  shas={kw['token_entity_seq_sha'][i] for i in ixs}
  need(len(shas)==1 and None not in shas,'ambiguous_sha')
  sha=next(iter(shas));key=kw['pdb_id'].lower()+'_'+sha[:16]
  q=provider.expected.get(key);bound=query_bindings.get(int(a))
  need(q is not None and bound is not None and q['sha']==sha and q['pdb']==kw['pdb_id'].lower(),'full_sha')
  need(all(q[k]==bound[k] for k in ['pdb','date','cut','block_g','sha','entity_id','L','aid','row']) and q['aid']==a,'query binding')
  need(np.all((pos[ixs]>=0)&(pos[ixs]<q['L'])),'original position')
 out,bare=provider.attach_to_ifd(ifd,**kw)
 meta={'legacy':bare,'kept':[],'dropped':[],'build_id':provider.h3id}
 if not out.get('rna_tpl_has',False):return out,meta
 mask=torch.zeros_like(out['rna_tpl_anchor_mask'])
 blocks=[]
 for block in out['rna_tpl_blocks']:
  a=block['aid'];slots=[];keys={}
  cols0=block['cols'].tolist()
  cols=torch.tensor([t for t in cols0 if rna[t] and int(aid[t])==a and rep[t] and counts[(a,int(pos[t]))]==1],dtype=torch.long)
  for k in block['slots']:
   candidate=out['rna_tpl_anchor_mask'][k,cols] & (out['rna_tpl_chain_slot'][k,cols]==block['chain'])
   conf=out['rna_tpl_align_conf'][k,cols]
   idx=cols[candidate & torch.isfinite(conf)&(conf>0)]
   xyz=out['rna_tpl_anchor'][k,idx].double()
   prov=dict(aid=int(a),k=int(k),entity=block['slot_entities'][k],n=len(idx))
   if len(idx)<3 or not torch.isfinite(xyz).all() or torch.linalg.matrix_rank(xyz-xyz.mean(0),tol=1e-8).item()<2:
    meta['dropped'].append({**prov,'reason':'few_or_degenerate_after_crop'});continue
   slots.append(k);keys[k]=block['slot_entities'][k];mask[k,idx]=True;meta['kept'].append(prov)
  if slots:
   blocks.append(dict(block,cols=cols,orig_pos=torch.from_numpy(pos[cols.numpy()].astype('int64')),slots=slots,slot_entities=keys))
 for field in ('aatype','anchor','origin','axes','anchor_mask','frame_mask','align_conf','seq_id','coverage','chain_slot','missing_rinalmo'):
  key='rna_tpl_'+field;data=out[key]
  data[~mask]={'chain_slot':-1,'aatype':31}.get(field,0)
  if not blocks:out[key]=data[:0]
 out['rna_tpl_blocks']=blocks;out['rna_tpl_has']=bool(blocks)
 return out,meta
def example(q,positions=None,reps=None,policy=None,seed='fixture',padding=3):
 pos=np.array(list(range(q['L'])) if positions is None else positions,dtype=np.int64)
 n=len(pos);aid=int(q['aid'])
 a=np.r_[np.full(n,aid,dtype='i8'),np.full(padding,aid+1000,dtype='i8')]
 isrna=np.arange(len(a))<n
 rep=np.ones(n,bool) if reps is None else np.asarray(reps,bool)
 return {'asym_id':torch.from_numpy(a)},dict(pdb_id=q['pdb'],token_is_rna=isrna,token_asym_id=a,
  token_entity_seq_sha=[q['sha']]*n+[None]*padding,token_orig_res_pos=np.r_[pos,np.full(padding,-1,dtype='i8')],
  token_is_c1p_rep=np.r_[rep,np.zeros(padding,bool)],policy=policy or B.V2TemplatePolicy(),draw_seed=seed)
class Stack(nn.Module):
 def __init__(self):
  super().__init__();self.blocks=nn.ModuleList([nn.Linear(64,64,bias=False) for _ in range(2)])
 def forward(self,*,z,pair_mask,**unused):
  for layer in self.blocks:z=z+torch.tanh(layer(z))
  return None,z*pair_mask[...,None]
class SyntheticHost(nn.Module):
 """Only the equip-shaped test double is synthetic. The readers use the pinned code."""
 def __init__(self):
  super().__init__();self.n_blocks=2;self.c=64;self.c_z=128;self.relu=nn.ReLU()
  self.layernorm_z=nn.LayerNorm(128);self.layernorm_v=nn.LayerNorm(64)
  self.linear_no_bias_a=nn.Linear(108,64,bias=False);self.linear_no_bias_z=nn.Linear(128,64,bias=False)
  self.linear_no_bias_u=nn.Linear(64,128,bias=False);self.pairformer_stack=Stack()
  self.requires_grad_(False);self.eval()
 def single_template_forward(self,*,input_feature_dict,z,pair_mask,**unused):
  f=input_feature_dict
  need(len(f)==5,'native feature count')
  aa=F.one_hot(f['template_aatype'][0].long(),32).float();m=len(aa)
  a=torch.cat([f['template_distogram'][0],f['template_pseudo_beta_mask'][0,...,None],
   aa[None].expand(m,-1,-1),aa[:,None].expand(-1,m,-1),f['template_unit_vector'][0],
   f['template_backbone_frame_mask'][0,...,None]],-1)
  need(a.shape[-1]==108,'native columns')
  y=self.linear_no_bias_a(a)+self.linear_no_bias_z(z)
  return self.layernorm_v(self.pairformer_stack(z=y,pair_mask=pair_mask)[1])
def support(ifd):
 n=len(ifd['asym_id']);device=ifd['asym_id'].device
 mask=torch.zeros((n,n),device=device,dtype=torch.bool)
 for b in ifd.get('rna_tpl_blocks',[]):
  for k in b['slots']:
   ok=ifd['rna_tpl_anchor_mask'][k] & (ifd['rna_tpl_chain_slot'][k]==b['chain']) & (ifd['asym_id']==b['aid']) & ifd['rna_tpl_token_mask']
   mask|=ok[:,None]&ok[None,:]
 return mask
def bridge_delta(br,host,ifd,z):
 return br.compute_delta_fp32(host,ifd,z,z,g_ctx=z.new_tensor(1.),n_cycle=4,depth_feat=.5)
def probe(reader,q,policy):
 ifd,kw=example(q,policy=policy,seed='wave1a|'+q['key'])
 a,st=reader.attach_to_ifd(ifd,**kw)
 b,m=attach_verified(reader,ifd,query_bindings={q['aid']:q},**kw)
 return a,b,m
