"""GPU synthetic bridge tests + real CPU 2-rank DDP with bounded gloo workers."""
from interfaces import *
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
import datetime,copy,os
from compat import emit
def bitwise(a,b):
 return a.dtype==b.dtype and a.shape==b.shape and torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))
def fp(state):
 h=hashlib.sha256()
 for k,t in sorted(state.items()):
  h.update(str(k).encode())
  if isinstance(t,torch.Tensor):h.update(t.detach().cpu().contiguous().numpy().tobytes())
  elif isinstance(t,dict):h.update(fp(t).encode())
  else:h.update(str(t).encode())
 return h.hexdigest()
def fake(device='cpu'):
 # Two independent RNA blocks plus two protein tokens; span is a synthetic unit test.
 n=15;L=2
 aid=torch.tensor([1]*7+[2]*6+[3]*2,device=device)
 xy=torch.randn(L,n,3,device=device)*4
 mask=torch.ones(L,n,device=device,dtype=torch.bool);mask[:,13:]=False;mask[1,[5,9]]=False
 chain=(aid-1)[None].expand(L,n).clone();chain[~mask]=-1
 slots=[dict(chain=i,aid=i+1,cols=torch.where(aid==i+1)[0],slots=[0,1],
      slot_entities={0:'exampleA',1:'exampleB'},orig_pos=torch.arange(int((aid==i+1).sum()),device=device)) for i in range(2)]
 frame=mask.clone();frame[:,2]=False
 data=dict(anchor_mask=mask,anchor=xy,origin=xy.clone(),axes=torch.eye(3,device=device).expand(L,n,3,3).clone(),
   align_conf=mask.float()*.85,frame_mask=frame,chain_slot=chain,aatype=torch.randint(21,25,(L,n),device=device),
   seq_id=mask.float()*.75,coverage=mask.float()*.95,missing_rinalmo=mask.float()*0,
   blocks=slots,has=True,zero_geom=False,token_mask=aid<3)
 return dict(asym_id=aid,**{'rna_tpl_'+k:v for k,v in data.items()})
def empty(ifd,label):
 d=dict(asym_id=ifd['asym_id'],rna_tpl_has=False,rna_tpl_blocks=[],rna_tpl_token_mask=ifd['rna_tpl_token_mask'].clone())
 if label=='onehop':d['rna_tpl_token_mask'].zero_()
 if label=='K0':d.update(rna_tpl_anchor=ifd['rna_tpl_anchor'][:0])
 return d
class Branch(nn.Module):
 def __init__(self,kind,init_zero_u=True):
  super().__init__();self.kind=kind
  self.host=SyntheticHost()
  if kind=='111':
   self.extra=Fixed.V2RNATemplateBridge(self.host,use_mutual_consistency=False,max_rel_rms=.015)
   need(self.extra.c_z==128 and not self.extra.use_mutual_consistency and self.extra.max_rel_rms==.015,'configuration')
   need(sum(p.numel() for p in self.extra.parameters())==15301,'111 params')
  else:
   self.extra=N.NativeRNATemplateEmbedder(self.host)
   need(init_zero_u is True,'zero init required')
   with torch.no_grad():self.projection().zero_()
  need(all(p.requires_grad==k.startswith('extra.') for k,p in self.named_parameters()),'trainable whitelist')
  need(torch.count_nonzero(self.projection())==0,'projection init')
 def projection(self):return self.extra.W0.weight if self.kind=='111' else self.extra.embedder.linear_no_bias_u.weight
 def train(self,mode=True):
  super().train(mode);self.host.eval();return self
 def forward(self,ifd,z,final=True,rnp=False):
  # Synthetic MSA residual path shared by both arms. No coordinate predictor or H800 weights.
  pre=z;post=z+.15*torch.tanh(z)
  if not final or rnp or not ifd.get('rna_tpl_has',False):return post,torch.zeros_like(z)
  if self.kind=='111':
   d=self.extra.compute_delta_fp32(self.host,ifd,pre,post,g_ctx=z.new_tensor(1.),n_cycle=4,depth_feat=.4)
   if d is None:return post,torch.zeros_like(z)
   return post+d,d
  d=self.extra(ifd,pre)
  if d is None:return post,torch.zeros_like(z)
  a=pre+d
  return a+.15*torch.tanh(a),d
def test107(d):
 b=d['rna_tpl_blocks'][0]
 full,mask,_,_=Fixed.features111_v2(d,0,b)
 zero,m,_,_=Fixed.features111_v2(d,0,b,zero_geom=True)
 old,_,_,_=B.features111_v2(d,0,b,zero_geom=True)
 expect=full.clone();expect[:,:,:39]=0;expect[:,:,104:107]=0
 need(bitwise(mask,m) and bitwise(expect,zero) and bitwise(full[...,107],zero[...,107]),'zero geometry leakage')
 raw=int((old[...,107]!=full[...,107]).sum().item());need(raw>0,'positive control missing')
 return dict(original_changes=raw,fixed_changes=0,same_mask=True,only_zeroed=[[0,38],[104,106]],isolated_variant_sha256=Fixed.variant_sha256)
def gpu_probe(kind,d,z,target):
 torch.manual_seed(3371)
 b=Branch(kind,init_zero_u=True).to(z.device).train()
 frozen=fp(b.host.state_dict())
 opt=torch.optim.AdamW(b.extra.parameters(),lr=3e-4,weight_decay=.001)
 ref=z+.15*torch.tanh(z);support_mask=support(d)
 records=[]
 for step in [1,2]:
  for name in ['empty','K0','all_rejected','all_occluded','onehop','rnp_bypass','earlier_cycle']:
   test=d if name in ('rnp_bypass','earlier_cycle') else empty(d,name)
   before=torch.cuda.get_rng_state();out,dx=b(test,z,final=name!='earlier_cycle',rnp=name=='rnp_bypass')
   need(bitwise(ref,out) and torch.count_nonzero(dx)==0 and bitwise(before,torch.cuda.get_rng_state()),name)
  before=torch.cuda.get_rng_state();opt.zero_grad(set_to_none=True)
  out,dx=b(d,z)
  need(bitwise(before,torch.cuda.get_rng_state()),'active rng')
  need(torch.isfinite(out).all() and (dx[~support_mask]==0).all(),'nonlocal or nonfinite')
  if step==1:need(bitwise(out,ref) and not torch.count_nonzero(dx),'step0 parity')
  else:need(dx[support_mask].abs().max().item()>0,'positive activation')
  rel=[]
  for ix in [1,2]:
   within=(d['asym_id']==ix)
   mask=support_mask&within[:,None]&within[None,:]
   ratio=float(dx[mask].detach().square().mean().sqrt()/ref[mask].square().mean().sqrt())
   if kind=='111':need(ratio<=.0150001,'cap exceeded')
   rel.append(ratio)
  loss=((out-target).square()).mean();loss.backward()
  grads={name:float(p.grad.norm()) for name,p in b.extra.named_parameters() if p.grad is not None}
  g=float(b.projection().grad.norm())
  inside={name:v for name,v in grads.items() if not name.endswith(('W0.weight','linear_no_bias_u.weight'))}
  need(all(math.isfinite(v) for v in grads.values()) and g>0,'output gradient')
  if step==2:need(max(inside.values())>0,'upstream gradient')
  need(all(p.grad is None for p in b.host.parameters()) and not b.host.training,'host unfrozen')
  opt.step();need(frozen==fp(b.host.state_dict()),'host mutated')
  records.append(dict(step=step,projection_gradient=g,max_inner_gradient=max(inside.values()),total_nonzero=sum(v>0 for v in grads.values()),
      support_pairs=int(support_mask.sum()),max_abs_off_support=float(dx[~support_mask].detach().abs().max()),relative_rms=rel))
 if kind=='111':
  with torch.no_grad():
   b.projection().mul_(1000)
   _,large=b(d,z)
   need(b.extra.cap_hits>=2 and b.extra.last_stats['rel_rms_mean']<=.0150001,'cap positive control')
 return dict(columns=int(kind),insertion='last-cycle Post-MSA' if kind=='111' else 'Pre-MSA, init_zero_u=True',step0_bitwise=True,
  frozen_host_sha256=frozen,trainable_synthetic_params=sum(p.numel() for p in b.extra.parameters()),
  inactive_checks_per_step=7,steps=records,cap_stress_pass=(True if kind=='111' else None))
class DDPTraining(nn.Module):
 def __init__(self,kind):
  super().__init__();self.branch=Branch(kind)
 def forward(self,inputs,z,target):
  pred,_=self.branch(inputs,z)
  # The zero term activates every reducer hook even on a rank without a slot.
  aux=sum(p.flatten()[0]*0 for p in self.branch.extra.parameters())
  return aux+((pred-target)**2).mean()*float(inputs['rna_tpl_has'])
def gloo_factory(store,rank,size,timeout):
 opts=dist.ProcessGroupGloo._Options()
 opts._devices=[dist.ProcessGroupGloo.create_device(interface='lo')];opts._threads=1;opts._timeout=timeout
 return dist.ProcessGroupGloo(store,rank,size,opts)
def ddp_worker(rank,path,tmp):
 os.sched_setaffinity(0,{48+rank,50+rank,112+rank})
 torch.set_num_threads(1);torch.manual_seed(20261229)
 dist.Backend.register_backend('limited_gloo',gloo_factory,devices=['cpu'])
 dist.init_process_group('limited_gloo',init_method='file://'+path,world_size=2,rank=rank,timeout=datetime.timedelta(seconds=90))
 try:
  reports=[]
  for kind in ['111','108']:
   model=DDPTraining(kind).train()
   wrapped=DDP(model,broadcast_buffers=False)
   params=list(wrapped.module.branch.extra.parameters())
   opt=torch.optim.AdamW(params,lr=.002,weight_decay=.1)
   ema=[p.detach().clone() for p in params]
   def stamp():return [fp(model.state_dict()),fp(opt.state_dict()),fp(dict(enumerate(ema)))]
   d=fake();z=torch.randn(15,15,128);target=torch.randn_like(z)
   def batch(active):
    ctx=d if active else empty(d,'empty')
    n=torch.tensor([int(active)],dtype=torch.int64)
    dist.all_reduce(n);count=int(n.item())
    if count==0:return None
    opt.zero_grad(set_to_none=True)
    loss=wrapped(ctx,z,target)*2./count;loss.backward()
    grad=wrapped.module.branch.projection().grad.detach().clone()
    need(torch.isfinite(grad).all() and grad.norm()>0,'ddp grad')
    opt.step()
    with torch.no_grad():
     for p,m in zip(params,ema):m.mul_(.9).add_(p,alpha=.1)
    return grad
   reference=copy.deepcopy(model)
   reference(d,z,target).backward()
   unit=reference.branch.projection().grad
   before=stamp()
   grad=batch(rank==0)
   after=stamp()
   need(all(a!=b for a,b in zip(before,after)),'live update')
   peer=[torch.zeros_like(grad) for _ in range(2)]
   dist.all_gather(peer,grad);need(bitwise(peer[0],peer[1]),'one empty unsynced')
   # Compare against the unscaled single-active-rank gradient.
   need(bitwise(grad,unit),'ddp scale mismatch')
   need(batch(False) is None and stamp()==after,'all empty update')
   reports.append(dict(kind=kind,gradient=float(grad.norm()),grad_sha=fp({'g':grad}),fingerprints=after))
  Path(tmp,f'rank{rank}.json').write_text(canon(reports))
 finally:dist.destroy_process_group()
def ddp_probe():
 with tempfile.TemporaryDirectory(dir=W/'tmp') as temp:
  # CPU-only, local interface, before any CUDA initialization.
  torch.multiprocessing.start_processes(ddp_worker,args=(str(Path(temp)/'localgroup'),temp),nprocs=2,join=True,start_method='fork')
  one,two=[json.loads(Path(temp,f'rank{k}.json').read_text()) for k in range(2)]
  need(one==two,'ddp parameter/optimizer/ema state divergence')
 return dict(backend='CPU ProcessGroupGloo, loopback, one worker per rank',world_size=2,one_empty_synced=True,identical_to_single_active_gradient=True,both_empty_no_step=True,evidence=one)
def main():
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 ddp=ddp_probe()
 need(os.environ.get('CUDA_VISIBLE_DEVICES')=='1' and torch.cuda.device_count()==1,'device isolation')
 torch.manual_seed(239)
 torch.cuda.set_per_process_memory_fraction(0.40,0)
 torch.cuda.reset_peak_memory_stats()
 d=fake('cuda');z=torch.randn(15,15,128,device='cuda');target=torch.randn_like(z)
 result=dict(ddp=ddp,frame_107=test107(d),branches={k:gpu_probe(k,d,z,target) for k in ('111','108')})
 need(result['branches']['111']['frozen_host_sha256']==result['branches']['108']['frozen_host_sha256'],'unmatched frozen host')
 torch.cuda.synchronize()
 result.update(scope='synthetic host and tensors, exact reader code except isolated Bridge frame control; no training weights',passed=True,
   device=torch.cuda.get_device_name(),visible_device='1',peak_reserved_bytes=torch.cuda.max_memory_reserved(),
   peak_allocated_bytes=torch.cuda.max_memory_allocated(),torch=torch.__version__)
 emit('h2_contract_report.json',result)
 print('H2 PASS',result['frame_107'],result['peak_reserved_bytes'])
if __name__=='__main__':main()
