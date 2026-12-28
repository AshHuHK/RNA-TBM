"""Condition only within a middle interval. Exact native EDM prefixes and matched random-number tails."""
from common import *
import torch,numpy as np
from protenix.model import generator as gen
import protenix.model.protenix as network
from protenix.model import sample_confidence as conf
SAMPLER=gen.sample_diffusion
def setup_grid():
 def prior(a,st,amp,d,scale):return dict(method=a,fork=st,alpha=amp,dstart=d,w_dist=scale)
 return {**{f'B1_{st}_{int(100*a)}':prior('B1',st,a,200,0.)for st in [100,130]for a in [.18,.50]},
         **{f'B2_{st}_{int(100*w)}':prior('B2',200,0.,st,w)for st in [70,105]for w in [.45,1.2]},
         'B12_115_85':prior('B12',115,.30,85,.65)}
def tensor(x):return torch.as_tensor(x,device='cuda')
def rng():return np.random.get_state(),torch.get_rng_state(),torch.cuda.get_rng_state()
def restore(s):
 np.random.set_state(s[0]);torch.set_rng_state(s[1]);torch.cuda.set_rng_state(s[2])
def same(x,y):
 return np.array_equal(x[0][1],y[0][1]) and x[0][2:]==y[0][2:]and torch.equal(x[1],y[1]) and torch.equal(x[2],y[2])
def taper(t,start,end):
 if t<start or t>=end:return 0.
 return min(1.,(end-t)/18.)
def make_prior(view,atm):
 a=tensor(view['confidence']);b=tensor(atm['bead']);r=tensor(view['full']);idx=tensor(atm['idx'])
 rep=b[:,2];p=r[rep]
 d=torch.cdist(p,p,compute_mode='donot_use_mm_for_euclid_dist')
 ix=torch.arange(len(a),device=a.device)
 sep=(ix[:,None]-ix[None,:]).abs()
 # Huber weights. Local neighbourhood plus a weak nonlocal term.
 W=a[:,None]*a[None,:]*((sep>=3)&(d<80))
 W*=torch.where(d<25,1.,torch.where(sep>=12,.12,0.))
 fit=(a[:,None]*tensor(view['observed'])).flatten();fit=fit/fit.sum().clamp_min(.001)
 center=(r[b.flatten()]*fit[:,None]).sum(0)
 return dict(a=a,ref=r,idx=idx,rep=rep,dist=d,W=W,fit=fit,bead=b.flatten(),center=center,denom=W.sum(1).clamp_min(1.0))
def huber_descent(P,pr):
 # Analytic gradient of sum_{i<j} W_ij h_3(||P_i-P_j||-D_ij), on C1'.
 # Apply the preconditioned update as a translation to every atom of the residue.
 d=torch.cdist(P,P,compute_mode='donot_use_mm_for_euclid_dist')
 g=(d-pr['dist']).clamp(-3.,3.)*pr['W']/d.clamp_min(1.e-5)
 grad=g.sum(-1,keepdim=True)*P-g@P
 return grad
def b2(x,pr,w):
 P=x[:,pr['rep']]
 g=huber_descent(P,pr)/pr['denom'][None,:,None]
 delta=g*(pr['a'][None,:,None]*w)
 delta=delta*(1.65/delta.norm(dim=-1,keepdim=True).clamp_min(1.65))
 return x-delta[:,pr['idx']]
def b1(x,pred,pr,sigma,alpha,stream):
 # Weighted proper rotation aligning the template with this sample's current x0 estimate.
 y=pred[:,pr['bead']]
 w=pr['fit'];cx=pr['center'];cy=(w[None,:,None]*y).sum(1,keepdim=True)
 h=((pr['ref'][pr['bead']]-cx)*w[:,None]).T@(y-cy)
 U,S,V=torch.linalg.svd(h)
 U[:,:,-1]*=torch.sign(torch.linalg.det(U@V))[:,None]
 aligned=(pr['ref']-cx)@(U@V)+cy
 z=torch.randn(x.shape,generator=stream,dtype=x.dtype,device=x.device)
 lam=alpha*pr['a'][pr['idx']][None,:,None]
 return x+lam*(aligned+sigma*z-x)
def branch_call(wrapped,configs,views,atm,seed,zero_test,results):
 """Wrap the existing native sampler, collect fork states, replay from the first changed step."""
 def execute(**kw):
  assert kw['diffusion_chunk_size']is None and kw['N_sample']>=1 and not results
  denoise=kw['denoise_net'];S=kw['noise_schedule'];host=S.detach().cpu()
  assert len(S)==201 and S[-1]==0 and torch.isfinite(S).all()
  starts={min(z['fork'],z['dstart'])for z in configs.values()}
  snapshots={};step=[0]
  def copy_state(**a):
   i=step[0];step[0]+=1
   x=denoise(**a)
   if i in starts:snapshots[i]=(a['x_noisy'].clone(),a['t_hat_noise_level'].clone(),x.clone(),rng(),{k:v for k,v in a.items()if k not in ('x_noisy','t_hat_noise_level')})
   return x
  native=wrapped(**{**kw,'denoise_net':copy_state})
  assert set(snapshots)==starts and step[0]==200 and native.ndim==3
  end_rng=rng()
  eta=kw['step_scale_eta'];gamma0=kw['gamma0'];gmin=kw['gamma_min'];scale=kw['noise_scale_lambda']
  results['meta']=dict(eta=float(eta),gamma0=float(gamma0),gamma_min=float(gmin),noise_scale=float(scale),schedule=host.tolist(),N_sample=len(native),dtype=str(native.dtype),amp=torch.is_autocast_enabled(),forks=sorted(starts))
  results['xyz']={}
  def run(spec,pr):
   start=min(spec['fork'],spec['dstart'])
   xn,th,y,state,params=snapshots[start];restore(state)
   gen_anchor=torch.Generator(device='cuda').manual_seed(seed+405)
   for t in range(start,200):
    c=S[t+1]
    if t!=start:
     x=gen.centre_random_augmentation(x_input_coords=x,N_sample=1).squeeze(dim=-3).to(native.dtype)
     gamma=float(gamma0) if bool(host[t+1]>gmin)else 0
     th=S[t]*(1+gamma)
     dv=torch.sqrt(th**2-S[t]**2)
     xn=x+scale*dv*torch.randn(size=x.shape,device=x.device,dtype=x.dtype)
     th=th.reshape(1).expand(len(x)).to(native.dtype)
     y=denoise(x_noisy=xn,t_hat_noise_level=th,**params)
    w=spec['w_dist']*taper(t,spec['dstart'],155)
    if w:y=b2(y,pr,w)
    delta=(xn-y)/th[...,None,None];dt=c-th
    x=xn+eta*dt[...,None,None]*delta
    a=spec['alpha']*taper(t,spec['fork'],165)
    if a:x=b1(x,y,pr,c,a,gen_anchor)
   assert torch.isfinite(x).all() and same(end_rng,rng()),'nonfinite or unequal diffusion random streams'
   return x
  if zero_test:
   replay=run(dict(fork=min(starts),alpha=0.,dstart=200,w_dist=0.),None)
   err=(replay-native).abs().max().item()
   log('zero-control max deviation',err);assert err<1.e-5
   results['meta']['no_guidance_replay_max_error']=err
  for src,v in views.items():
   pr=make_prior(v,atm)
   for name,spec in configs.items():
    assert active()
    arm=src+'__'+name
    results['xyz'][arm]=run(spec,pr)
    log('tail',arm,len(native))
  restore(end_rng)
  return native
 return execute
def predict_set(pr,data,n,configs,views,atm,seed,zero_test=False):
 m=pr.model;orig=network.sample_diffusion;head=m.run_confidence_head;summary=conf.compute_full_data_and_summary
 states={};capture={}
 assert orig is SAMPLER
 def ch(**kw):
  capture['head']={k:v.clone() if k in ('s_inputs','s_trunk','z_trunk') else v for k,v in kw.items() if k!='x_pred_coords'}
  return head(**kw)
 def su(**kw):
  capture['summary']={k:v for k,v in kw.items()if k not in ('plddt_logits','pae_logits','pde_logits','atom_coordinate')}
  return summary(**kw)
 network.sample_diffusion=branch_call(orig,configs,views,atm,seed,zero_test,states)
 m.run_confidence_head=ch;conf.compute_full_data_and_summary=su
 try:native=pr.predict(data,n_sample=n)
 finally:network.sample_diffusion=orig;m.run_confidence_head=head;conf.compute_full_data_and_summary=summary
 def decode(x,sums,full):
  xyz=x.float().cpu().numpy();idx=atm['idx'];weights=np.bincount(idx)
  assert np.isfinite(xyz).all()and len(sums)==len(full)==n
  out={k:np.array([float(c[k])for c in sums],dtype='f4')for k in ('plddt','ptm','ranking_score')}
  atoms=[c['atom_plddt'].float().cpu().numpy()*100 for c in full]
  assert np.allclose([p.mean()for p in atoms],out['plddt'],atol=.001)
  out['plddt_res']=np.array([np.bincount(idx,p)/weights for p in atoms],dtype='f4')
  out['coords_3bead']=xyz[:,atm['bead']]
  out['full']=xyz
  assert all(np.isfinite(x).all()for x in out.values())
  return out
 out={'native':decode(native['coordinate'],native['summary_confidence'],native['full_data'])}
 del native
 def forward_head(x):
  inp={k:v.clone() if k in ('s_inputs','s_trunk','z_trunk')else v for k,v in capture['head'].items()}
  with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
   pl,pa,pd,_=head(x_pred_coords=x,**inp)
  su,full=summary(**capture['summary'],pae_logits=pa.float(),plddt_logits=pl.float(),pde_logits=pd.float(),atom_coordinate=x.float())
  return decode(x,su,full)
 if zero_test:
  d=forward_head(tensor(out['native']['full']));errs={k:float(abs(d[k]-out['native'][k]).max())for k in ('plddt','ptm','ranking_score')}
  log('head replay max error',errs);assert max(errs.values())<1.e-3
  states['meta']['head_replay']=errs
 for k,x in states['xyz'].items():out[k]=forward_head(x)
 return out,states['meta']
