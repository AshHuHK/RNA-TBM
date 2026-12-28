"""Model-free unit tests for the analytic gradient, rigid fit, masks and release window."""
from common import *
guard()
import torch,numpy as np
from branch import huber_descent,b1,b2,taper
torch.set_num_threads(1);torch.set_num_interop_threads(1)
torch.manual_seed(20261225)
N=31;z=torch.randn(N*4,3,dtype=torch.float64)*12;xyz=torch.randn(2,N*4,3,dtype=torch.float64)*10
ids=torch.arange(N).repeat_interleave(4);bead=torch.arange(N*4).reshape(N,4)[:,:3].reshape(-1)
rep=bead[2::3];a=(torch.arange(N)%5!=0).double()
fit=a[ids[bead]];fit=fit/fit.sum()
W=torch.rand(N,N,dtype=torch.float64);W=a[None]*a[:,None]*(W+W.T)/2;W.fill_diagonal_(0.)
prior=dict(a=a,ref=z,idx=ids,rep=rep,dist=torch.cdist(z[rep],z[rep]),W=W,fit=fit,bead=bead,center=(fit[:,None]*z[bead]).sum(0),denom=W.sum(1).clamp_min(1.0))
P=xyz[:,rep].clone().requires_grad_(True)
D=(torch.cdist(P,P,compute_mode='donot_use_mm_for_euclid_dist')-prior['dist']).abs()
loss=.5*(W*torch.where(D<3,.5*D.square(),3*(D-1.5))).sum()
g=torch.autograd.grad(loss,P)[0]
grad=huber_descent(P,prior);e=float((g-grad).abs().max().detach());assert e<1.e-8
rigid=z[:,[1,2,0]][None]+torch.tensor([[3.,-5.,1.],[-2.,9.,0.]])[:,None]
stream=torch.Generator().manual_seed(7)
u=b1(xyz,rigid,prior,0.,1.,stream);mask=a[ids]>0
fit_error=float((u[:,mask]-rigid[:,mask]).abs().max());assert fit_error<1.e-8
v=b2(xyz,prior,1.2)
assert torch.equal(u[:,~mask],xyz[:,~mask])and torch.equal(v[:,~mask],xyz[:,~mask])
assert (v-xyz).norm(dim=-1).max()<=1.65000001
assert all(taper(t,100,165)==0 for t in range(165,200)) and all(taper(t,70,155)==0 for t in range(155,200))
dump('GUIDANCE_TESTS.json',dict(huber_gradient_abs=e,rigid_recovery_abs=fit_error,hole_update=0.,release_checked=True,step_cap=1.65,utc=now()))
log('passed',e,fit_error)
