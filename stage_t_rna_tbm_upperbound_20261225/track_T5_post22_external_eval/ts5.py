from common import *
guard()
import numpy as np
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
torch.cuda.set_per_process_memory_fraction(.35)
torch.manual_seed(159)
w=Path(os.environ['W15'])
sys.path.insert(0,str(w))
sys.path.append(os.environ['UP']+'/anaconda3/envs/vienna/lib/python3.12/site-packages')
from eval_wave15_scratch import load_scratch_ckpt,infer_scratch,UnifiedFeatureBank,CTX_MAP
from train_rfmcofold_omni_scratch import seq_sha
from rfmcofold import vienna_provider as vienna
ckpt=w/'runs/sweetspot_B_temporal_14k/best_scratch.pt'
assert sha(ckpt)=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18'
print('weights verified',now())
bank=UnifiedFeatureBank.__new__(UnifiedFeatureBank)
bank.index={};bank._cache={}
model,ck=load_scratch_ckpt(ckpt)
assert ck['step']==10000 and ck['manifest']=='temporal'
del ck
d=Path('features');d.mkdir(exist_ok=True)
for q in sorted(queries(),key=lambda x:-x['L']):
 s=q['seq'];n=len(s);k=q['id']
 if (d/(k+'.npz')).exists():continue
 p,r=vienna.ensemble(s)
 h=np.load(d/(k+'_ri.npy'))
 bank._cache={seq_sha(s):dict(emb=h,ens_pair=p,ens_res=r)}
 lay,g,u,_,_=infer_scratch(model,bank,[s],[n],ctx_id=CTX_MAP['pure_mono'],run_lw=False)
 assert p.shape==u.shape==(n,n)and np.isfinite(u).all()
 np.savez(d/(k+'.npz'),vienna=p.astype('f2'),ts=u.astype('f2'))
 print(k,n,round(float(u.max()),4),torch.cuda.max_memory_allocated()/2**20)
