from pathlib import Path
import os,sys,json
assert Path.cwd()==Path(os.environ['E'])
import numpy as np
def check_device():
 assert torch.cuda.device_count()==1 and os.environ['CUDA_VISIBLE_DEVICES']=='0'
 torch.cuda.set_per_process_memory_fraction(.35,0)
import time,types
import torch
check_device()
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
sys.path.append(os.environ['UP']+'/anaconda3/envs/RNArank/lib/python3.10/site-packages')
sys.path.insert(0,os.environ['RI'])
# extract.load_model uses native attention only. Reject any call to a flash-only symbol.
def unsupported(*args,**kwargs):raise RuntimeError("Flash disabled")
for name,fields in [('flash_attn','flash_attn_varlen_qkvpacked_func flash_attn_qkvpacked_func'),('flash_attn.layers.rotary','RotaryEmbedding'),('flash_attn.bert_padding','unpad_input pad_input')]:
 mod=types.ModuleType(name)
 for f in fields.split():setattr(mod,f,unsupported)
 sys.modules[name]=mod
from extract import load_model
t0=time.time()
print('loading',torch.__version__,torch.cuda.get_device_name(0))
model,alphabet=load_model('cuda:0')
print('ready',time.time()-t0)
def startlist(L):
 if L<=1022:return [0]
 # even spacing, at least 254 nt overlap
 return np.linspace(0,L-1022,int(np.ceil((L-1022)/768))+1).round().astype(int).tolist()
def canon(s):return s.replace('X','N')
def unit(x):
 return x/np.linalg.norm(x,axis=1,keepdims=True)
@torch.inference_mode()
def run(seqs):
 tokens=torch.as_tensor(alphabet.batch_tokenize([canon(s) for s in seqs]),device='cuda')
 assert not tokens.eq(alphabet.unk_idx).any()
 with torch.autocast('cuda',dtype=torch.bfloat16):
  res=model(tokens)['representation'][:,1:-1].float()
 y=res.cpu().numpy()
 assert y.shape[2]==1280 and np.isfinite(y).all()
 return [a[:len(s)] for a,s in zip(y,seqs)]
def extract(seqs):
 lens=np.array(list(map(len,seqs)))
 tasks=sorted([(min(len(s),1022),i,a) for i,s in enumerate(seqs) for a in startlist(len(s))],reverse=True)
 offsets=np.r_[0,lens.cumsum()]
 total=offsets[-1]
 h=np.zeros((total,1280),np.float32)
 wt=np.zeros(total,np.float32)
 z=0
 while z<len(tasks):
  l=tasks[z][0]+2
  b=max(1,min(80,6200//l,4300000//l**2))
  batch=tasks[z:z+b]
  xx=run([seqs[i][a:a+n] for n,i,a in batch])
  for (n,i,a),x in zip(batch,xx):
   ii=slice(offsets[i]+a,offsets[i]+a+n)
   w=np.minimum(np.minimum(1+np.arange(n),n-np.arange(n)),128).astype(np.float32) if lens[i]>1022 else np.ones(n,np.float32)
   h[ii]+=x*w[:,None];wt[ii]+=w
  z+=len(batch)
  if z%100 < len(batch):print(z,time.time()-t0)
 assert wt.min()>0
 h/=wt[:,None]
 h=h.astype(np.float16)
 assert np.isfinite(h).all()
 mean=unit(np.stack([h[a:b].astype('f').mean(0) for a,b in zip(offsets,offsets[1:])]))
 mx=unit(np.stack([h[a:b].max(0).astype('f') for a,b in zip(offsets,offsets[1:])]))
 return h,offsets,mean,mx

S=json.loads(Path('meta/sequences.json').read_text())
assert max(map(len,S))<=738
h,off,means,maxes=extract(S)
np.save('prior/ri.npy',h,allow_pickle=False)
np.savez('prior/ri_pool.npz',off=off,means=means,maxes=maxes)
r=dict(n=len(S),seconds=time.time()-t0,total_nt=len(h),precision='bf16-native/fp16-storage',torch=torch.__version__,peak_gpu_bytes=torch.cuda.max_memory_allocated(),reserved_gpu_bytes=torch.cuda.max_memory_reserved())
Path('prior/ri_run.json').write_text(json.dumps(r)+'\n')
print(r)
