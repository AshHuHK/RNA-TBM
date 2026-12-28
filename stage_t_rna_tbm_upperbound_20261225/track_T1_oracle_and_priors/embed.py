from data import *
import time,types
import torch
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
 assert wt.min()>0
 h/=wt[:,None]
 h=h.astype(np.float16)
 assert np.isfinite(h).all()
 mean=unit(np.stack([h[a:b].astype('f').mean(0) for a,b in zip(offsets,offsets[1:])]))
 mx=unit(np.stack([h[a:b].max(0).astype('f') for a,b in zip(offsets,offsets[1:])]))
 return h,offsets,mean,mx
d=Path('rinalmo_train_per_nt')
d.mkdir(exist_ok=True)
qs=[q['seq'] for q in Q]
p=run([qs[0],qs[8],qs[13]])[0];r=run([qs[0]])[0]
cos=(p*r).sum(1)/np.linalg.norm(p,axis=1)/np.linalg.norm(r,axis=1)
print('padding check',float(cos.min()),float(cos.mean()))
assert cos.mean()>.995
h,off,mean,mx=extract(qs)
np.savez('rinalmo_val39.npz',qid=qids,seq_sha1=[sha(s) for s in qs],offsets=off,per_nt=h,mean=mean,max=mx)
print('val ready',len(h),time.time()-t0)
index={}
pieces=[]
i=0
while i<len(U):
 j=i+1
 while j<len(U) and sum(map(len,U[i:j+1]))<52000:j+=1
 name=f'nt_{i:04}_{j:04}.npy'
 path=d/name
 h,off,mean,mx=extract(U[i:j])
 np.save(path,h,allow_pickle=False)
 for k in range(i,j):
  index[sha(U[k])]=dict(row=k,shard=name,start=int(off[k-i]),stop=int(off[k-i+1]),length=len(U[k]),tids=[ids[int(z)]for z in np.flatnonzero(ui==k)],window_starts=startlist(len(U[k])))
 pieces.append((mean,mx))
 print(name,len(h),time.time()-t0,torch.cuda.max_memory_allocated()//2**20)
 i=j
save(d/'index.json',index)
np.savez('rinalmo_train_unique_pooled.npz',seq_sha1=[sha(s) for s in U],length=list(map(len,U)),mean=np.vstack([x[0]for x in pieces]),max=np.vstack([x[1]for x in pieces]),tid=ids,template_to_row=ui)
save('embedding_qc.json',dict(device=torch.cuda.get_device_name(0),torch=str(torch.__version__),parameters=sum(p.numel() for p in model.parameters()),autocast='bf16',store='float16',window=1022,min_overlap=254,edge_taper=128,x_to_n=True,train_x=sum(s.count('X')for s in U),val_x=sum(s.count('X')for s in qs),pad_single_cos_min=float(cos.min()),pad_single_cos_mean=float(cos.mean()),seconds=time.time()-t0,peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20))
