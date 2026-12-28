from mcommon import *
active()
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_grad_enabled(False)
torch.set_float32_matmul_precision('highest')
torch.cuda.set_per_process_memory_fraction(.36)
torch.manual_seed(159)
w=Path(os.environ['W15'])
sys.path.insert(0,str(w))
sys.path.append(os.environ['UP']+'/anaconda3/envs/vienna/lib/python3.12/site-packages')
from eval_wave15_scratch import load_scratch_ckpt,infer_scratch,UnifiedFeatureBank,CTX_MAP
from train_rfmcofold_omni_scratch import seq_sha
from rfmcofold import vienna_provider as vienna
ckpt=w/'runs/sweetspot_B_temporal_14k/best_scratch.pt'
assert digest(ckpt)=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18'
print('weights verified',now())
bank=UnifiedFeatureBank.__new__(UnifiedFeatureBank)
bank.index={};bank._cache={}
model,ck=load_scratch_ckpt(ckpt)
assert ck['step']==10000 and ck['manifest']=='temporal'
del ck

mode=sys.argv[1]
Q=load('meta/queries.json').values()if mode=='target'else load('reranker_refit/dev_queries.json')
seqs=sorted(set(q['seq']for q in Q),key=lambda s:(-len(s),s))
H,_,_=ri_load()
d=Path('prior/mono');d.mkdir(exist_ok=True)
out={}
for i,s in enumerate(seqs):
 k=sha(s);n=len(s);f=d/(k+'.npz')
 if not f.exists():
  p,r=vienna.ensemble(s)
  h=np.array(H[uid[s]])
  bank._cache={seq_sha(s):dict(emb=h,ens_pair=p,ens_res=r)}
  lay,g,u,_,_=infer_scratch(model,bank,[s],[n],ctx_id=CTX_MAP['pure_mono'],run_lw=False)
  assert p.shape==u.shape==(n,n)and np.isfinite(u).all()and np.isfinite(p).all()
  np.savez(f,vienna=p.astype('f2'),ts=u.astype('f2'))
 with np.load(f,allow_pickle=False)as z:
  for a in z.values():assert a.shape==(n,n)and np.isfinite(a).all()
 out[k]=dict(L=n,sha256=digest(f))
 if i%40==0:print(now(),i,len(seqs),n,torch.cuda.max_memory_allocated()//2**20)
save('prior/mono_'+mode+'.json',dict(model=str(ckpt),sha256=digest(ckpt),context='pure_mono',version=torch.__version__,peak_gpu_bytes=torch.cuda.max_memory_allocated(),reserved_gpu_bytes=torch.cuda.max_memory_reserved(),count=len(out),records=out))
print(now(),len(out))
