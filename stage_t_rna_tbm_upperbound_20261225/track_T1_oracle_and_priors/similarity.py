from data import *
import torch
from torch.nn.functional import normalize
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
z=np.load('rinalmo_val39.npz')
t=np.load('rinalmo_train_unique_pooled.npz')
assert np.array_equal(z['qid'],qids) and np.array_equal(t['tid'],ids)
x=normalize(torch.from_numpy(z['per_nt']).cuda().float(),dim=1)
yoff=z['offsets']
root=Path('rinalmo_train_per_nt')
idx=json.loads((root/'index.json').read_text())
res=np.empty((len(Q),len(U)),np.float32)
rev=np.empty_like(res)
def process(Y,off,first):
 # All residue cosine similarities. No contacts or coordinates used.
 for i,(a,b)in enumerate(zip(yoff,yoff[1:])):
  sims=x[a:b]@Y.T
  lengths=torch.as_tensor(np.diff(off),device='cuda')
  scores=torch.segment_reduce(sims.T.contiguous(),'max',lengths=lengths).mean(1)
  inverse=torch.segment_reduce(sims.max(0).values,'mean',lengths=lengths)
  res[i,first:first+len(scores)]=scores.cpu().numpy()
  rev[i,first:first+len(inverse)]=inverse.cpu().numpy()
torch.backends.cuda.matmul.allow_tf32=False
s=0
while s<len(U):
 rec=idx[sha(U[s])]
 shard=np.load(root/rec['shard'])
 Y=normalize(torch.from_numpy(shard).cuda().float(),dim=1)
 j=s;off=[0]
 while j<len(U)and idx[sha(U[j])]['shard']==rec['shard']:
  off.append(off[-1]+len(U[j]));j+=1
 assert off[-1]==len(Y)
 process(Y,np.array(off),s)
 print(rec['shard'],round(float(res[:,s:j].mean()),5),torch.cuda.max_memory_allocated()/2**20)
 s=j
mn=z['mean']@t['mean'].T
mx=z['max']@t['max'].T
pool=(mn+mx)/2
sym=(res+rev)/2
assert all(np.isfinite(o).all()for o in [mn,mx,res,rev])
np.savez('retrieval_scores.npz',seq=np.load('seq_score_unique.npy'),pooled_mean=mn,pooled_max=mx,pooled=pool,maxsim_q=res,maxsim_t=rev,maxsim=sym,combo=(pool+sym)/2,qid=qids,seq_sha1=t['seq_sha1'])
