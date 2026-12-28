"""Single-sequence temporal TS14k. Recompute native RiNALMo+Vienna inputs on the complete chain."""
from common import *
guard()
import numpy as np,torch,gc,random
sys.path.append(os.environ['PROTENIX_ROOT_DIR']+'/anaconda3/envs/vienna/lib/python3.12/site-packages')
sys.path.insert(0,str(W15))
from eval_wave15_scratch import load_scratch_ckpt,infer_scratch,UnifiedFeatureBank,CTX_MAP,ORIENTED_18_LW,TRANSPOSE_18_IDX,decode_mw
from train_rfmcofold_omni_scratch import seq_sha,norm_seq
from rfmcofold import vienna_provider as vienna
rin=Path(os.environ['RIN']);sys.path.insert(0,str(rin))
from extract import load_model
out=Path('ts14k_val39_2d')
seed=20261225
torch.set_num_threads(1);torch.set_num_interop_threads(1)
def main():
 assert active();verify('INPUT.sha256')
 paths=load('input/source.json')['hashes']
 assert paths[str(tsck)]=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18'
 idx=W15/'data/unified_feature_index.json'
 files={str(p):paths[str(p)] for p in (idx,W15/'eval_wave15_scratch.py',W15/'train_rfmcofold_omni_scratch.py',tsck)}
 files.update({str(rin/'extract.py'):'f5e2f9da4cf754f5cb17cb056289e572c8e991cb9b8977dcd43fa40b9dc430cf',str(rin/'weights/rinalmo_giga_pretrained.pt'):'cd93c3f21eb3e767373c9491192686b5846247bd1110693e453c1dd0f321c0db',str(vienna.__file__):sha(vienna.__file__)})
 for p,h in files.items():check(p,h)
 meta=load(tsck.parent/'DONE.json')
 assert meta['manifest']=='temporal' and meta['best_step']==10000 and meta['steps']==14000
 bank=UnifiedFeatureBank(idx)
 qs=sorted(queries(),key=lambda r:-r['L'])
 hits=[q['id']for q in qs if bank.resolve(q['seq'])]
 assert len(hits)==3
 log('verified weights, temporal run, bank coverage',hits)
 if '--check'in sys.argv:
  for q in qs:
   p,r=vienna.ensemble(q['seq'])
   a=np.load(out/q['id']/'rnafold_bpp.npy')
   assert np.max(np.abs(p.astype('f4')-a))<0.00026
  log('checked RNAfold inputs');return
 assert os.environ['CUDA_VISIBLE_DEVICES']=='1'and torch.cuda.device_count()==1 and '4090'in torch.cuda.get_device_name()
 torch.cuda.set_per_process_memory_fraction(.865,0);torch.set_grad_enabled(False)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
 status('T2-B 按序列重新计算 39 条全长 RiNALMo 和原生 Vienna 特征')
 model,alphabet=load_model("cuda");log('live RiNALMo loaded')
 info=[]
 for q in qs:
  assert active()
  s=q['seq'];n=q['L'];k=q['id'];d=out/k
  assert norm_seq(s)==s and seq_sha(s)==q['sequence_sha256']
  tokens=torch.tensor([alphabet.encode(s)],device='cuda')
  with torch.inference_mode():rep=model(tokens)['representation'][0,1:-1].float().cpu().numpy().astype('f2')
  assert rep.shape==(n,1280)and np.isfinite(rep).all()
  p,r=vienna.ensemble(s)
  assert p.shape==(n,n)and r.shape==(n,5) and np.max(np.abs(p.astype('f4')-np.load(d/'rnafold_bpp.npy')))<0.00026
  kw=dict(emb=rep,ens_pair=p,ens_res=r)
  bank._cache[seq_sha(s)]=kw
  info.append(dict(id=k,L=n,sha256_seq=seq_sha(s),bank_hit=k in hits,**{name+'_sha256':rawbytes(x)for name,x in kw.items()}))
  log('features',n,k)
 assert len(info)==39
 tsv(out/'input_features.tsv',info);del model,tokens;gc.collect();torch.cuda.empty_cache()
 model,ck=load_scratch_ckpt(tsck)
 log('loaded temporal model',ck.get('step'),ck.get('use_trunk_film'))
 assert ck['step']==ck['best_step']==10000 and ck['manifest']=='temporal' and ck['tag']==meta['tag']
 dump(out/'MODEL.json',dict(run=meta['tag'],steps=meta['steps'],best_step=meta['best_step'],manifest=meta['manifest'],seed=seed,fully_recomputed=True,feature_bank_hits=hits,fields=list(kw),context='pure_mono',recycles=4,no_MSA=True,no_reactivity=True,channels=ORIENTED_18_LW,transpose=TRANSPOSE_18_IDX,coarse=['nc_any','nc_H','nc_S'],cutoff_sparse=0.05,inputs=files))
 del ck
 rows=[]
 for i,q in enumerate(qs):
  assert active()
  s=q['seq'];n=q['L'];k=q['id'];d=out/k
  status(f'T2-B 全长时序权重推理 {k}，已完成 {i}/39，3D 检索独立于二维特征')
  gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
  st=time.monotonic()
  lay,g,u,v,w=infer_scratch(model,bank,[s],[n],ctx_id=CTX_MAP['pure_mono'],run_lw=True)
  assert len(g)==len(set(g))==n
  v=v[np.ix_(g,g)];w=w[np.ix_(g,g)]
  assert u.shape==(n,n)and v.shape==(n,n,3)and w.shape==(n,n,18)
  for a in (u,v,w):assert np.isfinite(a).all()and a.min()>=0 and a.max()<=1.000001
  errs=[float(np.max(np.abs(z-z.swapaxes(0,1))))for z in (u,v)]
  teq=float(np.max(np.abs(w-w.swapaxes(0,1)[:,:,TRANSPOSE_18_IDX])))
  assert errs[0]<.001 and teq<.01,(errs,teq)
  for field,a in zip(['p_cww','p_c3','p_lw18'],(u,v,w)):np.save(d/(field+'.npy'),a.astype('f2'))
  ii,jj,ll=np.where(w>.05)
  np.savez_compressed(d/'p_lw18_sparse.npz',i=ii.astype('i2'),j=jj.astype('i2'),channel=ll.astype('u1'),p=w[ii,jj,ll].astype('f4'),labels=np.array(ORIENTED_18_LW),length=n)
  edges=sorted(decode_mw(u,th=.45));np.save(d/'cww_mw045.npy',np.array(edges,'i2').reshape(-1,2))
  row=dict(id=k,L=n,n_cww_mw=len(edges),n_lw18_sparse_directed=len(ii),cww_asym=errs[0],coarse_asym=errs[1],lw18_transpose_max_abs=teq,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,sec=time.monotonic()-st)
  log('finished',row);rows.append(row);tsv(out/'index.tsv',rows)
  del u,v,w,lay
 assert len(rows)==39
 lock('PRED2D.sha256',['tsmodel.py','INPUT.sha256','ss_prior.py',*[p for p in out.rglob('*')if p.is_file()]])
 status('T2-B 已锁定 39/39 预测，待三维搜索及决策封存后统一测评')
if __name__=='__main__':main()
