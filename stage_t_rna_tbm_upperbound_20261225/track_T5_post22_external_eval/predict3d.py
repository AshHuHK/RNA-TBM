"""Native query-only single-chain inference. No targets/labels opened in this process."""
from common import *
guard()
import numpy as np,torch,gc,copy
import numpy.core.numeric,numpy.core.multiarray
for leaf in ('','._multiarray_umath','.numeric','.multiarray'):
 if 'numpy.core'+leaf in sys.modules:sys.modules.setdefault('numpy._core'+leaf,sys.modules['numpy.core'+leaf])
sys.path.insert(0,str(H/'tmp/compat'))
import rdkit
log('RDKit runtime',rdkit.__version__)
from ss_adapter_v2.infer import Predictor,MU
from protenix.data.inference.infer_dataloader import InferenceDataset
from protenix.data.utils import make_msa_placeholder_features,save_structure_cif
from protenix.utils.seed import seed_everything
from protenix.model.sample_confidence import get_bin_centers,get_bin_params
torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
rootout=Path('protenix_v05_post22_preds');seed=20261225
def init():
 assert active();verify('INPUT.sha256')
 assert os.environ['CUDA_VISIBLE_DEVICES']=='0' and torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
 torch.cuda.set_per_process_memory_fraction(.865,0)
 seed_everything(seed,True);check(weight,wh)
 assert MU.MODEL_V05==weight.stem
 pr=Predictor.__new__(Predictor)
 cfg=MU.build_configs(ss=None,n_cycle=4,n_step=200,n_sample=5,dtype='bf16')
 cfg.enable_tf32=False;cfg.input_json_path=str(H/'input/protenix.json');cfg.dump_dir=str(H/rootout)
 cfg.infer_setting.dynamic_chunk_size=True;cfg.infer_setting.chunk_size_thresholds={'256':-1,'600':128,'760':96}
 assert not cfg.use_template and not cfg.use_rna_msa and cfg.model_name==weight.stem and cfg.mc_dropout_apply_rate==0.
 pr.configs=cfg;pr.kind=None;pr.device='cuda'
 pr.model,info=MU.build_model(cfg,device='cuda',native_state=MU.load_native_state(str(weight)))
 pr.model.requires_grad_(False).eval()
 assert info['n_missing_adapter_keys']==0 and getattr(pr.model,'ss_adapter',None)is None
 pr.dataset=InferenceDataset(cfg)
 assert not pr.dataset.use_template and not pr.dataset.use_rna_msa and pr.model.template_embedder.n_blocks==0
 d=dict(weight=str(weight),sha256=wh,model=cfg.model_name,seed=seed,N_sample=5,N_cycle=4,N_step=200,precision=cfg.dtype,tf32=False,no_templates=True,msa='single query only',gpu=str(torch.cuda.get_device_properties(0)),software=torch.__version__,load=info)
 dump(rootout/'MODEL.json',d);log('ready',d);return pr
def clock():
 torch.cuda.synchronize();return time.perf_counter()
def run(pr,q,dest,chunk,tri):
 t=clock();key=q['name'];seq=q['sequences'][0]['rnaSequence']['sequence'];n=len(seq)
 seed_everything(seed,True)
 data,at=pr.featurize(copy.deepcopy(q));f=data['input_feature_dict']
 make_msa_placeholder_features(f,include_msa_stack=True);f['msa']=f['msa'].long();data['N_msa'].fill_(1)
 assert f['msa'].shape==(1,n) and 'ss_feature' not in f and int(data['N_token'])==n
 ids=np.stack([np.flatnonzero(at.atom_name==tag) for tag in ['P',"C4'","C1'"]],axis=1)
 assert ids.shape==(n,3)and np.array_equal(at.res_id[ids[:,2]],np.arange(1,n+1))
 assert ''.join(at.res_name[ids[:,2]])==seq
 rep=np.flatnonzero(f['distogram_rep_atom_mask'].cpu().numpy());assert len(rep)==n
 names=at.atom_name[rep].astype(str);assert np.array_equal(names,np.array(['C4' if k in 'AG' else 'C2'if k in 'UC'else "C1'" for k in seq]))
 pr.configs.infer_setting.sample_diffusion_chunk_size=chunk
 if tri:pr.configs.infer_setting.chunk_size_thresholds={'760':tri}
 else:pr.configs.infer_setting.chunk_size_thresholds={'256':-1,'600':128,'760':96}
 m=pr.model;orig=m.get_pairformer_output;info={}
 bins=get_bin_centers(**get_bin_params(pr.configs.loss.distogram)).numpy()
 def trunk(*a,**kw):
  assert not info and kw['N_cycle']==4 and torch.is_autocast_enabled() and torch.get_autocast_dtype('cuda')==torch.bfloat16
  z=orig(*a,**kw)
  prob=torch.softmax(m.distogram_head(z[2]).float(),-1).cpu().numpy()
  assert prob.shape==(n,n,len(bins)) and np.isfinite(prob).all() and np.allclose(prob.sum(-1),1.,atol=1e-5)
  info.update(prob=prob,chunk_size=kw.get('chunk_size'),capture_utc=now())
  return z
 seed_everything(seed,True);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 m.get_pairformer_output=trunk
 log('start forward',key,n,len(at),chunk,tri)
 start=clock()
 try:pred=pr.predict(data,n_sample=5)
 finally:m.get_pairformer_output=orig
 end=clock();xyz=pred['coordinate'].float().cpu().numpy();assert xyz.shape==(5,len(at),3) and np.isfinite(xyz).all()
 v=xyz[:,ids,:];assert v.shape==(5,n,3,3)
 prob=info.pop('prob')
 rep_mean=prob@bins
 c1=v[:,:,2];c1d=np.linalg.norm(c1[:,:,None,:]-c1[:,None,:,:],axis=-1)
 np.savez(dest/'distogram.npz',p=prob.astype(np.float16),bin_centers=bins,representative_atom=names,expected_rep_distance=rep_mean,sample_c1_distance=c1d,mean_sample_c1_distance=c1d.mean(0))
 atom_to=f['atom_to_token_idx'].numpy();pl=[];confs=[]
 for i,c in enumerate(pred['summary_confidence']):
  cf={k:float(c[k])for k in ('plddt','ptm','ranking_score','gpde')}
  ap=pred['full_data'][i]['atom_plddt'].float().cpu().numpy()*100.
  assert np.isfinite(ap).all()and abs(cf['plddt']-float(ap.mean()))<1e-3
  rp=np.bincount(atom_to,ap,minlength=n)/np.bincount(atom_to,minlength=n)
  pl.append(rp);confs.append(dict(i=i,**cf,residue_mean=float(rp.mean())))
  save_structure_cif(atom_array=at,pred_coordinate=pred['coordinate'][i].float().cpu(),output_fpath=str(dest/f'sample_{i}.cif'),entity_poly_type=data['entity_poly_type'],pdb_id=f'{key}_{i}',save_wo_unresolved=False)
 sel=max(range(5),key=lambda i:confs[i]['ranking_score'])
 sp=max(range(5),key=lambda i:confs[i]['plddt'])
 np.savez(dest/'coords.npz',coords_3bead=v,sequence=np.array(seq),bead_order=np.array(['P',"C4'","C1'"]),plddt_res=np.array(pl,np.float32),**{name:np.array([c[name]for c in confs],dtype=np.float32) for name in ['plddt','ptm','ranking_score']})
 assert len(list(dest.glob('sample_*.cif')))==5
 row=dict(id=key,L=n,N_msa=1,seed=seed,n_atom=len(at),ranking_j=sel,plddt_j=sp,conf=confs,seq_sha256=hashlib.sha256(seq.encode()).hexdigest(),chunk=chunk,**info,wall_gpu_s=end-start,max_allocated_mib=torch.cuda.max_memory_allocated()/2**20,max_reserved_mib=torch.cuda.max_memory_reserved()/2**20,wall_all_s=clock()-t,completed=now(),hashes={str(p):sha(p)for p in sorted(dest.iterdir())if p.suffix in ('.npz','.cif')})
 dump(dest/'done.json',row)
 log('finished',key,sel,sp,row['wall_gpu_s'],row['max_allocated_mib'])
def main():
 pr=init();qs=load('input/protenix.json')
 qs.sort(key=lambda q:len(q['sequences'][0]['rnaSequence']['sequence']))
 assert len(qs)==47
 allr=[]
 for ix,q in enumerate(qs):
  assert active();key=q['name'];dest=rootout/key;dest.mkdir(exist_ok=True)
  if not (dest/'done.json').exists():
   for chunk,tri in [(None,None),(2,96),(1,64),(1,32)]:
    status(f"T5-A GPU 0 正在原生推理 {key}，完成 {ix}/47，每条 5 个候选，禁模板与外部 MSA")
    try:run(pr,q,dest,chunk,tri);break
    except torch.cuda.OutOfMemoryError:
     log('OOM retry',key,chunk,tri,torch.cuda.max_memory_allocated()/2**20)
     if tri==32:raise
    gc.collect();torch.cuda.empty_cache()
  r=load(dest/'done.json')
  for p,h in r['hashes'].items():check(p,h)
  allr.append({k:v for k,v in r.items()if k not in ('hashes','conf')});tsv(rootout/'index.tsv',allr)
  gc.collect();torch.cuda.empty_cache()
 assert len(allr)==47
 lock('PRED3D.sha256',['predict3d.py','INPUT.sha256',*[p for p in rootout.rglob('*') if p.is_file()]])
 status('T5-A 完成 47 个查询 235 个候选并锁定原生首选，准备 3D 检索和 2D 先验')
if __name__=='__main__':main()
