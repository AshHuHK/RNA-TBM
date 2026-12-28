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
phase=sys.argv[1];rootout=Path('pilot' if phase=='pilot' else 'routeB_val39_preds');seed=20261225
def init():
 assert active();verify('PILOT_INPUT.sha256')
 assert os.environ['CUDA_VISIBLE_DEVICES']=='1' and torch.cuda.device_count()==1 and '4090' in torch.cuda.get_device_name()
 torch.cuda.set_per_process_memory_fraction(.865,0)
 seed_everything(seed,True);check(weight,wh)
 assert MU.MODEL_V05==weight.stem
 pr=Predictor.__new__(Predictor)
 cfg=MU.build_configs(ss=None,n_cycle=4,n_step=200,n_sample=num,dtype='bf16')
 cfg.enable_tf32=False;cfg.input_json_path=str(H/'input/protenix.json');cfg.dump_dir=str(H/rootout)
 cfg.infer_setting.dynamic_chunk_size=True;cfg.infer_setting.chunk_size_thresholds={'256':-1,'600':128,'760':96}
 assert not cfg.use_template and not cfg.use_rna_msa and cfg.model_name==weight.stem and cfg.mc_dropout_apply_rate==0.
 pr.configs=cfg;pr.kind=None;pr.device='cuda'
 pr.model,info=MU.build_model(cfg,device='cuda',native_state=MU.load_native_state(str(weight)))
 pr.model.requires_grad_(False).eval()
 assert info['n_missing_adapter_keys']==0 and getattr(pr.model,'ss_adapter',None)is None
 pr.dataset=InferenceDataset(cfg)
 assert not pr.dataset.use_template and not pr.dataset.use_rna_msa and pr.model.template_embedder.n_blocks==0
 d=dict(weight=str(weight),sha256=wh,model=cfg.model_name,seed=seed,N_sample=num,N_cycle=4,N_step=200,precision=cfg.dtype,tf32=False,no_templates=True,msa='single query only',gpu=str(torch.cuda.get_device_properties(0)),software=torch.__version__,load=info)
 dump(rootout/'MODEL.json',d);log('ready',d);return pr
def clock():
 torch.cuda.synchronize();return time.perf_counter()
from anchors import *
from branch import setup_grid,predict_set
num=3 if phase=='pilot'else 5
def emit(p,at,y,pol,name):
 save_structure_cif(atom_array=at,pred_coordinate=torch.tensor(y),output_fpath=str(p),entity_poly_type=pol,pdb_id=name,save_wo_unresolved=False)
def run(pr,q,D,spec,dest,zero):
 k=q['id'];n=q['L'];seq=q['seq'];t=clock()
 seed_everything(seed,True)
 data,at=pr.featurize({'name':k,'sequences':[{'rnaSequence':{'sequence':seq,'count':1}}]})
 f=data['input_feature_dict'];make_msa_placeholder_features(f,include_msa_stack=True);f['msa']=f['msa'].long();data['N_msa'].fill_(1)
 assert f['msa'].shape==(1,n)and int(data['N_token'])==n and 'ss_feature'not in f
 atm=atoms(at,f,seq)
 np.savez(dest/'atoms.npz',seq=np.array(seq),**atm)
 ref=views(q,D,phase);desc={}
 for key,v in ref.items():
  v['full']=complete(v['coords'],atm);desc[key]=describe(v)
  assert np.array_equal(v['full'][atm['bead']],v['coords'])
  np.savez(dest/(key+'_raw.npz'),**packed(v))
  emit(dest/(key+'_ccd_proxy.cif'),at,v['full'],data['entity_poly_type'],k+'_'+key+'_proxy')
 seed_everything(seed,True);gc.collect();torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
 pr.configs.infer_setting.sample_diffusion_chunk_size=None
 start=clock()
 log('start native and branches',k,n,len(at),num,len(spec),list(ref))
 models,meta=predict_set(pr,data,num,spec,ref,atm,seed,zero)
 end=clock()
 assert len(models)==1+len(spec)*len(ref)
 arms={}
 for arm,v in models.items():
  base=dest/arm;base.mkdir(exist_ok=True)
  np.savez(base/'coords.npz',**v)
  i=int(np.argmax(v['ranking_score']))
  for j,y in enumerate(v['full']):
   if phase=='val'or j==i:emit(base/f'sample_{j}.cif',at,y,data['entity_poly_type'],f'{k}_{arm}_{j}')
  arms[arm]=dict(j=i,plddt=float(v['plddt'][i]),ptm=float(v['ptm'][i]),ranking=float(v['ranking_score'][i]))
 row=dict(id=k,L=n,n_atom=len(at),n_samples=num,seed=seed,templates=desc,arms=arms,meta=meta,batch_seconds=end-start,total_seconds=clock()-t,peak_alloc_mib=torch.cuda.max_memory_allocated()/2**20,peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20,utc=now(),hashes={str(p):sha(p)for p in dest.rglob('*')if p.is_file()and p.suffix in ('.npz','.cif')})
 dump(dest/'done.json',row);log('done',k,row['batch_seconds'],row['peak_alloc_mib'])
def main():
 assert phase in ('pilot','val')and active()
 if phase=='pilot':
  assert not Path('LOCKED_T4_CONFIG.json').exists()
  spec=setup_grid();qs=load('input/pilot.json')
  if not (rootout/'grid.json').exists():dump(rootout/'grid.json',spec)
  else:assert load(rootout/'grid.json')==spec
 else:
  verify('LOCKED_T4.sha256');verify('VAL_INPUT.sha256')
  cfg=load('LOCKED_T4_CONFIG.json')
  assert cfg['val_N_sample']==num
  spec=cfg['grid'];qs=load('input/val.json')
  assert len(qs)==39
 D={r['tid']:r for r in load_corpus('train_templates')}
 check(corpus/'train_templates.pkl',load('input/pilot_sources.json')[str(corpus/'train_templates.pkl')])
 pr=init()
 for j,q in enumerate(sorted(qs,key=lambda r:r['L'])):
  assert active()
  k=q['id'];dest=rootout/k;dest.mkdir(exist_ok=True)
  if not (dest/'done.json').exists():
   status(f"T4 {phase} 已完成 {j}/{len(qs)}，正在运行 {k}，每臂 {num} 个样本，原生共享前缀，末段释放")
   run(pr,q,D,spec,dest,j==0)
  r=load(dest/'done.json')
  assert set(r['arms'])=={'native'}|{src+'__'+key for src in r['templates']for key in spec}
  for p,h in r['hashes'].items():check(p,h)
  gc.collect();torch.cuda.empty_cache()
 lock('PILOT_PRED.sha256' if phase=='pilot'else 'VAL_PRED.sha256',['PILOT_INPUT.sha256','infer.py','branch.py','anchors.py',*[p for p in rootout.rglob('*')if p.is_file()]])
 status(f"T4 {phase} 完成 {len(qs)} 条完整扩散，正在核验物理指标和置信度")
if __name__=='__main__':main()
