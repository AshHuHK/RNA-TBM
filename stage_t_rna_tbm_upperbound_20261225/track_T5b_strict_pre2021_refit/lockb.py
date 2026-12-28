from commonb import *
active()
assert os.environ.get('T3_MODE','blind')=='blind'
old=T3/'LOCKED_T3_CONFIG.json'
assert digest(old)=='1d4dc6490bcca293a3873d44d9c89fbd12a9c8372cae3e35e7996b1c7c566b4c'
base=load(old)['payload']
for file in ['devfit.py','split.py','dev2d.py','rfdev.sh','rfdev_pp.py','affine.so','omni.py','fold.py']:
 assert digest(file)==base['inputs'][file]
assert digest(T3/'ridge.json')==base['inputs']['ridge.json']
assert digest(T3/'BLIND.sha256')=='051218892d88abcae6e50b12ce4c996947c7a9fc8a7d49327e5ca3c7efac5430'
assert digest(T5/'BLIND_POST22.sha256')=='0c66549ca4f9c739cf773721ffd2f15b787c47a8c827c94f76652498b3bdf44f'
for p in (T3/'BLIND.sha256',T5/'BLIND_POST22.sha256'):verify(p)
for m in ('PRED2D.sha256','PRED3D.sha256','INPUT.sha256'):verify(T2/m)
fixed=load('ridge_pre2021.json');strict=load('ridge_grid.json')
assert len(fixed['keys'])==15 and base['ridge']['keys']==fixed['keys']==strict['keys']
assert base['align']==load('cv_fixed.json')['p']and load('dev_grid.json')['choice']==load('cv.json')['p']
for q in [fixed,strict]:
 assert len(q['std'])==len(q['coef'])==15 and min(q['std'])>=.025
data=load('EXPOSURE_QC.json')
for layer in ('dev','kept_audit','grid','grid_fit','fixed_fit','inference'):
 assert data[layer]['latest']<='2021-09-30'
 for pn in panels:assert data[layer][pn]['pdb_hits']==[]
for name,x in panels.items():assert len(x)==(47 if name=='POST22'else 39)
fs=[Path(n)for n in 'core3.py commonb.py affine.cpp affine.so cluster cluster.cpp cluster_edges.tsv split.py dev2d.py align3.py rfdev.sh rfdev_pp.py rfdev_pp.json rfshort.py RF_LENGTH_QC.json omni.py fold.py devfit.py devfixed.py auditb.py lockb.py train_dev.json dev_grid.json grid_candidates.json cv.json cv_fixed.json ridge_pre2021.json ridge_grid.json SPLIT_QC.json EXPOSURE_QC.json'.split()]
fs+=[T/'scripts/tbm_metrics.py',T/'scripts/tbm_geometry_ext.py',T1/'priors.py',CP/'train_templates.pkl',T2/'input/query.json',T5/'input/query.json',T2/'protenix3d_fold_search_top20.json',T2/'PRED2D.sha256',T2/'PRED3D.sha256',T3/'BLIND.sha256',T5/'BLIND_POST22.sha256',old,T3/'ridge.json']
for folder in ('dev1d','dev2d','devwork','devfixed','dev_sto'):
 fs.extend(Path(folder).glob('*'))
seal('DEVELOPMENT.sha256',fs)
p=dict(utc=now(),cutoff='2021-09-30',grid_branch=dict(align=load('dev_grid.json')['choice'],ridge=strict),swap_only=dict(align=base['align'],ridge=fixed),baseline=dict(align=base['align'],ridge=base['ridge']),primary='Swap only, cached T3/T5 cut2021 features, pre-mosaic Reranker at 20. Independently rerun grid to audit historical alignment hyperparameter exposure, report strict branch regardless of direction.',budgets=[20,40],gate=[50.,.33],geometry=base['geometry'],rules=base['alignment_rules'],split=data,n_dev_pairs=1920,n_folds=5,bootstrap=dict(unit='PDB, resample complete clusters, mean weighted by query, paired, positive improvement',n=10000,seed=163),cohorts=['ALL47','SINGLE_CHAIN_29','SC_HOMOLOG_12','SC_STRICTLY_NOVEL_17','MULTICHAIN_18','EXACT_NOVEL_SEQ_42','SC_EXACT_NOVEL_SEQ','VAL39_CUT2021'],prior_benchmark_results_known=True,no_target_read_in_fit=True,development_sha256=digest('DEVELOPMENT.sha256'))
p['rules']['ts_cww_weight']=p['grid_branch']['align']['alpha']
p['rules']['bpp_weight']=1-p['rules']['ts_cww_weight']
path=Path('LOCKED_T5B_PRE2021.json')
with path.open('x')as f:json.dump(p,f,ensure_ascii=False,indent=1,allow_nan=False);f.write('\n')
seal('LOCKED.sha256',[path])
print('cache alignment',p['swap_only']['align'],'early grid',p['grid_branch']['align'])
