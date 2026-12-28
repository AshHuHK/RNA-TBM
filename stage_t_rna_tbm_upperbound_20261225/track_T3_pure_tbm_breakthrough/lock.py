from core3 import *
from collections import Counter
assert not Path('LOCKED_T3_CONFIG.json').exists()
assert not Path('blind').exists()
d=load('train_dev.json');p=load('dev_grid.json');model=load('ridge.json')
cos=[]
assert len(set(x['component'] for x in d['dev']))==len(set(x['pdb_id']for x in d['dev']))==60
for a in d['dev']:
 rec=load('devwork/'+a['tid']+'_features.json')
 assert len(rec['tids'])==32 and set(rec['tids'])<=set(d['kept'])
 cos.append(rec['features'][0]['rinalmo_aligned_mean_cos'])
paths='core3.py align3.py affine.cpp affine.so cluster.cpp cluster_edges.tsv split.py dev2d.py rfdev.sh rfdev_pp.py rfdev_pp.json omni.py devfit.py train_dev.json dev_grid.json cv.json ridge.json fold.py blindmosaic.py predict.py lock.py'.split()
paths+=list(map(str,[T/'scripts/tbm_geometry_ext.py',T/'scripts/tbm_metrics.py',T1/'priors.py',T1/'SHA256SUMS',CP/'train_templates.pkl']))
payload=dict(inputs={n:digest(n) for n in paths},n=60,n_dev_pairs=1920,n_kept=d['n_train'],dev_seed=d['seed'],cv='5 PDB and component disjoint folds for ridge after Train-Dev alignment grid. No Protenix training.',align=p['choice'],alignment_rules=dict(nw=[2.,-1.5,-8.,-.4],pool_length_penalty=.06,relative_length=[.5,2.],pp_min=.70,pp_power=2,ts_cww_weight=p['choice']['alpha'],bpp_weight=1-p['choice']['alpha'],pair_rounds=2,min_edge=.15,anchor_style='CM shared consensus column',cos='cos - 0.5*(rowmean+colmean)'),ridge=model,gate_plddt=50.,gate_ptm=.33,geometry='No development Protenix. Fixed task cutoffs. Use geometric map only at or above both gates and if pLDDT-weighted mean of predicted TM, lDDT and rescaled distance correlation improves. Blend z-ridge and z-agreement with weight sqrt(pTM*pLDDT/100), zero below gate.',budgets=[20,40],pools=['prior','cut2021'],selection='Unique PDB and exact sequence within each set. Alternating seq,fold. 10 of each then 10 more of each. T2 map and geometric order with geometric-only refill after dedup. Also report seq-only pools.',primary='prior,40,BlindMosaic2 including fallback, rank1 and Best@4 by compact three-bead RMSD',bootstrap='PDB cluster, seed 159, 10000 paired resamples, percentile 95%, positive improvement. Best@4 historical mean only if row labels unavailable.',mosaic=dict(min_side=20,segment_k=12,bad_run=50,cos_low=float(np.quantile(cos,.1)),cos_rule='10th percentile of Train-Dev seq rank1 aligned cosines, 9 nt smoothed, masked zero; gaps cut near endpoints, no edge >=.5 across. Distinct non-overlapping Rfam families take precedence.',min_bead=2.,min_c1=3.5,seam_c1=[5.5,6.2],seam_c4=[4.5,7.],pose='3 starts, L-BFGS-B 6 DOF. No worse cross-pair satisfaction or high-confidence layout. Accepted segment pair replaces top1, retains its slot score.',confidence='mapped * clip((cosine+1)/2,0,1), heuristic'),coordinates='Only template transfer, compact completion and blind rigid transform. No copying of predictions. Original interpolation replays same maps and transforms.',validation_labels_accessed=False,created=now())
path='LOCKED_T3_CONFIG.json'
save(path,dict(payload=payload,sha256_payload=hashlib.sha256(json.dumps(payload,sort_keys=True).encode()).hexdigest()))
Path('LOCKED.sha256').write_text(digest(path)+'  '+path+'\n')
print(payload['created'],digest(path),payload['mosaic']['cos_low'])
