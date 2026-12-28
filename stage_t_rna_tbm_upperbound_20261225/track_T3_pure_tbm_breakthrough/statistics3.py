from core3 import *
import csv
from collections import defaultdict
import subprocess
subprocess.run(['sha256sum','-c','--quiet','BLIND.sha256'],check=True)
a=[load(p)for p in sorted(Path('evaluation').glob('*.json'))]
assert len(a)==39
qids=[z['qid']for z in a]
data={k:load('blind/'+k+'.json')for k in qids}
pdb,ix=np.unique([z['pdb']for z in a],return_inverse=True)
assert len(pdb)==35
rng=np.random.default_rng(159)
z=rng.multinomial(35,np.full(35,1/35),size=10000)[:,ix]
W=z/z.sum(1,keepdims=True)
def stats(x):
 x=np.asarray(x,dtype=float);ind=np.isfinite(x)
 return {'n':int(ind.sum()),'mean':float(x[ind].mean()),'median':float(np.median(x[ind]))}
def comp(ref,target):
 v=np.array(ref)-np.array(target)
 if not np.isfinite(v).all():return dict(n_finite=int(np.isfinite(v).sum()))
 ci=np.quantile(W@v,[.025,.975])
 return dict(delta=float(v.mean()),median=float(np.median(v)),ci95=ci.tolist(),wins=int((v>0).sum()),losses=int((v<0).sum()),ties=int((v==0).sum()),direction='improved'if ci[0]>0 else 'worse'if ci[1]<0 else 'uncertain')
def metrics(x):
 d={}
 for key in ['compact','original']:
  y=x[key];d.update({key+'_'+n:y[n]for n in ['rmsd_3bead','rmsd_mapped_3bead','tm_c1','lddt_c1','coverage']})
 return d
def summarize(rows):
 return {k:stats([r[k]for r in rows])for k in rows[0]}
names=['A_NW','A_RiNALMo','A_RfamSoftPP','A_PairC2F','A_DualGeom']
orderlist=[(n,'dual',j) for j,n in enumerate(names)]+[('Pair_Ridge','pair',3),('Dual_Ridge','ridge',4),('Reranker','combo',4),('BlindMosaic2','combo',4),('SeqOnly_NW','seq',0),('SeqOnly_PairRidge','pure',3)]
field='compact_rmsd_3bead'
def pick(ev,cl,scope,b,label,rank,m):
 y=ev['scores'][scope];order=cl[rank]
 out=[dict(tid=t,**metrics(y['templates'][t][m])) for t in order]
 if label=='BlindMosaic2'and b in y['mosaic']:
  mo=cl['mosaic']
  out[0]=dict(tid=mo['left']+'+'+mo['right'],**metrics(y['mosaic'][b]))
 return out
def savecsv(p,rows):
 with open(p,'w')as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t');w.writeheader();w.writerows(rows)
summary={};lines=[];pairs=[];paired_stages={};mosaics=[]
ref=np.array([z['v961']['v961_rmsd']for z in a])
assert abs(ref.mean()-15.93974359)<.0001
for scope in ['prior','cut2021']:
 summary[scope]={}
 for b in ['20','40']:
  by=defaultdict(list);clname=f'{scope}_{b}'
  for ev in a:
   k=ev['qid'];dd=data[k];pool=dd['pools'][scope];cl=pool['budget'][b];mo=cl['mosaic']
   for label,rank,m in orderlist:
    choices=pick(ev,cl,scope,b,label,rank,m)
    for n,first in [('rank1',choices[:1]),('best4',choices[:4]),('bestK',choices)]:
     best=min(first,key=lambda x:x[field])
     tag=best['tid'];r={k0:v for k0,v in best.items() if k0!='tid'}
     r.update(independent_best_original=min(x['original_rmsd_3bead'] for x in first))
     by[label,n].append(r)
     lines.append(dict(qid=k,pdb=ev['pdb'],L=ev['length'],scope=scope,budget=b,stage=label,selection=n,tid=tag,gate=int(dd['gate']),plddt=dd['plddt'],ptm=dd['ptm'],mosaic=int(mo['accepted']and label=='BlindMosaic2'),**r))
    by[label,'matched_mean'].append({key:float(np.nanmean([np.nan if v[key]is None else v[key] for v in choices]))for key in choices[0]if key!='tid'})
   if mo['cut']is not None:
    vals=[by[x,'rank1'][-1][field] for x in ['Reranker','BlindMosaic2']]
    mosaics.append(dict(qid=k,scope=scope,budget=b,reason=mo['trigger'],cut=mo['cut'],accepted=mo['accepted'],before=vals[0],after=vals[1],gain=vals[0]-vals[1],seam=mo.get('seam_c1'),min_bead=mo.get('min_bead'),left=mo.get('left'),right=mo.get('right')))
   if b=='40':
    for i,t in enumerate(cl['dual']):
     for z0,label in enumerate(names):
      row=pool['rows'][t]
      pairs.append(dict(qid=k,scope=scope,slot=i+1,tid=t,source=row['retrieval'],override=int(row['override']),stage=label,**metrics(ev['scores'][scope]['templates'][t][z0])))
  obj=summary[scope][b]={}
  def arr(name,n,f=field):return np.array([x[f]for x in by[name,n]],float)
  prev={'A_RiNALMo':'A_NW','A_RfamSoftPP':'A_RiNALMo','A_PairC2F':'A_RfamSoftPP','A_DualGeom':'A_PairC2F','Pair_Ridge':'A_PairC2F','Dual_Ridge':'A_DualGeom','Reranker':'Dual_Ridge','BlindMosaic2':'Reranker','SeqOnly_PairRidge':'SeqOnly_NW'}
  for label,_,_ in orderlist:
   obj[label]={}
   for n in ['rank1','best4','bestK','matched_mean']:
    m0=summarize(by[label,n]);x=arr(label,n)
    m0['vs_A_NW']=comp(arr('A_NW',n),x)
    if label in prev:
     m0['vs_previous']=comp(arr(prev[label],n),x);m0['previous_stage']=prev[label]
    if n=='rank1':m0['vs_v961_paired']=comp(ref,x)
    if n=='best4':m0['vs_v961_fixed_mean_only']=comp(13.37,x)
    if n in ('rank1','best4')and label in ['Reranker','BlindMosaic2']:
     m0['vs_dual_unranked']=comp(arr('A_DualGeom',n),x)
     m0['vs_pureseq_ridge']=comp(arr('SeqOnly_PairRidge',n),x)
    obj[label][n]=m0
  print(scope,b)
  for label,_,_ in orderlist:
   print(label,*['%.4f'%arr(label,n).mean()for n in ['rank1','best4','bestK','matched_mean']])
savecsv('t3_val39_per_query.tsv',lines);savecsv('t3_matched_candidates.tsv',pairs)
def fixed():
 rows=[];stat={}
 nw=np.array([r['fixed']['T1_NW']['rmsd_3bead']for r in a])
 st=np.array([r['fixed']['T1_3D']['rmsd_3bead']for r in a])
 for i,l in enumerate(names):
  vec=[]
  for q in a:
   f=q['fixed'];m=metrics(f['conditions'][l])
   rows.append(dict(qid=q['qid'],tid=f['tid'],stage=l,T1_NW=f['T1_NW']['rmsd_3bead'],T1_3D=f['T1_3D']['rmsd_3bead'],**m));vec.append(m)
  sc=summarize(vec);x=np.array([z['original_rmsd_3bead']for z in vec]);y=np.array([z[field]for z in vec])
  sc['vs_T1_NW_original_interp']=comp(nw,x)
  sc['vs_T1_gap_fraction']=float((nw-x).mean()/(nw-st).mean())
  if i==0:baseline=y;org=x
  sc['vs_affine_compact']=comp(baseline,y);sc['vs_affine_original']=comp(org,x)
  stat[l]=sc
 savecsv('t3_fixed_L3.tsv',rows)
 return stat
fx=fixed()
for k,v in fx.items():print('fixed',k,*[round(v[y]['mean'],4)for y in [field,'original_rmsd_3bead']])
res=dict(n=39,pdb_clusters=35,locked=digest('LOCKED_T3_CONFIG.json'),blind_sha=digest('BLIND.sha256'),scoring='Primary compact RMSD. All metrics for selected row. Matched mean equal-weight queries. Original on same map. Positive delta means lower RMSD. 10000 PDB clusters resamples, seed 159.',replayed=sum(r['replayed']for r in a),unique_maps=sum(r['unique_maps']for r in a),results=summary,fixed_L3=fx,mosaic=mosaics)
save('t3_ablation_summary.json',res)
