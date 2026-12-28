"""Round-trip blind outputs to the immutable T3 functions. Never accesses Post22 targets."""
from core3 import *
from align3 import coords
from common import readtsv,active
import subprocess
from collections import Counter
def verify(path):
 subprocess.run(['sha256sum','-c','--quiet',path],check=True)
def audit_query(r):
 k=r['id'];n=r['L'];cnt=Counter(queries=1)
 d=Path('protenix_v05_post22_preds')/k
 z=load('blind/'+k+'.json');p=z['pool'];done=load(d/'done.json')
 assert (k,n,1,20261225,r['sequence_sha256'])==(done['id'],done['L'],done['N_msa'],done['seed'],done['seq_sha256'])
 with np.load(d/'coords.npz')as f:
  assert f['sequence'].item()==r['seq'] and f['coords_3bead'].shape==(5,n,3,3)
  assert f['bead_order'].tolist()==['P',"C4'","C1'"] and f['plddt_res'].shape==(5,n)
  for name in ('coords_3bead','plddt_res','plddt','ptm','ranking_score'):assert np.isfinite(f[name]).all()
  j=int(f['ranking_score'].argmax())
  assert j==z['sample']==done['ranking_j']
  assert z['plddt']==float(f['plddt'][j]) and z['ptm']==float(f['ptm'][j])
  assert z['gate']==(z['plddt']>=50 and z['ptm']>=.33)
  assert z['route']==('Protenix' if z['gate'] else 'Reranker')
 cnt['gate_pass']=int(z['gate'])
 if not z['gate']:assert z['blend']==0
 assert np.load('features/'+k+'_ri.npy').shape==(n,1280)
 with np.load('features/'+k+'.npz')as f:
  for name in ('ts','vienna'):
   a=f[name];assert a.shape==(n,n)and np.isfinite(a).all()
 assert p['search']['n_screened']>=128 and len(p['search']['top20'])==20
 assert len({units[idx[h['tid']]]for h in p['search']['top20']})==20
 cnt.update(screened=p['search']['n_screened'],rescued=p['search']['rescue'],backfill=len(p['backfill']))
 B=p['budget']
 assert set(p['rows'])==set(B['40']['dual']+B['40']['seq'])
 for t,row in p['rows'].items():
  a=A[idx[t]]
  assert t==row['tid'] and a['release_date']<='2021-09-30' and a['pdb_id']!=r['pdb']
  assert n<=2*a['length'] and a['length']<=2*n
  maps=np.array(row['maps']);assert maps.shape==(5,n) and maps.min()>=-1 and maps.max()<a['length']
  assert all((np.diff(m[m>=0])>0).all() for m in maps)
  if not z['gate']:assert np.array_equal(maps[3],maps[4])and not row['override']
  cnt['templates']+=1
 for b,folder in [(20,'t5_best_pure_tbm_preds'),(40,'t5_budget40_preds')]:
  a=B[str(b)]
  for key in ['seq','dual']:
   assert a[key]==B['40'][key][:b]
   assert b==len(a[key])==len({A[idx[t]]['pdb_id']for t in a[key]})==len({units[idx[t]]for t in a[key]})
  cnt['overrides_'+str(b)]+=sum(p['rows'][t]['override']for t in a['dual'])
  for stage in ['pure','pair','ridge','combo']:
   raw=a['seq'if stage=='pure'else 'dual'];vals=np.array(a[stage+'_scores'])
   assert np.isfinite(vals).all() and a[stage]==[raw[i]for i in np.argsort(-vals,kind='stable')]
  with np.load(Path(folder)/(k+'.npz'))as f:
   assert f['qid'].item()==k and f['tid'].tolist()==f['base_tid'].tolist()==a['combo'][:4]and not f['is_mosaic'].any()
   assert np.array_equal(f['rerank_score'],np.sort(a['combo_scores'])[::-1][:4])
   assert f['coords_3bead'].shape==(4,n,3,3) and np.isfinite(f['coords_3bead']).all()
   conf=f['per_res_confidence'];mask=f['mapped_mask']
   assert conf.shape==mask.shape==(4,n)and conf.min()>=0 and conf.max()<=1 and not np.any(conf[~mask])
   for i,t in enumerate(a['combo'][:4]):
    y,m=coords(idx[t],np.array(p['rows'][t]['maps'][4]),True)
    assert np.array_equal(f['coords_3bead'][i],y) and np.array_equal(mask[i],m)
    cnt['top_coordinates']+=1
 return cnt
if __name__=='__main__':
 assert active() and os.environ.get('T5_MODE','blind')=='blind'
 path=Path('BLIND_POST22.sha256');assert not path.exists()
 verify('INPUT.sha256')
 count=Counter()
 for q in Q:
  if '--check'in sys.argv and not Path('blind/'+q['id']+'.json').is_file():continue
  count.update(audit_query(q))
 print(now(),count)
 if '--check'in sys.argv:sys.exit()
 verify('PRED3D.sha256')
 assert count['queries']==47 and count['top_coordinates']==376
 for f,ext in [('t5_best_pure_tbm_preds','npz'),('t5_budget40_preds','npz'),('blind','json')]:
  assert {p.stem for p in Path(f).glob('*.'+ext)}=={r['id']for r in Q}
 cif=readtsv('CIF_roundtrip.tsv')
 assert len(cif)==235 and len({(x['id'],x['j'])for x in cif})==235
 logs=readtsv('protenix_v05_post22_preds/index.tsv')
 for n,h in config['inputs'].items():assert digest(T3/n)==h
 assert load('PLAN.json')['metric_sha256']==digest(T/'scripts/tbm_metrics.py')
 save('BLIND_QC.json',dict(utc=now(),counts=dict(count),cif=len(cif),max_bead_error=max(float(x['max_3bead_error'])for x in cif),max_plddt_error=max(float(x['weighted_plddt_error'])for x in cif),max_allocated_mib=max(float(x['max_allocated_mib'])for x in logs),gpu_seconds=sum(float(x['wall_gpu_s'])for x in logs),config_sha256=digest(lock_path),ridge_sha256=digest(T3/'ridge.json'),frozen_inputs=len(config['inputs'])))
 files=[Path(s)for s in ['INPUT.sha256','PRED3D.sha256','PLAN.json','BLIND_QC.json','CIF_roundtrip.tsv','exposure.json','affine.so','rf5.sh','rf5_pp.json']]
 files.extend(Path(n+'.py')for n in 'cif5 common core3 eval5 exposure input5 plan5 predict3d predict5 rescue rf5_pp ri5 seal5 ts5'.split())
 for folder in ['input','protenix_v05_post22_preds','features','sto','blind','t5_best_pure_tbm_preds','t5_budget40_preds','rfam']:
  files.extend(p for p in Path(folder).rglob('*')if p.is_file()and not p.name.startswith('Rfam.cm')and not p.name.endswith('.log'))
 lines=''.join(digest(p)+'  '+str(p)+'\n'for p in sorted(set(files)))
 with path.open('x')as f:f.write(lines);f.flush();os.fsync(f.fileno())
 verify(path)
 print('Locked',now(),len(lines.splitlines()),digest(path))
