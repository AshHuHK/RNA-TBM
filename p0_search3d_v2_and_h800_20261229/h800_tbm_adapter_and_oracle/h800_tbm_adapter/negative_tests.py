"""Adversarial H3 fixtures, using only temporary copies for corruption cases."""
from compat import *
import copy
def run_tests():
 torch.set_num_threads(1)
 rows=verify_pool();provider=verified_provider(H,rows)
 records=[]
 def test(case,ok,observed=None):
  need(bool(ok),'failed: '+case)
  records.append(dict(case=case,observed=observed,passed=True))
 def rejects(case,fn,expected):
  try:fn()
  except ValueError as e:test(case,expected in str(e),str(e));return
  raise RuntimeError('accepted '+case)
 q=next(q for q in provider.expected.values() if q['K'])
 empty=next(q for q in provider.expected.values() if q['K']==0)
 trial=dict(q,date='2024-04-29',cut='2024-02-29',pdb='xy00')
 r=dict(rows[0],length=q['L'],release_date='2023-01-01',last_local_revision='2024-02-29')
 test('cutoff exact Q-60 leap day',cut(trial['date'])=='2024-02-29' and eligible(trial,r))
 test('release Q-59',not eligible(trial,dict(r,release_date='2024-03-01',last_local_revision='2024-03-01')))
 test('revision alone Q-59',not eligible(trial,dict(r,last_local_revision='2024-03-01')))
 test('revision before release',not eligible(trial,dict(r,last_local_revision='2022-12-31')))
 test('global cap',cut('2025-11-15')=='2025-06-30')
 rejects('malformed leap day',lambda:cut('2023-02-29'),'day')
 test('self PDB trim and case',not eligible(trial,dict(r,pdb=' XY00 ')))
 test('length lower violation',not eligible(trial,dict(r,length=(q['L']-1)//2)))
 test('length upper violation',not eligible(trial,dict(r,length=q['L']*2+1)))
 row=rows[0];act=row['snapshot_sha256']
 rejects('banned',lambda:check_row(row,act,{row['pdb']}),'excluded')
 rejects('schemeI_rd',lambda:check_row(dict(row,schemeI_rd=1),act,set()),'excluded')
 rejects('late_rev',lambda:check_row(dict(row,late_rev=1),act,set()),'excluded')
 for v in [1,'True',False,None]:
  rejects('allowed='+repr(v),lambda:check_row(dict(row,allowed=v),act,set()),'allowlist')
 rejects('tampered genuine snapshot',lambda:check_row(row,'f'*64,set()),'snapshot')
 test('19/20 exact boundary',std(19,20,False))
 test('20/21 exceeds',not std(20,21,False))
 test('same sequence excluded even with gaps',not std(3,20,True))
 test('alignment less than two',not std(0,1,False))
 test('boolean integer refused',not std(True,20,False))
 rejects('prefix collision',lambda:check_keys([q,dict(q,sha=q['sha'][:16]+'0'*48)]),'prefix_collision')
 sample=dict(L=20,T=20,n_match=12,n_aligned=20,n_direct=14,equal_sequence=False,missing_rinalmo=False,source='seqonly',t3_score=.25,rfam=None)
 def probe_gate(name,expect,**kw):
  result=decision(dict(sample,**kw))
  test(name,result==expect,result)
 probe_gate('threshold equality','pass')
 probe_gate('one ULP below despite printed 0.25','score',t3_score=math.nextafter(.25,0))
 probe_gate('nonfinite score','score',t3_score=float('nan'))
 probe_gate('all N never credited','no_independent_support',n_match=0)
 probe_gate('missing RiNALMo','missing_rinalmo_uncalibrated',missing_rinalmo=True)
 probe_gate('equal seq into std','not_std',equal_sequence=True)
 probe_gate('short template alignment','template_coverage',T=41)
 probe_gate('3 direct anchors minimum','few_direct',L=2,T=2,n_direct=2,n_match=1,n_aligned=2)
 rf=dict(cm_q='cm',cm_t='cm',e_q=1e-5,e_t=1e-5,cov_q=.6,cov_t=.6,release='15.0',certified=True)
 probe_gate('CM boundary independent support','pass',n_match=11,rfam=rf)
 for label,d in [('unverified',dict(certified=False)),('wrong family',dict(cm_t='other')),('bad E',dict(e_t=1.001e-5)),('one short domain',dict(cov_q=.599)),('negative E',dict(e_t=-1.0))]:
  probe_gate('Rfam '+label,'no_independent_support',n_match=11,rfam=dict(rf,**d))
 probe_gate('CM cannot relax coverage','query_coverage',n_direct=13,rfam=rf)
 probe_gate('CM cannot relax t3','score',t3_score=.001,rfam=rf)
 rejects('structure source disguised as seqonly',lambda:decision(dict(sample,search3d_tm=.8)),'source')
 rejects('structural sidecar',lambda:decision(dict(sample,source='search3d_shadow')),'source')
 obs=np.load(POOL/'observed.npy',mmap_mode='r')
 for label,v in [('nonmonotone',[1,0]),('out_of_bounds',[1,row['length']]),('duplicate_index',[1,1])]:
  rejects(label,lambda:mapping(dict(q,L=2),row,np.array(v),obs),'mapping order')
 rejects('negative T index below -1',lambda:mapping(dict(q,L=2),row,np.array([-2,0]),obs),'mapping type')
 idx=provider.index[q['key']]
 slots=[s for s in lines(H/'ledger/hit_ledger.jsonl') if s['query_key']==q['key'] and s['slot'] is not None]
 arr=provider.lookup(q['pdb'],q['sha'])[1]
 rejects('high_id in training',lambda:verify_entry(dict(idx,tiers=['high_id']*idx['K']),slots,arr,q,rows,obs),'mixed_tier')
 rejects('train include_high misuse',lambda:B.V2TemplatePolicy(training=True,include_high=True),'high_id')
 rejects('corrupt shape',lambda:verify_entry(idx,slots,dict(arr,coords=arr['coords'][:,:-1]),q,rows,obs),'dtype_shape')
 with tempfile.TemporaryDirectory(dir=W/'tmp') as td:
  scratch=Path(td);bid=provider.h3id
  for d in ('ledger','accepted'):shutil.copytree(H/d,scratch/d)
  file=scratch/'accepted'/bid/idx['relpath']
  original=file.read_bytes();file.unlink()
  rejects('K>0 NPZ absent',lambda:validate_pack(scratch,bid,rows),'content_digest')
  file.write_bytes(original[:10])
  rejects('K>0 NPZ corrupt',lambda:validate_pack(scratch,bid,rows),'content_digest')
  file.write_bytes(original)
  with (scratch/'ledger/hit_ledger.jsonl').open('a') as f:f.write('\n')
  rejects('ledger mutated',lambda:validate_pack(scratch,bid,rows),'ledger digest')
 test('empty key no NPZ',not (provider.cache_root/provider.index[empty['key']]['relpath']).exists())
 test('K=0 provider skip',provider.lookup(empty['pdb'],empty['sha']) is None)
 def attach(f,kw,bound=q):return attach_verified(provider,f,query_bindings={q['aid']:bound},**kw)
 valid=np.flatnonzero(arr['align_conf'][0]>0)
 trialidx=next((list(valid[:i]) for i in range(3,len(valid)+1) if np.linalg.matrix_rank(arr['coords'][0,valid[:i],2].astype('d')-arr['coords'][0,valid[0],2],tol=1e-8)>=2),None)
 need(len(trialidx)==3,'three anchor test input')
 f,kw=example(q,trialidx)
 test('valid three-point control',attach(f,kw)[0]['rna_tpl_has'])
 rejects('PDB same key, different date',lambda:attach(f,kw,dict(q,date='2000-01-02')),'query binding')
 rejects('stale blocks',lambda:attach(dict(f,rna_tpl_blocks=[]),kw),'stale_input')
 f2,k2=example(q,trialidx[:2]);old,_=provider.attach_to_ifd(f2,**k2)
 test('post-crop only 2',old['rna_tpl_has'] and not attach(f2,k2)[0]['rna_tpl_has'])
 f2,k2=example(q,trialidx+[trialidx[2]])
 test('ambiguous multi-token duplicate C1',not attach(f2,k2)[0]['rna_tpl_has'])
 f2,k2=example(q,trialidx,reps=[True,True,False])
 old,_=provider.attach_to_ifd(f2,**k2)
 test('single-token missing C1 fallback removed',old['rna_tpl_has'] and not attach(f2,k2)[0]['rna_tpl_has'])
 f2,k2=example(q,trialidx,policy=B.V2TemplatePolicy(training=True,drop=0,occlusion=1.))
 test('all occluded empty',not attach(f2,k2)[0]['rna_tpl_has'])
 for i in range(500):
  f2,k2=example(q,trialidx,policy=B.V2TemplatePolicy(training=True,keep=1,drop=0,occlusion=.33),seed=str(i))
  old,_=provider.attach_to_ifd(f2,**k2)
  if old['rna_tpl_has'] and int(old['rna_tpl_anchor_mask'].sum())==2:break
 test('two after stochastic occlusion',old['rna_tpl_has'] and int(old['rna_tpl_anchor_mask'].sum())==2 and not attach(f2,k2)[0]['rna_tpl_has'],i)
 f2,k2=example(q,[]);test('empty RNA rank',not attach(f2,k2)[0]['rna_tpl_has'])
 test('no protein/cross-chain residue',json.loads((H/'h3_128_entity_compat_report.json').read_text())['max_abs_delta_outside_rna_support']==0.)
 ddp=H/'h2_contract_report.json'
 if ddp.exists():
  stats=json.loads(ddp.read_text())['ddp']
  test('DDP one empty rank synchronized',stats['one_empty_synced'])
  test('DDP both empty no step',stats['both_empty_no_step'])
 need(len(records)>=20,'minimum adversarial tests')
 emit('h3_negative_tests.json',dict(build_id=provider.h3id,fixture_uncalibrated=True,n=len(records),n_passed=len(records),failures=0,tests=records))
 print('ok',len(records))
if __name__=='__main__':run_tests()
