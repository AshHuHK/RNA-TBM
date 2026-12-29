"""H3. The only publication is a content-addressed, fixture-only ABI view."""
from retrieval import *
import tempfile,os,shutil
from collections import defaultdict
POLICY=dict(tau=.25,fixture_uncalibrated=True,production_enabled=False,track='V1-0630 engineering',max_k=4,source='seqonly')
def rfam_ok(r):
 if r is None:return False
 def good(k):
  v=r.get(k)
  return isinstance(v,(float,int)) and not isinstance(v,bool) and math.isfinite(v)
 return (r.get('certified') is True and r.get('release')=='15.0' and bool(r.get('cm_q')) and r['cm_q']==r.get('cm_t')
  and all(good(k) and 0<=r[k]<=1e-5 for k in ['e_q','e_t']) and all(good(k) and .6<=r[k]<=1. for k in ['cov_q','cov_t']))
def source_check(z):
 need(z.get('source')=='seqonly' and not any(z.get(k) is not None for k in
      ['search3d_tm','pose','pass1_sha','search3d_shadow','sample_id','model_sha','structure_source']),'source')
def decision(z,tau=.25):
 source_check(z)
 n,M,D,L,T=(z[k] for k in ('n_match','n_aligned','n_direct','L','T'))
 need(all(type(v) is int for v in (D,L,T)) and 0<=D<=M<=min(L,T),'counts')
 if not std(n,M,z['equal_sequence']):return 'not_std'
 if z['missing_rinalmo'] is not False:return 'missing_rinalmo_uncalibrated'
 if not math.isfinite(z['t3_score']) or not math.isfinite(tau) or z['t3_score']<tau:return 'score'
 if 10*D<7*L:return 'query_coverage'
 if 2*M<T:return 'template_coverage'
 if D<max(3,(L+1)//2):return 'few_direct'
 if 5*n<3*M and not rfam_ok(z.get('rfam')):return 'no_independent_support'
 return 'pass'
def check_keys(queries):
 keys=set()
 for q in queries:
  k=q['pdb'].lower()+'_'+q['sha'][:16]
  need(re.fullmatch('[0-9a-z]{4}_[a-f0-9]{16}',k) and k==q['key'] and k not in keys,'prefix_collision')
  keys.add(k)
TYPES={'template_index':('m','i4',()),'mapped_mask':('mapped','?',()),'template_aatype':('aa_t','u1',()),
 'coords':('coords4','f4',(4,3)),'atom_mask':('am4','?',(4,)),'frame_origin':('f_orig','f4',(3,)),
 'frame_axes':('f_axes','f4',(3,3)),'frame_mask':('f_mask','?',()),'frame_source':('f_src','u1',()),
 'cos_conf':('cos_conf','f4',()),'map_support':('map_support','f4',()),'align_conf':('align_conf','f4',())}
VECTOR={'seq_id':'f4','coverage':'f4','align_coverage':'f4','t3_score':'f4','missing_rinalmo':'?'}
def materialize(q,selected):
 arr={k:np.stack([z['m']>=0 if field=='mapped' else z[field] for z in selected]).astype(dtype)
      for k,(field,dtype,_) in TYPES.items()}
 for field,dtype in VECTOR.items():
  arr[field]=np.asarray([{'seq_id':z['feats']['seq_id'],'coverage':z['feats']['coverage'],
       'align_coverage':z['n_aligned']/q['L'],'t3_score':z['t3'],'missing_rinalmo':not z['has_ri']}[field] for z in selected],dtype=dtype)
 return arr
def gate_and_materialize(q,info,hits,rows,obs,policy=POLICY):
 need(policy['production_enabled'] is False and policy['source']=='seqonly','fixture only')
 legal=eligible_rows(q,rows)
 need(info['legal_sha256']==content(legal) and len(legal)==info['n_legal'],'legal audit')
 need(info['medoid_passes']==int(bool(hits)),'single_pass')
 legal=set(legal);entries=[];keep=[];seen_p=set();seen_s=set()
 model=json.loads((M2/'reranker_refit/pairridge.json').read_bytes())
 for pos,h in enumerate(hits):
  source_check(h)
  i=int(h['row_i']);need(i in legal,'ineligible_hit');r=rows[i];p=r['pdb'];s=r['seq_sha256']
  need(h['pdb']==p and h['seq_sha']==s and h['snapshot_sha256']==r['snapshot_sha256'],'bound_hit')
  need(p not in seen_p and s not in seen_s,'duplicate_hit');seen_p.add(p);seen_s.add(s)
  n,M,D=mapping(q,r,h['m'],obs)
  need((n,M,D)==(h['n_match'],h['n_aligned'],h['n_direct']) and std(n,M,q['sha']==s) and h['is_std'],'tier')
  score=float(h['t3'])
  need(h['rfam'] is None,'unexpected_rfam_in_fixture')
  f=np.array([h['feats'][k] for k in model['keys']],dtype='f8')
  need(score==float((f/np.array(model['std']))@np.array(model['coef'])),'frozen_score')
  z=dict(query_key=q['key'],candidate_rank=pos+1,pool_row=i,pdb=p,seq_sha256=s,seq_uid=r['seq_uid'],asym_id=r['asym_id_int'],
   snapshot_sha256=r['snapshot_sha256'],release=r['release_date'],revision=r['last_local_revision'],allowed=r['allowed'],
   schemeI_rd=r['schemeI_rd'],late_rev=r['late_rev'],banned=False,rules257_eligible=True,tier='std_le95',
   L=q['L'],T=r['length'],n_match=n,n_aligned=M,n_direct=D,seq_id=n/M,direct_q_cov=D/q['L'],aligned_t_cov=M/r['length'],
   equal_sequence=(q['sha']==s),missing_rinalmo=not h['has_ri'],mapping_sha256=digest(h['m'].astype('<i4').tobytes()),
   t3_score=score,t3_f64_be=struct.pack('>d',score).hex(),features=h['feats'],source='seqonly',search3d_tm=None,
   rfam=h['rfam'],rfam_reason='not_run' if h['rfam'] is None else None,
   tau=policy['tau'],fixture_uncalibrated=True,slot=None)
  z['gate_reason']=decision(z,policy['tau']);z['gate_pass']=z['gate_reason']=='pass'
  if z['gate_pass'] and len(keep)<4:z['slot']=len(keep);keep.append(h)
  z['selection_reason']='selected' if z['slot'] is not None else ('beyond_top4' if z['gate_pass'] else 'gate_rejected')
  entries.append(z)
 K=len(keep);k=q['key']
 meta=dict(version='M2-v1.2-fixture',key=k,pdb=q['pdb'],seq_sha256=q['sha'],L=q['L'],query_date=q['date'],
  query_cutoff=q['cut'],pool_sha256=PIN[REG],soft_pp_mode='zero_omitted',map_support_mode='3view_pm2_v1_1_dedup_no_ri',
  query_missing_rinalmo=info['query_missing_rinalmo'],eliminated=dict(eligible=info['n_legal'],scored=len(hits),accepted=K),
  K=K,n_std=K,n_high=0,tiers=['std_le95']*K,t3_scores=[round(h['t3'],6) for h in keep],
  hit_pdbs=[h['pdb'] for h in keep],hit_dates=[h['release_date'] for h in keep],hit_rev_dates=[h['last_local_revision'] for h in keep],
  hit_pool_rows=[int(h['row_i']) for h in keep],hit_seq_shas=[h['seq_sha'] for h in keep],
  hit_seq_ids=[round(h['feats']['seq_id'],4) for h in keep],hit_missing_rinalmo=[not h['has_ri'] for h in keep],
  relpath=f"npz/{k[:2]}/{k}.npz")
 return entries,meta,materialize(q,keep) if K else None
def verify_entry(meta,slots,arr,query,rows,obs):
 k=meta['K'];L=query['L'];q=query
 need(type(k) is int and 0<=k<=4 and k==len(slots)==meta['n_std'] and meta['n_high']==0,'K')
 need(meta['tiers']==['std_le95']*k,'mixed_tier')
 need(meta['seq_sha256']==query['sha'] and meta['L']==L and meta['query_date']==q['date'] and meta['query_cutoff']==cut(q['date']),'query_abi')
 need(meta['hit_pool_rows']==[s['pool_row'] for s in slots] and len({s['pdb'] for s in slots})==k and len({s['seq_sha256'] for s in slots})==k,'slot_order')
 need(all(len(v)==k for name,v in meta.items() if name.startswith('hit_') or name=='t3_scores'),'meta_axis')
 if not k:need(arr is None,'empty_npz');return
 need(arr is not None and set(arr)==set(TYPES)|set(VECTOR),'npz fields')
 for name,v in arr.items():
  if name in TYPES:
   _,dt,extra=TYPES[name];dims=(k,L,*extra)
  else:dt=VECTOR[name];dims=(k,)
  need(v.dtype==np.dtype(dt) and v.shape==dims,'dtype_shape '+name)
  need(np.isfinite(v).all(),'nonfinite '+name)
 need(np.array_equal(arr['mapped_mask'],arr['template_index']>=0),'mask')
 for j,s in enumerate(slots):
  r=rows[s['pool_row']];m=arr['template_index'][j]
  need(eligible(q,r) and r['snapshot_sha256']==s['snapshot_sha256'] and meta['hit_pdbs'][j]==r['pdb'] and meta['hit_seq_shas'][j]==r['seq_sha256'],'eligibility')
  need(meta['hit_dates'][j]==r['release_date'] and meta['hit_rev_dates'][j]==r['last_local_revision'],'dates')
  n,M,D=mapping(q,r,m,obs)
  need(std(n,M,q['sha']==r['seq_sha256']) and (n,M,D)==(s['n_match'],s['n_aligned'],s['n_direct']),'identity')
  need(digest(m.tobytes())==s['mapping_sha256'] and s['slot']==j,'mapping_digest')
  need(arr['t3_score'][j]==np.float32(s['t3_score']) and meta['t3_scores'][j]==round(s['t3_score'],6),'score_cast')
  need(arr['seq_id'][j]==np.float32(n/M) and arr['coverage'][j]==np.float32(D/L) and arr['align_coverage'][j]==np.float32(M/L),'coverage_cast')
  need(not arr['missing_rinalmo'][j] and not meta['hit_missing_rinalmo'][j],'missing_ri')
  actual=arr['atom_mask'][j,:,2]
  need(int(actual.sum())==D and np.all(m[actual]>=0) and np.array_equal(arr['coords'][j,actual,2],obs[r['offset']+m[actual],2]),'direct_anchor')
  need(np.all((arr['align_conf'][j]>0)<=actual),'unsupported confidence')
def lines(path):return [json.loads(x) for x in path.read_text().splitlines()]
def validate_pack(root,expected_build_id,rows):
 root=Path(root);led=root/'ledger';man=json.loads((led/'manifest.json').read_text())
 need(content(man)==expected_build_id and man['policy']==POLICY,'manifest digest')
 tree=root/'accepted'/expected_build_id
 need(tree.is_dir() and not tree.is_symlink(),'immutable_root')
 for name,h in man['ledger'].items():
  need(hashfile(led/name)==h,'ledger digest')
 actual={str(f.relative_to(tree)):hashfile(f) for f in tree.rglob('*') if f.is_file() and not f.is_symlink()}
 need(actual==man['files'] and not any(f.is_symlink() for f in tree.rglob('*')),'content_digest')
 idx=json.loads((tree/'index.json').read_text());queries=lines(led/'query_ledger.jsonl');check_keys(queries)
 need(set(idx)=={q['key'] for q in queries},'index coverage')
 slots=defaultdict(list);last={}
 for s in lines(led/'hit_ledger.jsonl'):
  key=s['query_key'];need(key in idx,'unknown key')
  r=rows[s['pool_row']]
  need(r['seq_sha256']==s['seq_sha256'] and r['snapshot_sha256']==s['snapshot_sha256'] and r['pdb']==s['pdb'],'template_binding')
  need(s['tier']=='std_le95' and s['rules257_eligible'] is True and s['allowed'] is True and s['banned'] is False,'eligibility label')
  need(struct.pack('>d',s['t3_score']).hex()==s['t3_f64_be'],'score raw bits')
  need(s['t3_score']<=last.get(key,float('inf')),'rank');last[key]=s['t3_score']
  reason=decision(s,man['policy']['tau'])
  need(s['gate_reason']==reason and s['gate_pass']==(reason=='pass'),'gate mismatch')
  if reason=='pass' and len(slots[key])<4:
   need(s['slot']==len(slots[key]),'slots');slots[key].append(s)
  else:need(s['slot'] is None,'rejected slot')
 obs=np.load(POOL/'observed.npy',mmap_mode='r',allow_pickle=False)
 for q in queries:
  key=q['key'];m=idx[key];rel=f'npz/{key[:2]}/{key}.npz'
  need(m['relpath']==rel and m['key']==key and m['pdb']==q['pdb'],'relpath')
  arr=None
  if m['K']:
   with np.load(tree/rel,allow_pickle=False) as z:arr=dict(z)
  else:need(not (tree/rel).exists(),'unexpected_empty')
  verify_entry(m,slots[key],arr,q,rows,obs)
 return tree

def publish(batch,rows,root):
 root=Path(root);root.mkdir(parents=True,exist_ok=True)
 obs=np.load(POOL/'observed.npy',mmap_mode='r',allow_pickle=False)
 check_keys([q for q,_,_ in batch])
 stage=Path(tempfile.mkdtemp(prefix='.offline_',dir=root))
 try:
  tree=stage/'accepted'/'staging';led=stage/'ledger';led.mkdir();tree.mkdir(parents=True)
  index={};nn=0
  with (led/'query_ledger.jsonl').open('w') as ql,(led/'hit_ledger.jsonl').open('w') as hl:
   for q,info,hits in batch:
    hs,m,arr=gate_and_materialize(q,info,hits,rows,obs)
    slots=[e for e in hs if e['slot'] is not None]
    verify_entry(m,slots,arr,q,rows,obs)
    index[q['key']]=m;nn+=len(slots)
    ql.write(canon(dict(**q,**info,K=m['K'],source='seqonly',query_sha256=content(q)))+'\n')
    for e in hs:hl.write(canon(e)+'\n')
    if arr is not None:
     file=tree/m['relpath'];file.parent.mkdir(parents=True,exist_ok=True)
     np.savez_compressed(file,**arr)
  (tree/'index.json').write_text(canon(index)+'\n')
  man=dict(policy=POLICY,schema='h3-fixture-1',n_entities=len(batch),n_slots=nn,
    n_nonempty=sum(m['K']>0 for m in index.values()),n_empty=sum(m['K']==0 for m in index.values()),
    input_sha256={str(f):h for f,h in PIN.items()},adapter_sha256={f.name:hashfile(f) for f in (Path(__file__),H/'retrieval.py',H/'score_entities.py',H/'snapshot_check.py')},
    snapshot_check='5348 live clean mmCIF byte hashes vs pinned registry',
    seqonly='eligible UID NW + RiNALMo + Vienna + frozen PairRidge15. No Rfam lookup, Rfam gate input null.',
    ledger={f.name:hashfile(f) for f in led.iterdir()},files={str(f.relative_to(tree)):hashfile(f) for f in tree.rglob('*') if f.is_file()})
  bid=content(man)
  tree.rename(tree.parent/bid)
  (led/'manifest.json').write_text(canon(man)+'\n')
  validate_pack(stage,bid,rows)
  # index.json cannot become visible before all arrays validate. Each namespace is immutable.
  (root/'accepted').mkdir(exist_ok=True)
  if (root/'ledger').exists():need(hashfile(root/'ledger/manifest.json')==hashfile(led/'manifest.json'),'build requires a fresh root')
  else:led.rename(root/'ledger')
  if not (root/'accepted'/bid).exists():(stage/'accepted'/bid).rename(root/'accepted'/bid)
  validate_pack(root,bid,rows)
  out=root/'BUILD_ID'
  if out.exists():need(out.read_text().strip()==bid,'build_id conflict')
  else:
   (stage/'BUILD_ID').write_text(bid+'\n');(stage/'BUILD_ID').rename(out)
  return bid
 finally:shutil.rmtree(stage)
if __name__=='__main__':
 import pickle
 rows=verify_pool()
 buf=(W/'tmp/private_scoring.bin').read_bytes()
 need(digest(buf)==(W/'tmp/private_scoring.sha').read_text(),'scratch digest')
 batch=pickle.loads(buf);need([q for q,_,_ in batch]==make_queries(),'sample identity')
 bid=publish(batch,rows,Path(sys.argv[1]) if len(sys.argv)>1 else H)
 print('verified fixture',bid)
