"""Wave 1A engineering adapter, strictly offline inputs. No production publication."""
import ast,csv,ctypes as ct,datetime as dt,hashlib,json,math,re,struct,sys
from pathlib import Path
from collections import Counter
import numpy as np
from snapshot_check import H,W,ROOT,V,VC,REG,TIME,CIF,pinned,need,hashfile
TRAIN=VC/'manifests/train_abc_clean_v2.jsonl'
BAN=V/'manifests/banned_template_pdbs_250630.json'
M2=ROOT/'work_rna_tpl_m2_20261225/step1_pool_and_t3'
METRICS=ROOT/'work_tbm_upperbound_20261225/scripts'
BACKEND=VC/'build_rna_tpl_v2.py'
POOL=V/'v1_rna_tpl/pool'
PIN={
 BACKEND:'312e0e8498fc8b2e601908351496ca88f36e1dddf25dbcafb4ad3927cfe97377',
 BAN:'a47626f9f2389a5beea86e350620c8c9d4b18a6cbc9339e0092a874764a19b4c',
 TRAIN:'c5032c53b63277526d1dc81d1a2fe7a18a3fa421884af8bdfb0ed0fdfc2dddc5',
 V/'v1_rfm_features/merged_feature_index.json':'f23e1b2547f502ebe1169843669f9cecc66fda6cd2917298dd7b3e5d39941e7e',
 M2/'affine.so':'d13eda7236f58842e2a8725b36be0b207186fb64873eaa4e89ff2039d987c0a3',
 M2/'reranker_refit/LOCKED.json':'591d7361fbc06eb741858d206adf94937aa9f7647910de48c4a288433603911f',
 M2/'reranker_refit/pairridge.json':'b4678e11387988b6b6a47d2f83c701ae0d0fea29d5a7984a4dc625b138861b6e',
 METRICS/'tbm_metrics.py':'3f3608780b4cd9f2535f7e516a1c71de327c7fb038c6924f7cf858898cc76d58',
 METRICS/'tbm_geometry_ext.py':'00822cc79b67b1894ed061bd37f0e2c6da3057ef6f29b9fbf23fa396a8fd1d2d',
 POOL/'observed.npy':'a7f141e3f0f001a2443575b926813707b197507963bd2d68c81688da749553d0',
 POOL/'unique_seqs.json':'243ef28275a0552afee9d60d41b37c836d512fbadbbe0346fc5137eb67f26bb1',
 POOL/'ri_pooled.npz':'82fe77e75590c1b534472a07d6301267a1a522306cefbee5dbaa5eaaeac802e2',
 TIME:'7a5861da7a80bfcdb93215ac8ec854cc903744baee121d20854fee9a0bbc6121',
 TIME.parent/'rules257.py':'100e021081401660138ad9c526fc82c345a6bc84fdb8fade6142568e83bfb002',
 REG:'96430bd18d98a106a2677a1d85b55cfe7bf37d9e2f4da113a48e268a3e572655',
 H/'snapshot_verified.tsv':'05e093865723a7de03a4e5b10c1812d35d07077316582d4afedb071686dd7ad9'}
def norm(s):return re.sub('[^ACGU]','N',''.join(s.upper().split()).replace('T','U'))
def digest(x):return hashlib.sha256(x).hexdigest()
def canon(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
def content(x):return digest(canon(x).encode())
def iso(s):
 d=dt.date.fromisoformat(s);need(s==d.isoformat(),'invalid_date');return d
def cut(date):return min(dt.date(2025,6,30),iso(date)-dt.timedelta(days=60)).isoformat()
def check_row(r,actual,bans):
 p=r['pdb']
 need(re.fullmatch('[0-9a-z]{4}',p) and r.get('allowed') is True,'allowlist')
 need(r.get('schemeI_rd')==0 and r.get('late_rev')==0 and p not in bans,'excluded')
 need(re.fullmatch('[0-9a-f]{64}',actual or '') and actual==r.get('snapshot_sha256'),'snapshot')
 need(iso(r['release_date'])<=iso(r['last_local_revision'])<=dt.date(2025,6,30),'revision')
 need(norm(r['seq'])==r['seq'] and digest(r['seq'].encode())==r['seq_sha256'] and len(r['seq'])==r['length'],'identity')
def verify_pool():
 for f,h in PIN.items():need(hashfile(f)==h,'resource '+f.name)
 rows,dates=pinned()
 # ID-only exclusions from the published training allowlist. Never open excluded structures.
 bans={p.lower() for p in json.loads(BAN.read_text())}
 snapshots={p:h for h,p in (line.split() for line in (H/'snapshot_verified.tsv').read_text().splitlines())}
 need(len(snapshots)==5348,'snapshot count')
 for i,r in enumerate(rows):
  p=r['pdb'];d=dates[p]
  r.update(allowed=d['eligible_pool_pdb']=='1',schemeI_rd=int(d['research']),late_rev=int(d['late']),pool_row=i)
  check_row(r,snapshots.get(p),bans)
 return rows
def eligible(q,r):
 # Consumes the certified pool, always checked before selecting any UID.
 return (r['allowed'] is True and not r['schemeI_rd'] and not r['late_rev']
    and r['pdb'].strip().lower()!=q['pdb'].strip().lower() and r['release_date']<=r['last_local_revision']<=q['cut']
    and q['L']<=2*r['length'] and r['length']<=2*q['L'])
def eligible_rows(q,rows):
 need(q['cut']==cut(q['date']) and q['pdb'].strip() and len(q['seq'])==q['L'] and digest(q['seq'].encode())==q['sha'],'query')
 return [i for i,r in enumerate(rows) if eligible(q,r)]
def std(n,m,equal):
 return type(n) is int and type(m) is int and type(equal) is bool and not equal and 0<=n<=m and m>=2 and 20*n<=19*m
def make_queries():
 # One distinct 10..96-nt entity per PDB. Eight historical + 120 recent by manifest order.
 qs=[];pdbs=set();old=recent=0
 with TRAIN.open() as f:
  for number,line in enumerate(f,1):
   r=json.loads(line);date=r['release_date'];p=r['pdb_id'].lower()
   if p in pdbs or (date<'2020-01-01' and old>=8) or (date>='2020-01-01' and recent>=120):continue
   for c in r['rna_chains']:
    s=norm(c['sequence'])
    if not 10<=len(s)<=96:continue
    h=digest(s.encode())
    need(h==c['seq_sha256'] and len(s)==c['len'],'query chain identity')
    q=dict(pdb=p,sha=h,seq=s,L=len(s),date=date,cut=cut(date),key=p+'_'+h[:16],row=number,
           entity_id=c['entity_id'],aid=c['asym_id_int'],block_g=r['block_g'])
    qs.append(q);pdbs.add(p)
    if date<'2020-01-01':old+=1
    else:recent+=1
    break
   if len(qs)==128:break
 need(len(qs)==128 and len({q['key'] for q in qs})==128,'entity count')
 return qs
def backend(rows):
 # Load only the pure scoring routines of the SHA-pinned M2 implementation.
 # Strip the cache shortcuts, filesystem writes and main entrypoint in memory.
 parsed=ast.parse(BACKEND.read_text());nodes=[]
 for node in parsed.body:
  if node.lineno<295:nodes.append(node)
  elif isinstance(node,ast.FunctionDef) and node.name=='_process_seq_group':
   node.body=[n for n in node.body if 297<=n.lineno<318 or 333<=n.lineno<514]
   node.body.append(ast.Return(ast.parse('(_get_nw_sim,_eval_row,q_h is None)',mode='eval').body))
   node.returns=None;nodes.append(node)
 module=ast.fix_missing_locations(ast.Module(nodes,type_ignores=[]))
 need(not any(isinstance(n,ast.Assert) for n in ast.walk(module)),'no asserts')
 ns={'__name__':'offline_m2_scoring'}
 exec(compile(module,str(BACKEND),'exec'),ns)
 sys.path.insert(0,str(METRICS))
 import tbm_geometry_ext,tbm_metrics
 f=ct.CDLL(str(M2/'affine.so')).affine
 f.argtypes=[ct.c_int]*3+[ct.c_char_p]*2+[ct.c_void_p]*2+[ct.c_float]*3+[ct.c_void_p];f.restype=ct.c_float
 z=np.load(POOL/'ri_pooled.npz',allow_pickle=False)
 useqs=json.loads((POOL/'unique_seqs.json').read_bytes())
 for r in rows:need(useqs[r['seq_uid']]==r['seq'],'uid mismatch')
 feat=json.loads((V/'v1_rfm_features/merged_feature_index.json').read_bytes())
 # Restrict queries to train-only lookup keys, templates to the approved registry.
 allowed={r['seq_sha256'] for r in rows}|{q['sha'] for q in make_queries()}
 blocked=('sealed','lockbox','/test_post','/e2026','/e_2026','.claude')
 feat={k:[x for x in v if x.startswith(str(ROOT)+'/') and not any(b in x.lower() for b in blocked)] for k,v in feat.items() if k in allowed}
 g=ns['_G'];g.update(dp=f,reg=rows,obs=np.load(POOL/'observed.npy',mmap_mode='r',allow_pickle=False),
    useqs=useqs,ri_means=z['means'].astype('f4'),ri_maxes=z['maxes'].astype('f4'),ri_has=z['has'].astype(bool),
    feat_idx=feat,grid=json.loads((M2/'reranker_refit/LOCKED.json').read_bytes())['grid_choice'],
    pairridge=json.loads((M2/'reranker_refit/pairridge.json').read_bytes()),cache_root=None,pool_sha=PIN[REG],
    tbm_geom=tbm_geometry_ext,tbm_metrics=tbm_metrics)
 z.close()
 for name,field in dict(pool_pdbs='pdb',pool_dates='release_date',pool_revs='last_local_revision',pool_lens='length',pool_uids='seq_uid',pool_shas='seq_sha256',pool_snap_shas='snapshot_sha256').items():
  g[name]=np.array([r[field] for r in rows])
 return ns
def mapping(q,r,m,obs):
 m=np.asarray(m)
 need(m.dtype.kind=='i' and m.shape==(q['L'],) and np.all(m>=-1),'mapping type')
 ii=np.flatnonzero(m>=0);jj=m[ii]
 need(np.all(np.diff(jj)>0) and np.all(jj<r['length']),'mapping order')
 matches=sum(int(q['seq'][i]!='N' and q['seq'][i]==r['seq'][j]) for i,j in zip(ii,jj))
 d=int(np.isfinite(obs[r['offset']+jj,2]).all(1).sum())
 return matches,len(ii),d
def build_hits(q,rows,legal,ns):
 need(legal==eligible_rows(q,rows),'legal set')
 g=ns['_G'];pre,ev,miss=ns['_process_seq_group']((q['sha'],q['seq'],[]))
 def key(i):
  r=rows[i];uid=r['seq_uid'];nw,sim=pre(uid)
  score=nw+float(g['grid']['pool'])*(sim-.5)-.06*abs(np.log(r['length']/float(q['L'])))
  need(math.isfinite(score),'pre rank')
  return (-score,uid,r['pdb'],i)
 order=sorted(legal,key=key)
 rejects=Counter();pool=[];usedp=set();useds=set();trail=[]
 for i in order:
  r=rows[i];sh=r['seq_sha256']
  if sh==q['sha']:reason='equal_sequence'
  elif r['pdb'] in usedp or sh in useds:reason='duplicate'
  else:
   z=ev(i)
   if not z['ok']:reason='insufficient_alignment'
   else:
    nm,M,D=mapping(q,r,z['m'],g['obs'])
    need((nm,M,D)==(z['n_match'],z['n_aligned'],z['n_direct']),'map counts')
    if not std(nm,M,sh==q['sha']):reason='high_id'
    else:
     pool.append(z);usedp.add(r['pdb']);useds.add(sh);reason='score'
  trail.append((i,reason));rejects[reason]+=1
  if len(pool)==20:break
 med=ns['_medoid_tm']([z['c1_nan'] for z in pool],q['L'])
 w=g['pairridge']
 for z,t in zip(pool,med):
  feats=dict(z['feats'],medoid_tm=float(t))
  z['feats']=feats
  z['t3']=float((np.array([feats[k] for k in w['keys']],dtype='f8')/np.asarray(w['std']))@np.asarray(w['coef']))
  z['source']='seqonly';z['search3d_tm']=None;z['rfam']=None
  need(math.isfinite(z['t3']),'score')
 pool.sort(key=lambda z:(-z['t3'],z['seq_uid'],z['pdb'],z['row_i']))
 info=dict(n_legal=len(legal),n_uid=len({rows[i]['seq_uid'] for i in legal}),legal_sha256=content(legal),
           pre_order_sha256=content(order),inspected=trail,unexamined_after_20=len(legal)-len(trail),
           retrieved=dict(rejects),query_missing_rinalmo=miss,medoid_passes=int(bool(pool)))
 return info,pool
