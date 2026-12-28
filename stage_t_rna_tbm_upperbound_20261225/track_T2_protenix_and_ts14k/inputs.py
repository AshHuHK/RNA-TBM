"""Project validation entries to sequence/date/id only. No validation labels emitted."""
from common import *
assert active()
def project():
 for r in load_corpus('val_queries_39'):
  s=r['seq'].upper().replace('T','U').replace('X','N')
  assert len(s)==r['length'] and not set(s)-set('ACGUN')
  yield dict(id=r['tid'],pdb=r['pdb_id'],L=len(s),seq=s,release=r['release_date'],n_ambiguous=s.count('N'),sequence_sha256=hashlib.sha256(s.encode()).hexdigest())
q=list(project());assert len(q)==39 and len({r['pdb']for r in q})==35
guard()
a=load_corpus('train_templates');pids=set(r['pdb_id']for r in a)
assert len(a)==7925 and len(pids)==5478 and len(set(r['seq']for r in a))==3433
assert not pids&{r['pdb'] for r in q}
assert all(x['release_date']for x in a)
idx=W15/'data/unified_feature_index.json';bank=load(idx)
meta=[]
for r in q:
 s=r['seq'];meta.append(dict(id=r['id'],length=r['L'],release=r['release'],ambig=r['n_ambiguous'],bank_hit=int(r['sequence_sha256']in bank),strictly_prior=sum(x['release_date']<r['release'] for x in a),equal_sequence_prior=sum(x['seq']==s and x['release_date']<r['release']for x in a),sequence_sha256=r['sequence_sha256']))
dump('input/query.json',q)
dump('input/protenix.json',[dict(name=r['id'],sequences=[dict(rnaSequence=dict(sequence=r['seq'],count=1))])for r in q])
tsv('input/query_audit.tsv',meta)
log('queries',len(q),'bank hits',sum(r['bank_hit']for r in meta),'min prior',min(x['strictly_prior']for x in meta),'identical_prior',sum(x['equal_sequence_prior']>0 for x in meta))
pre=[x for x in a if x['release_date']<='2021-09-30']
assert len(pre)==4966
files=[weight,tsck,idx,W15/'eval_wave15_scratch.py',W15/'train_rfmcofold_omni_scratch.py',tbm/'scripts/tbm_metrics.py',tbm/'scripts/build_tbm_corpus.py',corpus/'train_templates.pkl',corpus/'corpus_stats.json']
hs={str(p):sha(p)for p in files}
assert hs[str(weight)]==wh
dump('input/source.json',dict(utc=now(),hashes=hs,pdb_overlap=0,n_pre2021=len(pre),all_queries=len(q),all_train=len(a),release_max_train=max(x['release_date']for x in a),release_min_val=min(r['release']for r in q)))
lock('INPUT.sha256',['inputs.py','common.py',*Path('input').glob('*')])
log('input locked',hs[str(tsck)])
status('39 条输入已隔离，模型及语料摘要核验通过，准备 BF16 原生推理')
