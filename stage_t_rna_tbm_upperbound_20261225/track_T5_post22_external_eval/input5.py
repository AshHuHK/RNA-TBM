from common import *
guard()
import numpy as np,pickle
if np.__version__.startswith('1.'):
 sys.modules['numpy._core.numeric']=np.core.numeric
 sys.modules['numpy._core.multiarray']=np.core.multiarray
assert active()
T3=Path(os.environ['T3'])
check(T3/'LOCKED_T3_CONFIG.json','1d4dc6490bcca293a3873d44d9c89fbd12a9c8372cae3e35e7996b1c7c566b4c')
cfg=load(T3/'LOCKED_T3_CONFIG.json')['payload']
for n,h in cfg['inputs'].items():check(T3/n,h)
assert load(T3/'ridge.json')==cfg['ridge']
with open(Path(os.environ['A5'])/'post22_47_rnafold_bpp.pkl','rb')as f:keys=sorted(pickle.load(f).keys())
manifest={t['pdb'].lower():t for t in load(os.environ['MAN'])['targets']}
assert len(keys)==47
Q=[]
for k in keys:
 p=k.split('_')[0]
 m=manifest[p]
 s=m['seqs'][0].upper().replace('T','U').replace('X','N')
 assert set(s)<=set('ACGUN') and len(s)>0
 Q.append(dict(id=k,pdb=p,L=len(s),release=m['release_date'],seq=s,sequence_sha256=hashlib.sha256(s.encode()).hexdigest()))
dump('input/query.json',Q)
dump('input/protenix.json',[dict(name=r['id'],sequences=[dict(rnaSequence=dict(sequence=r['seq'],count=1))])for r in Q])
A=[a for a in load_corpus('train_templates')if a['release_date'] and a['release_date']<='2021-09-30']
p={q['pdb']for q in Q};t={a['pdb_id']for a in A}
assert len(p)==47 and len(A)==4966 and len(t)==3473 and not (p&t)
seqs=sorted({a['seq'] for a in A},key=lambda s:(len(s),s))
matches={q['id']:[a['tid']for a in A if q['seq']==a['seq'].replace('X','N')]for q in Q}
dev=load(T3/'train_dev.json')['dev']
cands=set(t.split('_')[0]for path in (T3/'devwork').glob('*_features.json')for t in load(path)['tids'])
devp={x['pdb_id']for x in dev}
devseq={x['seq'].replace('X','N')for x in dev}
stat=dict(n=47,train=len(A),train_pdb=len(t),train_unique=len(seqs),pdb_overlap=sorted(p&t),exact_seq_matches=matches,n_exact_queries=sum(bool(x)for x in matches.values()),n_exact_entities=sum(map(len,matches.values())),lengths=[q['L']for q in Q],dev_queries_pdb_overlap=sorted(p&devp),dev_queries_same_sequence=[q['id']for q in Q if q['seq']in devseq],dev_candidates_pdb_overlap=sorted(p&cands),query_sources='IDs from BPP dictionary keys. Sequences and dates from POST22 manifest, first strand only. No target structure file.')
dump('input/overlap.json',stat);print({k:v for k,v in stat.items()if k!='exact_seq_matches'})
Path('rfam').mkdir(exist_ok=True)
Path('rfam/train.fa').write_text(''.join(f'>u{i}\n{s}\n'for i,s in enumerate(seqs)))
Path('rfam/query.fa').write_text(''.join('>'+q['id']+'\n'+q['seq']+'\n'for q in Q))
lock('INPUT.sha256',list(Path('input').glob('*.json'))+['common.py','input5.py','rfam/query.fa','rfam/train.fa',T3/'LOCKED_T3_CONFIG.json',T3/'ridge.json'])
