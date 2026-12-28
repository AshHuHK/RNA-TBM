from pathlib import Path
import os,sys,hashlib,pickle,json
import numpy as np
T=Path(os.environ['T'])
CP=T/'shared_corpus'
sys.path.insert(0,str(T/'scripts'))
import tbm_metrics as M
if int(np.__version__.split('.')[0])<2:
 sys.modules['numpy._core.numeric']=np.core.numeric
 sys.modules['numpy._core.multiarray']=np.core.multiarray
def save(path,d):
 Path(path).write_text(json.dumps(d,ensure_ascii=False,indent=1,allow_nan=False)+'\n')
def sha(s):return hashlib.sha1(s.encode()).hexdigest()
Q,A=[pickle.loads((CP/(s+'.pkl')).read_bytes()) for s in ['val_queries_39','train_templates']]
U=sorted({a['seq'] for a in A},key=lambda s:(len(s),s))
uids={s:i for i,s in enumerate(U)}
ui=np.array([uids[a['seq']] for a in A])
ids=[a['tid'] for a in A]
qids=[a['tid'] for a in Q]
old=np.array([a['release_date']<='2021-09-30' for a in A])
assert len(set(ids))==len(A)==7925 and len(Q)==len(set(qids))==39 and len(U)==3433 and old.sum()==4966
assert not ({a['pdb_id'] for a in A}&{q['pdb_id'] for q in Q})
assert all(a['length']==len(a['seq'])==len(a['coords_3bead']) for a in Q+A)
if __name__=='__main__':
 print(sum(map(len,U)),sum(a['length'] for a in A),sum(len(s)>1022 for s in U),set(''.join(U)),set(''.join(q['seq'] for q in Q)))
 print([(q['tid'],q['length'],q['n_c1']) for q in Q])
 print(np.nanpercentile(np.vstack([a['eta_theta'] for a in A]),[0,10,50,90,100]))
 for path,n,s in [('val',qids,[q['seq']for q in Q]),('train',['u%d'%i for i in range(len(U))],U)]:
  Path('tmp/rfam/'+path+'.fa').write_text(''.join('>'+k+'\n'+v+'\n'for k,v in zip(n,s)))
