from common import *
guard()
import numpy as np
T3=Path(os.environ['T3']);T1=Path(os.environ['T1'])
d=load(T3/'train_dev.json')
ref=load('input/overlap.json')
qc=load(T3/'rfdev_pp.json');grid=load(T3/'dev_grid.json')
# Historical T3 exposure audit using lengths, IDs and archived score arrays only.
z=np.load(T1/'rinalmo_train_unique_pooled.npz')
units=z['template_to_row'];lens=z['length'][units];tids=z['tid'].tolist()
seq_sha=z['seq_sha1'][units]
idx={t:i for i,t in enumerate(tids)}
pdbs=[t.split('_')[0] for t in tids]
def select(score,valid,n):
 jj=np.flatnonzero(valid)
 used=set();keys=set();out=[]
 for k in jj[np.argsort(-score[jj],kind='stable')]:
  if units[k]in used or pdbs[k]in keys:continue
  used.add(units[k]);keys.add(pdbs[k]);out.append(tids[k])
  if len(out)==n:break
 return out
gridset=set();ridge=set()
for x in d['dev']:
 k=x['tid'];n=x['length'];z=np.load(T3/'dev1d'/(k+'.npz'))
 fam=np.zeros(len(tids),'f')
 for q in qc['queries'][k]:
  cols={c:q['pp'][pos]for pos,c in enumerate(q['match_col'])if c>=0}
  for t in qc['train'][q['accession']]:
   cnt=sum(int(c in cols and min(cols[c],t['pp'][j])>=.7)for j,c in enumerate(t['match_col']))
   for tid in t['tids']:
    i=idx[tid];fam[i]=max(fam[i],min(1.,cnt/max(len(cols),1)))
 for p in grid['retrieval']:
  score=z['nw']+p['pool']*(z['pool']-.5)+p['family']*fam-.06*abs(np.log(lens/n))
  pick=select(score,z['valid'],32)
  gridset.update(pick[:12])
  if all(grid['choice'][f]==p[f]for f in ['pool','family']):
   assert pick==load(T3/'devwork'/(k+'_features.json'))['tids']
   ridge.update(pick)
t3dev={x['tid']for x in d['dev']}
def overlaps(ts):
 pp={t.split('_')[0]for t in ts}
 keys={seq_sha[idx[t]]for t in ts}
 return dict(n=len(ts),pdb_hits=sorted(q['pdb']for q in queries()if q['pdb']in pp),sequence_hits=sorted(q['pdb']for q in queries()if hashlib.sha1(q['seq'].encode()).hexdigest()in keys))
out={k:overlaps(ts)for k,ts in [('dev',t3dev),('ridge',ridge),('grid',gridset),('any',gridset|ridge|t3dev)]}
assert out['ridge']['pdb_hits']==ref['dev_candidates_pdb_overlap']
out['no_dev_pdb']=[q['id']for q in queries() if q['pdb']not in out['any']['pdb_hits']]
out['no_dev_pdb_or_exact_seq']=[q['id']for q in queries() if q['id']in out['no_dev_pdb']and q['pdb']not in out['any']['sequence_hits']and not ref['exact_seq_matches'][q['id']]]
dump('exposure.json',out)
for k in ('dev','ridge','grid','any'):print(k,out[k]['n'],len(out[k]['pdb_hits']),len(out[k]['sequence_hits']))
print(len(out['no_dev_pdb']),len(out['no_dev_pdb_or_exact_seq']))
