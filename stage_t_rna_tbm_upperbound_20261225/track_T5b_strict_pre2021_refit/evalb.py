from commonb import *
from align3 import coords
import multiprocessing as mp
def getlabels(panel):
 p=(Path(os.environ['C5'])/'post22_47_queries.pkl') if panel=='POST22'else CP/'val_queries_39.pkl'
 raw=p.read_bytes();labels=pickle.loads(raw)
 if isinstance(labels,dict):labels=list(labels.values())
 by={q['tid']:q for q in labels}
 for rec in panels[panel]:
  q=by[rec['id']]
  assert q['seq'].replace('X','N')==rec['seq']and q['pdb_id']==rec['pdb']and q['length']==rec['L']
 assert len(by)==len(panels[panel])
 return list(by.values()),hashlib.sha256(raw).hexdigest()
def score(item):
 region,q=item;k=q['tid'];pdb=q['pdb_id'];L=q['length']
 item=load('blindb/'+k+'.json');ispost=region=='POST22'
 h=load((T5 if ispost else T3)/'blind'/(k+'.json'))
 src=h['pool']if ispost else h['pools']['cut2021']
 with np.load((T5 if ispost else T2)/'protenix_v05_preds'/k/'coords.npz') as z:
  pt=[dict(M.evaluate_prediction_against_query(z['coords_3bead'][i],q,np.ones(L,bool)),tid='sample_'+str(i),rank=j+1)for j,i in enumerate(np.argsort(-z['ranking_score'],kind='stable'))]
 assert pt[0]['tid']=='sample_'+str(h['sample'])
 exact=k in exact_hit
 meta=dict(qid=k,region=region,pdb=pdb,L=L,plddt=h['plddt'],ptm=h['ptm'],gate=h['gate'],sample=h['sample'],exact=exact,n_chains_manifest=int(q['n_chains_manifest'])if ispost else None,novel=bool(q['strictly_novel_vs_pre2021'])if ispost else None)
 out=dict(meta=meta,results={})
 cache={};rows=src['rows']
 def ev(t,m):
  key=t,tuple(m)
  if key not in cache:
   a,b=coords(idx[t],np.array(m),True)
   cache[key]=M.evaluate_prediction_against_query(a,q,b)
   assert np.isfinite(cache[key]['rmsd_3bead'])
  return cache[key]
 for b,rd in item['budgets'].items():
  predictions={'Protenix':pt}
  for name in ['baseline','swap_only','grid_branch']:
   g=name=='grid_branch'
   data=item['grid_rows'] if g and item['grid_rows'] else rows
   for stage,method,i in [('Reranker','combo',4),('SeqOnly_PairRidge','pure',3),('Dual_Ridge','ridge',4),('Pair_Ridge','pair',3),('NW','dual',0),('PairC2F','dual',3),('DualGeom','dual',4)]:
    ids0=rd['grid_dual'if g else 'dual'] if method=='dual'else rd[name][method]
    results=[dict(ev(t,data[t]['maps'][i]),tid=t,rank=r+1)for r,t in enumerate(ids0[:4])]
    if b=='20'and stage=='Reranker'and name!='baseline':
     fn=Path('strict_preds'if g else 'swap_preds')/(k+'.npz')
     with np.load(fn)as f:
      assert f['tid'].tolist()==ids0[:4]
      for j,v in enumerate(results):
       assert v['coverage']==round(float(f['mapped_mask'][j].mean()),4)
    predictions[name+'.'+stage]=results
   predictions[name+'.Gate']=pt if h['gate']else predictions[name+'.Reranker']
  scores={}
  for method,v in predictions.items():
   scores[method]=dict(rank1=v[0],best=min(v,key=lambda x:x['rmsd_3bead']))
  out['results'][b]=scores
 out['unique_tbm_maps']=len(cache)
 save(Path('scores')/(k+'.json'),out)
 return k,len(cache)
if __name__=='__main__':
 assert os.environ.get('T3_MODE')=='evaluation'
 active();verify('LOCKED.sha256');verify('DEVELOPMENT.sha256');verify('BLIND_T5B.sha256')
 verify(T3/'BLIND.sha256');verify(T5/'BLIND_POST22.sha256')
 assert not Path('UNLOCK.json').exists()
 opened=now();print('open',opened)
 todo=[];inputs={}
 for panel in panels:
  labels,inputs[panel]=getlabels(panel)
  todo.extend((panel,q)for q in labels)
 assert len(todo)==86
 z=load('EXPOSURE_QC.json')['inference']
 exact_hit=set(z['POST22']['seq_hits']+z['VAL39']['seq_hits'])
 assert len(exact_hit)==5
 save('UNLOCK.json',dict(utc=opened,targets=inputs,lock=digest('LOCKED_T5B_PRE2021.json'),blind=digest('BLIND_T5B.sha256'),eval_file=digest(__file__)))
 Path('scores').mkdir()
 with mp.get_context('fork').Pool(4)as p:
  for x in p.imap_unordered(score,sorted(todo,key=lambda v:-v[1]['length'])):print(now(),*x)
 assert len(list(Path('scores').glob('*.json')))==86
 verify('BLIND_T5B.sha256')
 print('done',now())
