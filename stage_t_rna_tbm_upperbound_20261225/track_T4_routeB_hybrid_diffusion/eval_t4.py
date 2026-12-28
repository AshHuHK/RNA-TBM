"""Scoring only, after both the training-pilot decision lock and the blind 39-query lock."""
from common import *
def allow_eval(event,args):
 if event=='open'and isinstance(args[0],(bytes,str)):
  p=os.path.abspath(os.fsdecode(args[0]))
  if p==str(corpus/'val_queries_39.pkl'):return
 block(event,args)
sys.addaudithook(allow_eval)
from measure import *
def unlock():
 assert active() and not Path('OPEN_EVAL.json').exists()
 for name in ['PILOT_INPUT','PILOT_PRED','OBS_pilot','SS_pilot','GATE_PLAN','LOCKED_T4','VAL_INPUT','SS_val','OBS_val','VAL_PRED','BLIND_T4']:verify(name+'.sha256')
 h=sha(corpus/'val_queries_39.pkl')
 assert h=='399dcdd487ede9a844198bcb12757cd373daf60247f42cc32a5340f68a917a91'
 dump('OPEN_EVAL.json',dict(utc=now(),permission='§154 scoring only. All samples, template input mappings, selectors, thresholds and scoring code prelocked.',lock=sha('BLIND_T4.sha256'),pilot=sha('LOCKED_T4_CONFIG.json'),labels=h))
 status('T4 预测、物理特征和路由全部锁定，开始独立评价 39 条的配对指标')
def verify_read():
 assert active()
 z=load('OPEN_EVAL.json')
 assert z['lock']==sha('BLIND_T4.sha256')and z['pilot']==sha('LOCKED_T4_CONFIG.json')
 verify('BLIND_T4.sha256');verify('LOCKED_T4.sha256');verify('GATE_PLAN.sha256')
 check(corpus/'val_queries_39.pkl',z['labels'])
 check(tbm/'scripts/tbm_metrics.py',load('input/pilot_sources.json')[str(tbm/'scripts/tbm_metrics.py')])
def run():
 verify_read()
 dest=Path('scores');dest.mkdir(exist_ok=True)
 gt={x['tid']:x for x in load_corpus('val_queries_39')};assert len(gt)==39
 qs=sorted(load('input/val.json'),key=lambda r:-r['L'])
 start,stride=map(int,sys.argv[1:3])
 for q in qs[start::stride]:
  assert active()
  k=q['id'];t=time.monotonic();target=dest/(k+'.json')
  if target.exists():continue
  x=gt[k];assert q['seq']==x['seq'].replace('X','N').replace('T','U')and x['release_date']==q['release']
  p=Path('routeB_val39_preds')/k
  f=load(Path('choices')/(k+'.json'))
  check(p/'done.json',f['prediction_sha'])
  for file,h in load(p/'done.json')['hashes'].items():check(file,h)
  results=score_set(q,p,x,f['features'],'val')
  assert all(np.isfinite(z['rmsd'])and z['n_hole_beads']>=0 for z in results)
  dump(target,dict(id=k,pdb=q['pdb'],L=q['L'],historical=x['v961_ref'],decision=f['selection'],scores=results))
  log('evaluated',k,len(results),time.monotonic()-t)
if __name__=='__main__':
 if '--unlock'in sys.argv:unlock()
 else:run()
