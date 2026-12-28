"""Before evaluation, freeze all blind decisions and validate every saved full-atom CIF."""
from common import *
guard()
from physics import *
from routing import *
import gemmi
def check_cif(p,at,x):
 block=gemmi.cif.read_file(str(p)).sole_block()
 col=lambda k:np.array([gemmi.cif.as_string(v)for v in block.find_values('_atom_site.'+k)])
 assert np.array_equal(col('label_seq_id').astype(int)-1,at['idx'])
 assert np.array_equal(col('label_atom_id'),at['name'])
 assert ''.join(col('label_comp_id')[at['bead'][:,2]])==str(at['seq'])
 y=np.array([col('Cartn_'+k).astype(float)for k in 'xyz']).T
 err=float(abs(y-x).max());assert err<.001
 return err
def check_case(folder,q,cfg):
 k=q['id'];meta=load(folder/'done.json');at=dict(np.load(folder/'atoms.npz'))
 assert meta['id']==k and meta['n_samples']==5 and meta['seed']==cfg['seed']
 assert set(meta['arms'])=={'native'}|{s+'__'+a for a in cfg['grid'] for s in cfg['sources']}
 assert str(at['seq'])==q['seq'] and meta['L']==len(str(at['seq']))
 for p,h in meta['hashes'].items():check(p,h)
 table=[]
 for s,b in meta['templates'].items():
  assert b['date']<q['release'] and b['tid']==q['templates'][s]['tid']
  x=dict(np.load(folder/(s+'_raw.npz')))
  assert not x['confidence'][~x['mask']].any()
  e=check_cif(folder/(s+'_ccd_proxy.cif'),at,x['full'])
  table.append(dict(id=k,arm=s+'_proxy',j=0,n_atoms=len(x['full']),xyz_err=e))
 for arm,r in meta['arms'].items():
  a=dict(np.load(folder/arm/'coords.npz'))
  assert int(np.argmax(a['ranking_score']))==r['j']
  assert np.array_equal(a['coords_3bead'],a['full'][:,at['bead']])
  assert a['coords_3bead'].shape==(5,q['L'],3,3)
  for j,x in enumerate(a['full']):
   e=check_cif(folder/arm/('sample_%d.cif'%j),at,x)
   table.append(dict(id=k,arm=arm,j=j,n_atoms=len(x),xyz_err=e))
  if arm=='native':
   p=t2/'protenix_v05_preds'/k/'coords.npz'
   check(p,load('input/val_sources.json')[k]['native_coords'])
   old=dict(np.load(p))
   # Reproduction audit only. No values from earlier tracks enter the router.
   diff={field:float(abs(old[field]-a[field]).max())for field in ('coords_3bead','ranking_score','plddt','ptm')}
   diff['same_choice']=int(np.argmax(old['ranking_score'])==r['j'])
 return table,dict(id=k,**diff)
def main():
 assert active()and not Path('OPEN_EVAL.json').exists()
 for f in ('LOCKED_T4.sha256','VAL_INPUT.sha256','SS_val.sha256','OBS_val.sha256','GATE_PLAN.sha256'):verify(f)
 qs=load('input/val.json');cfg=load('LOCKED_T4_CONFIG.json')
 dest=Path('choices');dest.mkdir(exist_ok=True)
 for q in sorted(qs,key=lambda q:q['L']):
  k=q['id'];folder=Path('routeB_val39_preds')/k;t=dest/(k+'.json')
  assert active()
  if not (folder/'done.json').exists():
   if '--available' in sys.argv:continue
   raise RuntimeError('incomplete '+k)
  if t.exists():
   assert load(t)['prediction_sha']==sha(folder/'done.json')
   continue
  check_rows,diff=check_case(folder,q,cfg)
  features=blind_features(folder,'val')
  decision=select(features,cfg)
  dump(t,dict(id=k,prediction_sha=sha(folder/'done.json'),selection=decision,features=features,cif_checks=check_rows,t2_replay=diff))
  log('blind choices complete',k,len(check_rows),diff)
 if '--available'in sys.argv:return
 verify('VAL_PRED.sha256')
 rows=[load(dest/(q['id']+'.json'))for q in qs];assert len(rows)==39
 tsv('CIF_T4.tsv',[f for r in rows for f in r['cif_checks']])
 tsv('T2_NATIVE_REPLAY.tsv',[r['t2_replay']for r in rows])
 tsv('routeB_blind_features.tsv',[v for r in rows for v in r['features']])
 dump('routeB_blind_choices.json',[dict(id=r['id'],**r['selection'])for r in rows])
 status('T4 已冻结两路来源与置信选择，检查全原子回读、39 条原生重放与评价脚本')
 lock('BLIND_T4.sha256',['LOCKED_T4.sha256','GATE_PLAN.sha256','VAL_INPUT.sha256','SS_val.sha256','OBS_val.sha256','VAL_PRED.sha256','CIF_T4.tsv','T2_NATIVE_REPLAY.tsv','routeB_blind_features.tsv','routeB_blind_choices.json','freeze_routes.py','eval_t4.py','summary_t4.py',*dest.glob('*.json')])
if __name__=='__main__':main()
