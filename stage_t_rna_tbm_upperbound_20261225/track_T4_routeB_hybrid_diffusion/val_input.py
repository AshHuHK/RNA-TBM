"""Convert locked mapping records into the sequence-only input for both arms. No validation labels."""
from common import *
guard()
def convert(qs,sources,mappings):
 # A future T3 mapping bank may be supplied as mappings['t3'][id]={tid,mapping} under a new prospective lock.
 records=[]
 for q in qs:
  templates={}
  for s in sources:
   t=mappings[s][q['id']]
   u={k:t[k]for k in ('tid','mapping')}
   assert all(len(a)==2 for a in u['mapping'])
   templates[s]=u
  records.append(dict(**q,templates=templates))
 return records
def main():
 assert active();verify('LOCKED_T4.sha256')
 cfg=load('LOCKED_T4_CONFIG.json')
 ref=t2/'SHA256SUMS';check(ref,'7fae0d0cc8342695a03506b3842b4e49543a744c9c4c7089ea64dd07f98d04bc')
 allow={k[2:]:h for h,k in [l.split('  ',1)for l in ref.read_text().splitlines()]}
 path='input/query.json';check(t2/path,allow[path])
 qs=load(t2/path);assert len(qs)==39 and len({q['pdb']for q in qs})==35
 D={r['tid']:r for r in load_corpus('train_templates')};maps={'nw':{},'geom':{}}
 assert not {r['pdb_id']for r in D.values()}&{q['pdb']for q in qs}
 receipts={}
 for q in qs:
  k=q['id'];path='fold_search/'+k+'.json';check(t2/path,allow[path])
  r=load(t2/path);p=r['prior']
  assert r['id']==k and p['released_before']==q['release']
  for src,item,field in [('nw',p['nw_top20'][0],'nw_mapping'),('geom',p['top20'][0],'mapping')]:
   t=D[item['tid']];assert item['date']==t['release_date']<q['release']
   maps[src][k]=dict(tid=t['tid'],mapping=item[field])
  receipts[k]=dict(source_manifest=allow[path],native_coords=allow['protenix_v05_preds/'+k+'/coords.npz'])
 inp=convert(qs,cfg['sources'],maps)
 dump('input/val.json',inp);dump('input/val_sources.json',receipts)
 lock('VAL_INPUT.sha256',['val_input.py','LOCKED_T4.sha256','input/val.json','input/val_sources.json'])
 log('locked sources',len(inp),len(cfg['sources']))
if __name__=='__main__':main()
