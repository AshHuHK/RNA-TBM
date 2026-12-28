from predict import *
import subprocess
def activate():
 assert os.environ.get('T3_MODE')=='evaluation'
 subprocess.run(['sha256sum','-c','--quiet','BLIND.sha256'],check=True)
 config=locked()
 Q=pickle.loads((CP/'val_queries_39.pkl').read_bytes())
 assert len(Q)==39 and len({q['pdb_id']for q in Q})==35
 assert all(q['seq']==metadata2(x)['seq'] for q in Q for x in load(T2/'input/query.json')if x['id']==q['tid'])
 return config,Q
def quick(p,q,m):
 a=p.reshape(-1,3);best=float('inf')
 for c in q['all_chains']:
  b=c['coords_3bead'].reshape(-1,3);ok=np.isfinite(a).all(1)&np.isfinite(b).all(1)
  if ok.sum()<3:continue
  r=round(M.kabsch_rmsd(a[ok],b[ok]),4)
  if r<best:best=r;sel=c
 assert np.isfinite(best)
 g=sel['coords_3bead'];v=np.isfinite(p).all(-1)&np.isfinite(g).all(-1)&m[:,None]
 rm=round(M.kabsch_rmsd(p[v],g[v]),4)if v.sum()>=3 else None
 x=p[:,2];y=g[:,2];u=np.isfinite(y).all(1);i=u&np.isfinite(x).all(1)
 tm=calc_tm(x[i],y[i],int(u.sum()))
 ld=M.lddt_c1(x,y)
 return dict(chain_id=sel['chain_id'],rmsd_3bead=best,rmsd_mapped_3bead=rm,tm_c1=round(float(tm),4),lddt_c1=round(ld,4),coverage=round(float(m.mean()),4))
def check(a,b):
 for k,v in a.items():
  if k=='chain_id'or v is None:assert b[k]==v,(a,b,k)
  else:assert abs(b[k]-v)<.00011,(a,b,k)
def build(mo,compact):
 left,m=coords(idx[mo['left']],np.array(mo['left_map']),compact)
 right,n=coords(idx[mo['right']],np.array(mo['right_map']),compact)
 R=np.array(mo['R']);t=np.array(mo['t'])
 return np.vstack([left,right@R+t]).astype('f'),np.r_[m,n]
def entry(fn,q,verify=False):
 out={}
 for key,compact in [('compact',True),('original',False)]:
  c,m=fn(compact)
  a=quick(c,q,m)
  if verify:
   b=M.evaluate_prediction_against_query(c,q,m)
   check(a,b);a={n:b[n]for n in a}
  out[key]=a
 return out
names=['A_NW','A_RiNALMo','A_RfamSoftPP','A_PairC2F','A_DualGeom']
def score_one(q):
 k=q['tid'];z=load('blind/'+k+'.json')
 dest=Path('evaluation')/(k+'.json')
 if dest.exists():return k,'cached'
 cache={};calls=0
 def ev(t,m,verify=False):
  nonlocal calls
  key=(t,tuple(m))
  if key not in cache or verify:
   cache[key]=entry(lambda c:coords(idx[t],np.array(m),c),q,verify);calls+=int(verify)
  return cache[key]
 scores={}
 for scope,block in z['pools'].items():
  bd=block['budget']['40'];top=set(bd['combo'][:4])
  res={}
  for t,a in block['rows'].items():
   res[t]=[ev(t,m,t in top and i==4)for i,m in enumerate(a['maps'])]
  mo={}
  for b,bb in block['budget'].items():
   if bb['mosaic']['accepted']:
    mo[b]=entry(lambda c:build(bb['mosaic'],c),q,True);calls+=1
  scores[scope]=dict(templates=res,mosaic=mo)
 # Strictly diagnostic evaluation of the T1 L3 winner, never available to prediction.
 h=oracle[k];t=h['layers']['L3']['tid'];j=idx[t];p=config['align']
 sq,src=valassets(metadata(q),p)
 f=localfold(src,0,len(q['seq']),config)
 o=one_template(sq,f,j,p,nw(q['seq'],A[j]['seq'])[0])
 tests={name:ev(t,m,True)for name,m in zip(names,o['maps'])}
 fixed=dict(tid=t,T1_NW=h['layers']['L2'],T1_3D=h['layers']['L3'],conditions=tests)
 save(dest,dict(qid=k,length=q['length'],pdb=q['pdb_id'],v961=q['v961_ref'],replayed=calls*2,unique_maps=len(cache),scores=scores,fixed=fixed))
 return k,len(cache),calls*2
if __name__=='__main__':
 config,Q=activate()
 Path('evaluation').mkdir(exist_ok=True)
 oracle={q['qid']:q for q in load(T1/'oracle_4layer_summary.json')['queries']}
 with mp.get_context('fork').Pool(4)as pool:
  for x in pool.imap_unordered(score_one,sorted(Q,key=lambda q:-q['length']),1):print(now(),x)
