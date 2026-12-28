from core3 import *
import align3
align3.pooled=pre2021_pool
from predict import *
from rescue import fragment_rescue
import time
# Recreate the T2 coordinate-only screen, with only pre-cutoff train templates present.
def search20(f,v):
 n=len(f['x']);u,w=screenfeat(f['x']);F=contours()
 err=np.sqrt(((F[:,0]-u)**2).mean(axis=1))+.35*np.sqrt(((F[:,1]-w)**2).mean(axis=1))
 err+=np.array([.125*abs(np.log(len(a['seq'])/n))+.06*(1.-a['c1_cov'])for a in A])
 cand=sorted(np.flatnonzero(v),key=lambda j:(err[j],ids[j]))
 stop=128 if n<=256 else 96
 while len(set(units[cand[:stop]]))<20 and stop<len(cand):stop+=64
 out=[];fallback=0
 for j in cand[:stop]:
  x=A[j]['coords_3bead'][:,2]
  Y=np.flatnonzero(np.isfinite(x).all(1));y=x[Y].astype('d')
  B=distance_features(y)
  try:score,i,b,R,t,raw,soft=geom(f['x'],y,f['descr'],B)
  except RuntimeError:
   score,i,b,R,t,raw,soft=fragment_rescue(f['x'],y,f['descr'],B);fallback+=1
  out.append(dict(tid=ids[j],score=float(score),pred_tm=float(raw),soft_tm=float(soft),mapping=np.stack([i,Y[b]],1).tolist()))
 seen=set();final=[]
 for item in sorted(out,key=lambda t:(-t['score'],t['tid'])):
  u=units[idx[item['tid']]]
  if u in seen:continue
  seen.add(u);final.append(item)
  if len(final)==20:break
 assert len(final)==20
 return dict(top20=final,n_screened=len(out),rescue=fallback)
def record(r,db):
 k=r['id'];n=r['L']
 if (Path('blind')/(k+'.json')).exists():return
 assert not Path('BLIND_POST22.sha256').exists()
 meta=metadata2(r)
 d=Path('features');h=np.load(d/(k+'_ri.npy'));z=np.load(d/(k+'.npz'))
 assert h.shape==(n,1280) and np.isfinite(h).all()
 p=config['align'];model=config['ridge']
 q=makeq(meta,h,z['ts'],z['vienna'],db,p['alpha'])
 src=geom_inputs(k,meta['seq']);f=localfold(src,0,n,config)
 v=valid_range(n)
 a,sim=score1d(q['seq'],q['raw'],v)
 vals=retrieval(a,sim,q['fam'],n,p['pool'],p['family'])
 seq_order=order(vals,v)
 raw=search20(f,v)
 rank,known,extra=shortlist(q,f,raw,v,seq_order)
 seqonly=unique(seq_order,40)
 assert len(seqonly)==40 and all(v[j]for j in rank+seqonly)
 lookup={}
 for j in dict.fromkeys(rank+seqonly):
  lookup[j]=one_template(q,f,j,p,a[j],known.get(j),j in rank)
 def compact(j,o):
  return dict(tid=ids[j],maps=[m.tolist()for m in o['maps']],features=o['features'],pairfeatures=o['pairfeatures'],override=o['override'],pair_agree=o['pair_agree'],geo_agree=o['geo_agree'],nw=float(a[j]),seq_score=float(vals[j]),retrieval='seq'if j in rank[::2]else 'fold'if j in rank else 'seq_control')
 block=dict(rows={ids[j]:compact(j,o)for j,o in lookup.items()},backfill=[ids[j]for j in extra],budget={},search=raw)
 for b in [20,40]:
  js=rank[:b];base=seqonly[:b]
  allc=[lookup[j] for j in js]
  pure,_,mpure=rate([lookup[j]for j in base],model,f,True)
  pair,_,mpair=rate(allc,model,f,True)
  ridge,combo,md=rate(allc,model,f,False)
  order0=orderids(js,combo)
  br=dict(seq=[ids[j]for j in base],dual=[ids[j]for j in js],pure=orderids(base,pure),pair=orderids(js,pair),ridge=orderids(js,ridge),combo=order0,medoid_dual=md.tolist(),medoid_pair=mpair.tolist(),medoid_pure=mpure.tolist(),pure_scores=pure.tolist(),ridge_scores=ridge.tolist(),pair_scores=pair.tolist(),combo_scores=combo.tolist())
  for name in ['pure','pair','ridge','combo']:br[name]=[ids[j]for j in br[name]]
  block['budget'][str(b)]=br
  folder=Path('t5_best_pure_tbm_preds' if b==20 else 't5_budget40_preds')
  packpred(folder/(k+'.npz'),[lookup[j]for j in order0],np.sort(combo)[::-1],None,k)
 i=f['best']
 save(Path('blind')/(k+'.json'),dict(qid=k,plddt=float(f['pl'][i]),ptm=float(f['pt'][i]),sample=i,gate=f['gate'],blend=f['blend'],route='Protenix'if f['gate']else 'Reranker',pool=block))
 print(now(),k,len(lookup),int(f['gate']),len(extra),flush=True)
def main():
 assert not Path('BLIND_POST22.sha256').exists()
 for folder in ['t5_best_pure_tbm_preds','t5_budget40_preds','blind']:Path(folder).mkdir(exist_ok=True)
 db=load('rf5_pp.json')
 assert config['ridge']==load(T3/'ridge.json') and len(db['queries'])==47
 done=set()
 while len(done)<47:
  for r in Q:
   k=r['id']
   if k in done:continue
   if (Path('protenix_v05_post22_preds')/k/'done.json').is_file():
    assert load(Path(os.environ['CH'])/'state.json')['next_section']==161
    record(r,db);done.add(k)
  if len(done)<47:time.sleep(3)
if __name__=='__main__':main()
