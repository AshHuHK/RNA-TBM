"""Retrieve from training templates using predicted C1' only. Matched sequence baseline has no 3D input."""
from common import *
guard()
from geom_search import *
from functools import lru_cache
cache=Path('tmp/seq_screen')
out=Path('fold_search')
scopes=['prior','cut2021']
def fragment_rescue(Q,T,A,B):
 # Only if the global seeds give <3 matches in all refinements.
 # Start from 9 distributed 16-residue descriptor windows. Same DP and objective.
 n=len(Q);m=len(T);s=mt.rna_tm_d0(n);soft=max(4.,s)
 i,j=descriptor_seed(A,B)
 if len(i)<3:
  c=min(n,m);i=np.linspace(0,n-1,c).round().astype(int);j=np.linspace(0,m-1,c).round().astype(int)
 w=min(16,len(i));best=None
 for start in np.unique(np.linspace(0,len(i)-w,9).round().astype(int)):
  a=i[start:start+w];b=j[start:start+w];R,t=fit(T[b],Q[a])
  for rnd in range(7):
   d=sq(T[b]@R+t,Q[a]);v=float((1/(1+d/s**2)).sum()/n);u=float((1/(1+d/soft**2)).sum()/n)
   score=.58*v+.42*u
   if best is None or score>best[0]:best=(score,a,b,R,t,v,u)
   x,y=traceback(Q,T@R+t,max(soft,7. if rnd==0 else 4.))
   if len(x)<3:break
   d=sq(T[y]@R+t,Q[x])
   a,b=x,y;R,t=fit(T[b],Q[a],1/(1+d/soft**2)**1.6)
 assert best is not None
 return best
def records():
 verify('INPUT.sha256')
 for f in (tbm/'scripts/tbm_metrics.py',corpus/'train_templates.pkl'):check(f,load('input/source.json')['hashes'][str(f)])
 data=load_corpus('train_templates')
 assert len(data)==7925 and not {q['pdb'] for q in queries()}&{r['pdb_id']for r in data}
 assert all(r['length']==len(r['seq'])and r['c1_cov']>=.5 for r in data)
 return sorted(data,key=lambda r:r['tid'])
def pool(q,D,scope='prior'):
 n=q['L'];date=q['release']
 if scope=='cut2021':date='2021-10-01'
 return [i for i,r in enumerate(D) if r['release_date']<date and n<=2*r['length'] and r['length']<=2*n]
def preindex():
 assert active()
 cache.mkdir(exist_ok=True);check_align()
 D=records()
 # Only sequences, release dates and template coordinates. No prediction needed for this step.
 F=np.zeros((len(D),2,351))
 for i,r in enumerate(D):
  if r['length']<=1460:F[i]=np.stack(screenfeat(r['coords_3bead'][:,2]))
 np.save(cache/'F.npy',F)
 seq=[cseq(r['seq']) for r in D]
 for q in queries():
  assert active()
  sel=pool(q,D);seqs=sorted({seq[i]for i in sel})
  t=time.monotonic();scores={s:nw(q['seq'],s,False)[0] for s in seqs}
  a=np.full(len(D),np.nan);a[sel]=[scores[seq[i]]for i in sel]
  np.save(cache/(q['id']+'.npy'),a)
  log('sequence-only',q['id'],len(sel),len(seqs),time.monotonic()-t)
 lock('INDEX.sha256',['INPUT.sha256','geom_search.py','align.cpp','tmp/affine.so',*cache.glob('*.npy')])
def first_per_sequence(order,seq,limit=20):
 keep=[];seen=set()
 for i in order:
  if seq[i] in seen:continue
  seen.add(seq[i]);keep.append(i)
  if len(keep)==limit:break
 return keep
def window(q,k,n):
 return q['release'] if k=='prior' else '2021-10-01'
def one(q,D,F,seq,profile):
 k=q['id'];n=q['L'];folder=Path('protenix_v05_preds')/k
 p=load(folder/'done.json');rank=p['ranking_j'];assert p['seq_sha256']==q['sequence_sha256']
 with np.load(folder/'coords.npz')as f:
  Q=f['coords_3bead'][rank,:,2].astype('f8')
  assert int(np.argmax(f['ranking_score']))==rank
 assert Q.shape==(n,3)and np.isfinite(Q).all()
 A=distance_features(Q);u,v=screenfeat(Q)
 scores=np.load(cache/(k+'.npy'))
 # Blind screen score, independent of any sequence value.
 err=np.sqrt(np.mean((F[:,0]-u)**2,axis=-1))+.35*np.sqrt(np.mean((F[:,1]-v)**2,axis=-1))
 err+=np.array([.125*abs(np.log(r['length']/n))+.06*(1.-r['c1_cov']) for r in D])
 @lru_cache(None)
 def refine(i):
  mask,T,B=profile(i)
  try:score,x,z,R,t,raw,soft=geom(Q,T,A,B)
  except RuntimeError as e:
   if e.args!=((len(Q),len(T)),):raise
   score,x,z,R,t,raw,soft=fragment_rescue(Q,T,A,B)
   log('local seed rescue',k,D[i]['tid'],len(T),len(x),score)
  return float(score),x,mask[z],R,t,raw,soft
 @lru_cache(None)
 def seqali(i):
  s,m=nw(q['seq'],seq[i]);assert s==scores[i]
  a=np.where(m>=0)[0];b=m[a];assert len(a)>0
  matches=sum(q['seq'][u]==seq[i][v] and q['seq'][u]!='N' for u,v in zip(a,b))
  return a,b,int(matches)
 results={}
 for scope in scopes:
  sel=pool(q,D,scope)
  assert all(np.isfinite(scores[i])for i in sel)
  # No identity, query features, or sequence rank used to shortlist or refine.
  ordered=sorted(sel,key=lambda i:(err[i],D[i]['tid']))
  stop=128 if n<=256 else 96
  while len(first_per_sequence(ordered[:stop],seq))<20 and stop<len(ordered):stop+=64
  short=ordered[:stop];assert len(short)>=20
  gorder=sorted(short,key=lambda i:(-refine(i)[0],D[i]['tid']))
  raw=gorder[:20];unique=first_per_sequence(gorder,seq);assert len(unique)==20
  # NW and novelty statistics are computed after geometric order has been set.
  aorder=sorted(sel,key=lambda i:(-scores[i],D[i]['tid']))
  uniq=first_per_sequence(aorder,seq,limit=len(aorder))
  seqrank={seq[i]:rank+1 for rank,i in enumerate(uniq)}
  rawrank={i:rank+1 for rank,i in enumerate(aorder)}
  screenrank={i:rank+1 for rank,i in enumerate(short)}
  r3={i:rank+1 for rank,i in enumerate(gorder)}
  cand=uniq[:20];assert len(cand)==20
  seq_pdb={D[i]['pdb_id']for i in cand}
  seq_t20={seq[i]for i in cand}
  # If tied scores straddle rank 20 count as possibly retrieved.
  floor=scores[cand[-1]]
  def desc(i):
   r=D[i];a,b,match=seqali(i)
   return dict(tid=r['tid'],chain=r['chain_id'],pdb=r['pdb_id'],date=r['release_date'],L_t=r['length'],
               nw_seq_rank=seqrank[seq[i]],nw_record_rank=rawrank[i],nw_score=float(scores[i]),nw_identity=match/len(a),
               nw_qcov=len(a)/n,nw_seq_outside20=bool(seq[i]not in seq_t20 and scores[i]<floor),nw_pdb_outside20=r['pdb_id']not in seq_pdb,
               nw_mapping=np.stack([a,b],axis=1).tolist())
  def geo(i):
   score,a,b,R,t,rawtm,soft=refine(i)
   assert np.all(np.diff(a)>0)and np.all(np.diff(b)>0) and abs(np.linalg.det(R)-1)<1e-5
   return dict(**desc(i),raw_geom_rank=r3[i],screen_rank=screenrank[i],screen_error=float(err[i]),
               score=score,pred_TM=rawtm,soft_TM=soft,map_coverage=len(a)/n,R=R.tolist(),t=t.tolist(),mapping=np.stack([a,b],axis=1).tolist())
  items=[geo(i)for i in unique];nwitems=[desc(i) for i in cand]
  rawitems=[geo(i)for i in raw]
  filename=out/(k+'_'+scope+'.npz');bundle={}
  for name,best,hits,method in [('geom',unique,items,'mapping'),('same_nw',unique,items,'nw_mapping'),('nw',cand,nwitems,'nw_mapping'),('raw_geom',raw,rawitems,'mapping')]:
   tr=[];masks=[];aln=[]
   for i,r in zip(best,hits):
    c=D[i]['coords_3bead'].astype('f8');mapping=r[method]
    if method=='mapping':c=c@np.array(r['R'])+np.array(r['t'])
    coords,mask=mt.coords_from_alignment(n,c,mapping)
    assert np.isfinite(coords[:,2]).all()
    al=np.full((n,3,3),np.nan,dtype='f4')
    ia,ib=np.asarray(mapping).T;al[ia]=c[ib]
    assert np.allclose(coords[ia,2][np.isfinite(al[ia,2])],al[ia,2][np.isfinite(al[ia,2])],atol=1e-4)
    tr.append(coords);masks.append(mask);aln.append(al)
   bundle[name]=np.stack(tr);bundle[name+'_direct']=np.stack(aln);bundle[name+'_mask']=np.stack(masks)
   bundle[name+'_tid']=np.array([r['tid']for r in hits])
  np.savez(filename,**bundle)
  results[scope]=dict(released_before=window(q,scope,n),records=len(sel),unique_sequences=len(uniq),screened=len(short),coords=str(filename),coords_hash=sha(filename),
         top20=items,top20_without_dedup=rawitems,nw_top20=nwitems)
 return dict(id=k,L=n,rank1_sample=rank,release=q['release'],**results)
def main():
 assert active()
 if '--index'in sys.argv:preindex();return
 verify('INDEX.sha256');verify('PRED3D.sha256')
 D=records();F=np.load(cache/'F.npy');seq=[cseq(r['seq'])for r in D]
 @lru_cache(2400)
 def profile(i):
  t=D[i]['coords_3bead'][:,2].astype('f8');mask=np.where(np.isfinite(t).all(-1))[0]
  return mask,t[mask],distance_features(t[mask])
 rows=[]
 for count,q in enumerate(sorted(queries(),key=lambda v:v['L'])):
  assert active()
  key=q['id'];dest=out/(key+'.json')
  if not dest.exists():
   status(f"T2-C 已锁定 195 个候选，正在执行盲几何检索和 NW 对照 {count}/39，{key}")
   t=time.monotonic()
   r=one(q,D,F,seq,profile);dump(dest,r);log('finished',key,q['L'],r['prior']['records'],r['prior']['screened'],time.monotonic()-t)
  r=load(dest)
  for scope in scopes:check(r[scope]['coords'],r[scope]['coords_hash'])
  rows.append(r)
 assert len(rows)==39
 mainfile='protenix3d_fold_search_top20.json'
 dump(mainfile,dict(method='28 contour landmarks, Kabsch and affine monotone DP, coordinates only. Primary top20 unique template sequences, raw top20 also retained.',mapping='0-based [query,template]. Pred-frame C1 = template C1 @ R + t. top20 order matches geom, same_nw; nw_top20 matches nw, top20_without_dedup matches raw_geom. *_direct is unfilled. *_mask indicates any transferred bead.',inputs_sha256=sha('PRED3D.sha256'),index_sha256=sha('INDEX.sha256'),queries=rows))
 lock('RETRIEVAL.sha256',['INDEX.sha256','PRED3D.sha256','search.py','geom_search.py','align.cpp',mainfile,*[p for p in out.glob('*') if p.is_file()]])
 status('T2-C 全部检索结果和几何映射已锁定，正在核验跨模态结果')
if __name__=='__main__':main()
