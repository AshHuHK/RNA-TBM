from blindmosaic import *
import time
def locked():
 p='LOCKED_T3_CONFIG.json';d=load(p)
 assert digest(p)==Path('LOCKED.sha256').read_text().split()[0]
 assert d['sha256_payload']==hashlib.sha256(json.dumps(d['payload'],sort_keys=True).encode()).hexdigest()
 for k,v in d['payload']['inputs'].items():
  assert digest(k)==v,k
 return d['payload']
def metadata2(rec):
 s=rec['seq'].replace('N','X')
 assert len(s)==rec['L']and rec['id'].split('_')[0]==rec['pdb']
 return dict(tid=rec['id'],length=len(s),seq=s,pdb_id=rec['pdb'],release_date=rec['release'])
def valassets(meta,p):
 k=meta['tid'];src=geom_inputs(k,meta['seq']);d=T2/'ts14k_val39_2d'/k
 h=P.query(k)
 with np.load(T1/'rinalmo_val39.npz')as z:
  n=list(z['qid']).index(k)
  assert z['seq_sha1'][n]==hashlib.sha1(meta['seq'].encode()).hexdigest()
 q=makeq(meta,h,np.load(d/'p_cww.npy'),np.load(d/'rnafold_bpp.npy'),P.db(),p['alpha'])
 return q,src
def keepdate(meta,scope):
 date=meta['release_date'] if scope=='prior'else '2021-10-01'
 return np.array([a['release_date']<date and a['pdb_id']!=meta['pdb_id']for a in A])
def orderids(js,values):return [js[int(i)]for i in np.argsort(-values,kind='stable')]
def packpred(path,top,scores,mosaic,qid):
 pcs=[];mc=[];fc=[];tags=[]
 for i,row in enumerate(top[:4]):
  select=mosaic if i==0 and mosaic is not None else row
  pcs.append(select['coords']);mc.append(select['mask']);fc.append(select['conf'])
  tags.append(select['tid']if 'tid'in select else ids[select['j']])
 assert np.isfinite(pcs).all()and np.isfinite(fc).all()and len(tags)==4
 np.savez(path,qid=qid,coords_3bead=np.stack(pcs).astype('f'),mapped_mask=np.stack(mc),per_res_confidence=np.stack(fc).astype('f'),tid=tags,rerank_score=np.array(scores[:4]),base_tid=[ids[row['j']]for row in top[:4]],is_mosaic=np.array([mosaic is not None,False,False,False]))
def predict(meta):
 start=time.time();k=meta['tid'];L=meta['length']
 dest=Path('blind')/(k+'.json')
 if dest.exists():return k,'cached'
 p=config['align'];model=config['ridge']
 q,src=valassets(meta,p)
 f=localfold(src,0,L,config);r=f['best'];row=top20[k]
 assert r==row['rank1_sample']and row['release']==meta['release_date']
 z,sim=score1d(q['seq'],q['raw'],valid_range(L))
 values=retrieval(z,sim,q['fam'],L,p['pool'],p['family'])
 details=dict(qid=k,plddt=float(f['pl'][r]),ptm=float(f['pt'][r]),sample=r,gate=f['gate'],blend=f['blend'],pools={})
 full_cache={}
 for scope in ['prior','cut2021']:
  legal=keepdate(meta,scope);v=valid_range(L)&legal
  seq_order=order(values,v)
  rank,known,extra=shortlist(q,f,row[scope],v,seq_order)
  seqonly=unique(seq_order,40)
  assert len(seqonly)==40 and all(v[j]for j in rank+seqonly)
  lookup={}
  for j in dict.fromkeys(rank+seqonly):
   geom_on=j in rank
   m=known.get(j)
   ck=(j,geom_on,m.tobytes()if geom_on and m is not None else None)
   if ck not in full_cache:
    full_cache[ck]=one_template(q,f,j,p,z[j],m,geom_on)
   lookup[j]=full_cache[ck]
  def compact_record(j,o):
   return dict(tid=ids[j],maps=[m.tolist()for m in o['maps']],features=o['features'],pairfeatures=o['pairfeatures'],override=o['override'],pair_agree=o['pair_agree'],geo_agree=o['geo_agree'],nw=float(z[j]),seq_score=float(values[j]),retrieval='seq'if j in rank[::2]else 'fold'if j in rank else 'seq_control')
  block=dict(rows={ids[j]:compact_record(j,vv)for j,vv in lookup.items()},backfill=[ids[j]for j in extra],budget={})
  mc={}
  for b in [20,40]:
   js=rank[:b];base=seqonly[:b]
   allc=[lookup[j]for j in js]
   pure,_,mpure=rate([lookup[j]for j in base],model,f,True)
   pair,_,mpair=rate(allc,model,f,True)
   ridge,combo,md=rate(allc,model,f,False)
   order0=orderids(js,combo)
   pretop=lookup[order0[0]]
   mosaic,sub=try_mosaic(meta,q,src,f,pretop,legal,config,mc)
   record=dict(seq=[ids[j]for j in base],dual=[ids[j]for j in js],pure=orderids(base,pure),pair=orderids(js,pair),ridge=orderids(js,ridge),combo=order0,medoid_dual=md.tolist(),medoid_pair=mpair.tolist(),medoid_pure=mpure.tolist(),pure_scores=pure.tolist(),ridge_scores=ridge.tolist(),pair_scores=pair.tolist(),combo_scores=combo.tolist(),mosaic=mosaic)
   for name in ['pure','pair','ridge','combo']:record[name]=[ids[j]for j in record[name]]
   block['budget'][str(b)]=record
   if b==40:
    folder=Path('t3_best_pure_tbm_preds' if scope=='prior' else 'cut2021_preds')
    packpred(folder/(k+'.npz'),[lookup[j]for j in order0],np.sort(combo)[::-1],sub,k)
  details['pools'][scope]=block
 save(dest.with_suffix('.tmp'),details)
 dest.with_suffix('.tmp').rename(dest)
 return k,'complete',round(time.time()-start,1),int(f['gate'])
def run():
 global config,top20
 config=locked()
 for dd in ('t3_best_pure_tbm_preds','cut2021_preds','blind'):Path(dd).mkdir(exist_ok=True)
 Q=[metadata2(z)for z in load(T2/'input/query.json')]
 top20={k['id']:k for k in load(T2/'protenix3d_fold_search_top20.json')['queries']}
 assert len(Q)==len(top20)==39 and len({q['pdb_id']for q in Q})==35
 assert not {a['pdb_id']for a in A}&{q['pdb_id']for q in Q}
 assert not set(seqs)&{q['seq']for q in Q}
 contours()
 with mp.get_context('fork').Pool(4)as pool:
  for result in pool.imap_unordered(predict,sorted(Q,key=lambda q:-q['length']),1):print(now(),result)
 assert len(list(Path('blind').glob('*.json')))==39
if __name__=='__main__':run()
