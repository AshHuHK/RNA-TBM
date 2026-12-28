from classify import *
from compact import VERSION,arrays,fill,serialize
model=load(R/'pairridge.json');tpl_dates=load('meta/tpl_dates.json')
items=Path('work_entries');items.mkdir(exist_ok=True)
def nominate(z,tier,used):
 decision=z['decision']
 js=z['eligible_rows'];rank=0;out=[];ps=set();seq=set()
 for ix in np.argsort(-z['retrieval'],kind='stable'):
  if z['tier'][ix]!=tier:continue
  j=int(js[ix]);p=A[j]['pdb'];u=int(units[j]);rank+=1
  z['retrieval_rank'][ix]=rank
  if z['n_usable'][ix]<2:decision[ix]=2
  elif p in used:decision[ix]=7
  elif p in ps:decision[ix]=3
  elif u in seq:decision[ix]=4
  elif len(out)>=20:decision[ix]=5
  else:
   decision[ix]=6;out.append((int(ix),j));ps.add(p);seq.add(u)
 return out
def rank(q,z,tier,used):
 cand=nominate(z,tier,used)
 if not cand:return []
 rows=[];pred=[]
 for ix,j in cand:
  ms,h,sk,ad=views(q,j,params);ms=np.array(ms,dtype='i2');m=ms[-1]
  assert np.array_equal(m,z['pair_map'][ix])
  f,co=features(q,j,m,h,sk,ad);pred.append(co)
  cos=np.where(m>=0,h['cos'][np.arange(len(m)),m],0.).astype('f')
  rows.append(dict(ms=ms,cos=cos,features=f,ix=ix,j=j,tier=tier))
 for r,med in zip(rows,medoid(pred)):
  f=r['features'];f['medoid_tm']=float(med);r['score']=feature_score(model,f)
 order=sorted(range(len(rows)),key=lambda k:-rows[k]['score'])
 for i,k in enumerate(order):
  row=rows[k];row['tier_rank']=i+1
  if i<(8 if tier==1 else 4):z['decision'][row['ix']]=0
 return rows
def chosen(rows,z):
 return sorted([r for r in rows if z['decision'][r['ix']]==0],key=lambda r:r['tier_rank'])
def one(a):
 k=a['key'];n=a['L']
 with np.load(work/(k+'.npz'),allow_pickle=False)as f:z=dict(f)
 q=prep(a,False,params['alpha']);js=q['js']
 assert np.array_equal(q['reasons'],z['reasons'])and np.array_equal(z['eligible_rows'],js)
 assert np.array_equal(q['z'][js],z['components']) and np.array_equal(retrieve(q,params),z['retrieval'])
 z['decision']=np.ones(len(js),'u1');z['retrieval_rank']=np.zeros(len(js),'i4')
 sr=rank(q,z,1,set());std=chosen(sr,z)
 hr=rank(q,z,2,{A[v['j']]['pdb']for v in std});high=chosen(hr,z)
 rows=sr+hr;selected=std+high
 assert (z['decision']==1).sum()==(z['n_aligned']==0).sum()
 z['nominated_rows']=np.array([r['j']for r in rows],'i4')
 z['nominated_tier']=np.array([r['tier']for r in rows],'u1')
 z['nominated_rank']=np.array([r['tier_rank']for r in rows],'i4')
 z['feature_values']=np.array([[r['features'][key]for key in model['keys']]for r in rows],'f8').reshape(len(rows),15)
 z['scores']=np.array([r['score']for r in rows],'f8')
 z['four_maps']=np.array([r['ms']for r in rows],'i2').reshape(len(rows),4,n)
 z['raw_cos']=np.array([r['cos']for r in rows],'f4').reshape(len(rows),n)
 z['selected_rows']=np.array([r['j']for r in selected],'i4')
 assert len({A[v['j']]['pdb']for v in selected})==len(selected)
 path=Path('npz')/(k+'.npz');ledger=Path('eligibility_ledger')/(k+'.json');evidence=Path('evidence')/(k+'.npz')
 data=arrays(len(selected),n);hits=[]
 for row,v in enumerate(selected):
  j=v['j'];t=A[j];ix=v['ix']
  meta=fill(data,row,a,t,v['ms'],v['cos'],v['score'])
  for key in ['n_match','n_aligned','n_direct','n_usable']:assert z[key][ix]==meta[key]
  assert (int(meta['n_match'])*20<=19*int(meta['n_aligned'])and t['seq']!=a['seq'])==(v['tier']==1)
  hit=dict(row=row,rank=row+1,tier=['','std_le95','high_id'][v['tier']],tier_rank=v['tier_rank'],pool_row=j,template_id=t['template_id'],pdb=t['pdb'],auth_chain=t['auth_chain'],label_chain=t['label_chain'],entity_id=t['entity_id'],model=t['model'],tpl_seq_sha256=t['seq_sha256'],tpl_raw_seq_sha256=t['raw_seq_sha256'],tpl_len=t['length'],release_date=t['release_date'],tpl_date_sources=tpl_dates[t['pdb']]['tpl_date_sources'],source_digest=t['cif_sha256'],retrieval_score=float(z['retrieval'][ix]),retrieval_rank=int(z['retrieval_rank'][ix]),**meta)
  hits.append(hit)
 serialize(path,data)
 legal=np.flatnonzero((z['reasons']&(1|2|4|16|32|64))==0).astype('i4')
 z['retrieval_rows']=z.pop('eligible_rows')
 z['eligible_rows']=legal
 serialize(evidence,z)
 shortlist_rows=z['nominated_rows'].tolist()
 stages=dict(key=k,query_cutoff=a['query_cutoff'],eligible_rows=legal.tolist(),retrieval_rows=js.tolist(),nominations=shortlist_rows,normalization=shortlist_rows,medoid=shortlist_rows,scored=shortlist_rows,top=z['selected_rows'].tolist(),std_le95=[v['j']for v in sr],high_id=[v['j']for v in hr],evidence_relpath=str(evidence),evidence_sha256=digest(evidence),lock_sha256=digest(R/'LOCKED.json'))
 save(ledger,stages)
 rec=a|dict(schema_version=VERSION['schema_version'],query_seq=a['seq'],status='mapped'if hits else'explicit_unmapped',reason=None if hits else('no_eligible_template'if not len(js)else'no_usable_pair'),K=len(hits),n_std=len(std),n_high=len(high),hits=hits,npz_relpath=str(path),npz_sha256=digest(path),size=path.stat().st_size,eligibility_ledger=str(ledger),ledger_sha256=digest(ledger),ledger_size=ledger.stat().st_size,evidence_relpath=str(evidence),evidence_sha256=stages['evidence_sha256'],counts=dict(eligible=len(legal),retrieval=len(js),std=int((z['tier']==1).sum()),high=int((z['tier']==2).sum()),no_alignment=int((z['tier']==0).sum()),nominated_std=len(sr),nominated_high=len(hr)))
 save(items/(k+'.json'),rec)
 return len(std),len(high)
if __name__=='__main__':
 active();family()
 Q=list(load('meta/queries.json').values())
 if sys.argv[1]=='probe':
  paths=sorted(work.glob('*.npz'),key=lambda f:f.stat().st_size)
  for f in paths[::max(1,len(paths)//5)][:6]:
   if f.stat().st_mtime>time.time()-1:continue
   a=next(q for q in Q if q['key']==f.stem);print(a['key'][:4],a['L'],one(a))
 else:
  validate_lock()
  assert load('meta/classify.json')['n']==len(Q)==964
  assert load('meta/classify.json')['code']==digest('classify.py')
  Q.sort(key=lambda q:(-q['L'],q['key']))
  cnt=np.zeros(2,'i8')
  with mp.get_context('fork').Pool(int(sys.argv[1]))as pool:
   for i,x in enumerate(pool.imap_unordered(one,Q,1)):
    cnt+=x
    if i%30==0 or i==len(Q)-1:active();print(now(),i+1,cnt)
