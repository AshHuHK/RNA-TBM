"""Producer-side replay using archived direct observations and every pre-truncation mapping."""
from mcommon import *
import io,multiprocessing as mp
active()
man=load('m2_manifest.json');RR=Path('reranker_refit')
for p,h in man['artifact_sha256'].items():assert digest(p)==h,p
tab=load('meta/input_pool.json');reg={v['row']:v for v in load('pool/registry.json')}
dates=load('meta/tpl_dates.json')
d=load('meta/deny.json');deny=set(d['GLOBAL_RNA_DENY'])
assert deny==set.union(*(set(s)for s in d['components'].values()))
assert set.union(*(set(s)for s in d['targets'].values()))<=deny
for r in tab:
 ds=dates[r['pdb']]
 assert r['release_date']==max(x for x in ds['tpl_date_sources'].values()if x)
 assert r['raw_seq_sha256']==sha(r['raw_seq'])and r['seq_sha256']==sha(r['seq'])
pdev=load(RR/'dev_queries.json');gr=load(RR/'grid_candidates.json');ft=load(RR/'fit_candidates.json')
devp={a['pdb']for a in pdev}
assert len(devp)==len(pdev)==len(ft)==len(gr)==60 and not devp&deny
for a,g,t in zip(pdev,gr,ft):
 assert a['template_id']==g['query']==t['query']
 assert a['query_date']==min(d for d in dates[a['pdb']]['tpl_date_sources'].values()if d)
 for li in g['lists']+[t['candidates']]:
  assert not {u['pdb']for u in li}&(devp|deny)
  for h in li:
   r=tab[h['row']];assert r['pdb']==h['pdb']and h['template_id']==r['template_id']and r['release_date']==h['release_date']<=a['query_cutoff']
model=load(RR/'pairridge.json');grid=load(RR/'grid.json')['choice']
coords=np.load('pool/observed.npy',allow_pickle=False,mmap_mode='r')
H,_,_=ri_load()
P=np.array([r['pdb']for r in tab]);L=np.array([r['length']for r in tab]);days=np.array([r['release_date']for r in tab])
bad=np.array([p in deny for p in P])
alph=np.array([bool(set(r['raw_seq'].upper())-set('ACGUTNX')) for r in tab])
seqid=np.array([r['seq_sha256']for r in tab])
missing=np.array([i in reg and reg[i]['reject'] is not None for i in range(len(tab))])
AA=np.zeros((len(P),738),'u1');C1=np.zeros_like(AA,bool)
def enc(s):return np.array(['-ACGUN'.index(c)for c in s],'u1')
for j,t in reg.items():
 if t['reject']:continue
 AA[j,:L[j]]=enc(tab[j]['seq'])
 C1[j,:L[j]]=np.isfinite(coords[t['offset']:t['offset']+L[j],2,0])
assert set(reg)==set(np.flatnonzero(~bad & ~alph & (days<='2021-09-30') & (L<=738)))
def readnp(path,pin):
 b=Path(path).read_bytes();assert hashlib.sha256(b).hexdigest()==pin
 with np.load(io.BytesIO(b),allow_pickle=False)as f:
  z=dict(f)
 for v in z.values():assert np.isfinite(v).all()
 return z
def audit(q):
 key=q['key'];n=q['L'];s=q['seq'];p=q['target_pdb'];cut=q['query_cutoff'];seq=enc(s)
 assert q['query_date']==min(q['query_date_sources'].values())and cut==min('2021-09-30',str(dt.date.fromisoformat(q['query_date'])-dt.timedelta(days=60)))
 assert digest(q['eligibility_ledger'])==q['ledger_sha256']
 y=load(q['eligibility_ledger']);z=readnp(q['evidence_relpath'],q['evidence_sha256'])
 assert y['key']==key and y['query_cutoff']==cut and y['evidence_sha256']==q['evidence_sha256'] and y['lock_sha256']==man['refit_lock_sha256']
 reasons=bad+2*(days>'2021-09-30')+4*(L>738)+8*alph+16*(P==p)+32*(days>cut)+64*((2*L<n)|(L>2*n))+128*missing
 assert np.array_equal(reasons,z['reasons'])
 js=np.flatnonzero(reasons==0)
 legal=np.flatnonzero((reasons&119)==0)
 for name,g in [('eligible_rows',legal),('retrieval_rows',js)]:
  assert g.tolist()==y[name] and np.array_equal(g,z[name])
 m=z['pair_map'];ii=js[:,None];ok=m>=0
 assert m.shape==(len(js),n)and (m>=-1).all()and (m<L[ii]).all()
 assert not ((np.maximum.accumulate(m,axis=1)[:,:-1]>=m[:,1:])&ok[:,1:]).any()
 aa=AA[ii,m];direct=C1[ii,m]&ok
 na=ok.sum(1);nm=((aa==seq)&(aa<5)&ok).sum(1)
 tier=np.where(na==0,0,np.where((nm*20>na*19)|(seqid[js]==q['seq_sha256']),2,1))
 for k,v in [('tier',tier),('n_match',nm),('n_aligned',na),('n_direct',direct.sum(1)),('n_usable',(direct&(aa!=5)&(seq!=5)).sum(1))]:
  assert np.array_equal(v,z[k]),(key,k)
 nw,sim,fam=z['components'].T
 rr=nw+grid['pool']*(sim-.5)+grid['family']*fam-.06*np.abs(np.log(L[js]/n))
 assert np.allclose(rr,z['retrieval'],atol=1e-12,rtol=0)
 fs=z['feature_values'];scores=(fs/np.array(model['std']))@np.array(model['coef'])
 assert np.allclose(scores,z['scores'],atol=1e-12,rtol=0)
 assert y['scored']==y['medoid']==y['normalization']==y['nominations']==z['nominated_rows'].tolist()
 did=np.ones(len(js),int);used=set();ranks=np.zeros(len(js),int)
 total=[];selected=[]
 for kind,label,cap in [(1,'std_le95',8),(2,'high_id',4)]:
  cand=[];ps=set();ss=set();rank=0
  for i in sorted(np.flatnonzero(tier==kind),key=lambda i:(-rr[i],js[i])):
   j=int(js[i]);tt=tab[j];r=tt['pdb'];hash0=tt['seq_sha256'];rank+=1;ranks[i]=rank
   if z['n_usable'][i]<2:did[i]=2
   elif r in used:did[i]=7
   elif r in ps:did[i]=3
   elif hash0 in ss:did[i]=4
   elif len(cand)==20:did[i]=5
   else:cand.append(j);ps.add(r);ss.add(hash0);did[i]=6
  assert cand==y[label]
  off=len(total);total+=cand
  top=sorted(range(len(cand)),key=lambda i:-z['scores'][off+i])
  for k,i in enumerate(top):
   assert z['nominated_tier'][off+i]==kind and z['nominated_rank'][off+i]==k+1
   if k<cap:
    j=cand[i];selected.append(j);used.add(tab[j]['pdb']);did[np.searchsorted(js,j)]=0
 assert total==y['nominations']and selected==y['top']==z['selected_rows'].tolist()==[h['pool_row']for h in q['hits']]
 assert np.array_equal(did,z['decision'])and np.array_equal(ranks,z['retrieval_rank'])
 assert np.array_equal(z['four_maps'][:,3],m[np.searchsorted(js,total)])
 arr=readnp(q['npz_relpath'],q['npz_sha256'])
 cnt=Counter(keys=1,eligible=len(legal),retrieval=len(js),nominated=len(total),selected=len(selected))
 B=arr['frame_source'];cnt.update({'frame_'+str(k):int((B==k).sum())for k in range(4)})
 known_mask=(seq<5)

 for ri,j in enumerate(selected):
  h=q['hits'][ri];t=reg[j];r=tab[j];u=total.index(j);it=int(np.searchsorted(js,j));mp0=m[it]
  assert h['source_digest']==t['cif_sha256'] and h['tpl_seq_sha256']==r['seq_sha256']
  assert h['pdb']==r['pdb'] and h['release_date']==r['release_date']<=cut
  assert h['tpl_date_sources']==dates[h['pdb']]['tpl_date_sources']
  assert all(h[b]==t[b]for b in ['entity_id','auth_chain','label_chain','model'])
  assert np.array_equal(arr['template_index'][ri],mp0)
  assert np.array_equal(arr['template_aatype'][ri],np.where(ok[it],aa[it],0))
  xx=coords[t['offset']+mp0];xx[mp0<0]=np.nan
  assert np.array_equal(arr['atom_mask'][ri],np.isfinite(xx[:,:4]).all(-1))
  assert np.array_equal(arr['coords'][ri],np.nan_to_num(xx[:,:4]))
  o=xx[:,1].astype('d');v=xx[:,2]-o
  src=np.zeros(n,'u1');ref=np.zeros_like(o)
  for ix,k0 in [(5,3),(4,2),(0,1)]:
   has=np.isfinite(xx[:,ix,0]);src[has]=k0;ref[has]=xx[has,ix]
  ref-=o
  norm=np.linalg.norm(ref,axis=1);e1=ref/np.maximum(norm[:,None],1.e-6)
  e3=np.cross(e1,v);height=np.linalg.norm(e3,axis=1);e3=e3/np.maximum(height[:,None],1.e-6)
  e2=np.cross(e3,e1);valid=(norm>1.e-6)&(height>1.e-6)&(src>0)
  assert np.array_equal(np.where(valid,src,0),B[ri])
  assert np.array_equal(arr['frame_mask'][ri],valid)
  assert np.array_equal(arr['frame_origin'][ri],np.where(valid[:,None],o,0.))
  assert np.allclose(arr['frame_axes'][ri],np.where(valid[:,None,None],np.stack((e1,e2,e3),axis=1),0.),atol=2.e-6,rtol=0.)
  votes=((z['four_maps'][u]==mp0)&(mp0>=0)).sum(0)
  avg=np.convolve(votes,np.ones(5),mode='same')/(4*np.convolve(np.ones(n),np.ones(5),mode='same'))
  assert np.allclose(avg,arr['map_support'][ri],rtol=0.,atol=1.e-7)
  # Independent aligned dot products against stored per-nt features.
  hq=H[uid[s]].astype('d');ht=H[t['seq_index']][mp0].astype('d')
  co=(hq*ht).sum(1)/np.maximum(np.linalg.norm(hq,axis=1)*np.linalg.norm(ht,axis=1),1.e-10)
  raw=np.where(mp0>=0,co,0.)
  assert np.allclose(raw,z['raw_cos'][u],atol=3.e-6,rtol=0.)
  cc=np.where(mp0>=0,((co+1)/2).clip(0.,1.),0.)
  ac=np.where(direct[it]&known_mask&(aa[it]<5),cc*avg,0.)
  assert np.allclose(cc,arr['cos_conf'][ri],atol=2.e-6,rtol=0.)and np.allclose(ac,arr['align_conf'][ri],atol=2.e-6,rtol=0.)
  assert h['t3_score']==z['scores'][u]and h['retrieval_score']==rr[it]
  assert h['n_direct']==direct[it].sum()and h['n_aligned']==na[it]and h['n_match']==nm[it]
  cnt.update(dict(pos=n,aligned=int(na[it]),direct=int(direct[it].sum()),usable=int((ac>0).sum()),missing_P=int((ok[it]&~arr['atom_mask'][ri,:,0]).sum()),unknown_query=int((~known_mask).sum()),unknown_template=int((arr['template_aatype'][ri]==5).sum()),short_pairs=int(na[it]<5),same_seq=int(t['seq_index']==uid[s])))
 return cnt
if __name__=='__main__':
 counts=Counter();active()
 with mp.get_context('fork').Pool(4)as pool:
  for i,x in enumerate(pool.imap_unordered(audit,man['entries'],1)):
   counts.update(x)
   if i%100==0:print(now(),i+1,counts['selected'])
 assert counts['keys']==964 and counts['selected']==8801 and counts['retrieval']==1503912
 out=dict(manifest_sha256=digest('m2_manifest.json'),totals=dict(counts),check='Full producer replay. All eligibility, pair maps, identity tiers, retrieval and rerank math, selected direct coordinates, all frame sources, window agreement and per-position embeddings. CIF registration from hashed observation archive. Independent audit by Step 2 pending.')
 save('BUILD_QC.json',out)
 print(now(),counts)
