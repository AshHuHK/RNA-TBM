from candidates import *
from collections import defaultdict
MD=Path('mosaic');MD.mkdir(exist_ok=True)
def segment(q,g,a,b):
 return dict(length=b-a,coords_3bead=g[a:b],chain_id=q['chain_id'],seq=q['seq'][a:b],n_c1=int(np.isfinite(g[a:b,2]).all(-1).sum()),eta_theta=q['eta_theta'][a:b])
def scan_stats(P,G,cover,cuts):
 # Each fit uses shared finite beads, with at least 40% of resolved C1' supported by a mapped nucleotide.
 x=P.astype(float);g=G.astype(float)
 v=np.isfinite(x).all(-1)&np.isfinite(g).all(-1)
 x=np.where(v[...,None],x,0.);y=np.where(v[...,None],g,0.)
 def both(z):
  u=z.cumsum(1)
  return np.stack([u[:,cuts-1],u[:,[-1]]-u[:,cuts-1]],0)
 count=both(v.sum(-1)).clip(min=1)
 w=both((cover&v[:,:,2]).astype(int))/both(np.isfinite(g[None,:,2]).all(-1).astype(int)).clip(min=1)
 a=both(x.sum(2));b=both(y.sum(2))
 h=both(x.swapaxes(-1,-2)@y)-a[...,None]*b[...,None,:]/count[...,None,None]
 norm=both((x**2+y**2).sum((-1,-2)))-((a*a+b*b).sum(-1))/count
 vals=np.linalg.svd(h,compute_uv=False)
 score=norm-2*(vals[...,:2].sum(-1)+np.sign(np.linalg.det(h))*vals[...,2])
 return np.where(w>=.4,np.maximum(score,0)/count,np.inf)
def unique_pair(l,r,aid):
 # Each (template,cut) score is the squared fit RMSD times its segment's resolved bead count.
 k=np.arange(l.shape[1])
 a=l.argmin(0);b=r.argmin(0)
 left2=np.where(aid[:,None]!=aid[b],l,np.inf).argmin(0)
 right2=np.where(aid[:,None]!=aid[a],r,np.inf).argmin(0)
 take_left=l[left2,k]+r[b,k]<l[a,k]+r[right2,k]
 j=np.where(take_left,left2,a);h=np.where(take_left,b,right2)
 loss=l[j,k]+r[h,k]
 good=(aid[j]!=aid[h])&np.isfinite(loss)
 assert good.any()
 best=int(np.argmin(np.where(good,loss,np.inf)))
 return best,int(j[best]),int(h[best]),float(loss[best])
def local_search(q,g,cut,jj,maps):
 choices=[];raw=[]
 for a,b in [(0,cut),(cut,len(g))]:
  seg=segment(q,g,a,b);y=g[a:b];valid=np.isfinite(y).all(-1)
  d={}
  for j in jj:
   # Search both segment-specific realignments and restricted global structure maps.
   loc,tm,n0=structural(seg,A[j])
   for mode,m in [('local',loc),('restricted',maps[j]['struct'][a:b])]:
    if (m[valid[:,2]]>=0).mean()<.4:continue
    p,mask=transfer(A[j],m);ok=valid&np.isfinite(p).all(-1)
    if ok.sum()<.95*valid.sum():continue
    R,t,s=M.kabsch_fit(p[ok],y[ok])
    if j not in d or s<d[j][0]:
     d[j]=(s,m.copy(),mode,(p@R+t).astype('f'),mask.copy())
  choices.append(d)
  raw.append(np.array([d[j][0]**2*valid.sum() if j in d else np.inf for j in jj]))
 _,j,h,_=unique_pair(raw[0][:,None],raw[1][:,None],np.array([A[j]['pdb_id']for j in jj]))
 return [(jj[k],choices[t][jj[k]])for t,k in enumerate([j,h])]
def task(i):
 path=MD/(qids[i]+'.json')
 if path.exists():return
 q=Q[i];L=q['length']
 rows,maps=read(i)
 jj=sorted(ranks[i][-2])
 idx=min(jj,key=lambda j:(rows[j]['struct']['rmsd_3bead'],-rows[j]['struct']['tm_c1'],j))
 best=rows[idx]['struct']
 if L<45 or best['rmsd_3bead']<=5:return
 ch=next(c for c in q['all_chains'] if c['chain_id']==best['chain_id'])
 g=ch['coords_3bead']
 vv=np.isfinite(g).all(-1);support=vv[:,2].cumsum()
 mn=max(12,int(np.ceil(.15*L)))
 cuts=np.array([c for c in range(mn,L-mn+1) if 8<=support[c-1]<=support[-1]-8])
 count=vv.sum(1).cumsum()
 sc=[]
 for z in range(0,len(jj),32):
  pr,mask=zip(*(transfer(A[j],maps[j]['struct']) for j in jj[z:z+32]))
  sc.append(scan_stats(np.array(pr),g,np.array(mask),cuts))
 x,y=np.concatenate(sc,axis=1)
 a,b,c,loss=unique_pair(x*count[cuts-1],y*(count[-1]-count[cuts-1]),np.array([A[j]['pdb_id'] for j in jj]))
 cut=int(cuts[a]);screen_tids=[ids[jj[b]],ids[jj[c]]]
 chosen=local_search(q,g,cut,jj,maps)
 parts=[];pred=[];msk=[];n=0;err=0
 for (a,b),(j,(r,m,mode,p,mask)) in zip([(0,cut),(cut,L)],chosen):
  sg=segment(q,g,a,b)
  sg['chain_id']=ch['chain_id']
  ev=M.evaluate_prediction_against_query(p,sg,mask)
  assert abs(ev['rmsd_3bead']-r)<.00012
  n+=ev['n_atoms_eval'];err+=r*r*ev['n_atoms_eval']
  parts.append(dict(start=a,stop=b,tid=ids[j],mode=mode,metrics=ev,map=m.tolist()))
  pred.append(p);msk.append(mask)
 p=np.vstack(pred);mask=np.hstack(msk)
 ev=M.evaluate_prediction_against_query(p,q,mask)
 def seam(y):
  r=np.linalg.norm(y[cut,2]-y[cut-1,2])
  return round(float(r),4)if np.isfinite(r)else None
 res=dict(qid=qids[i],chain=ch['chain_id'],cuts=len(cuts),cut=cut,templates_per_segment=len(jj),screen_tids=screen_tids,screen_rmsd=float(np.sqrt(loss/count[-1])),segments=parts,stitched=ev,weighted_rmsd=float(np.sqrt(err/n)),weighted_tm=sum(z['metrics']['tm_c1']*z['metrics']['n_c1_eval']for z in parts)/sum(z['metrics']['n_c1_eval']for z in parts),weighted_lddt=sum(z['metrics']['lddt_c1']*z['metrics']['n_c1_eval']for z in parts)/sum(z['metrics']['n_c1_eval']for z in parts),seam_c1=seam(p),native_seam_c1=seam(g),single=best,delta=round(best['rmsd_3bead']-ev['rmsd_3bead'],4))
 save(path,res)
 return qids[i],cut,ev['rmsd_3bead'],res['delta'],res['seam_c1']
if __name__=='__main__':
 with mp.get_context('fork').Pool(4)as p:
  for x in p.imap_unordered(task,sorted(range(len(Q)),key=lambda i:-Q[i]['length'])):
   if x:print(x)
 save('mosaic2_oracle.json',{p.stem:json.loads(p.read_text())for p in sorted(MD.glob('*.json'))})
