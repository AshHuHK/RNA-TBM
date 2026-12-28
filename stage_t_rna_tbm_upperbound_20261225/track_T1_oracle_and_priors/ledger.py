from retrieval import *
import csv
mo=json.loads(Path('mosaic2_oracle.json').read_text())
def join(q,m):
 gt=next(c['coords_3bead'] for c in q['all_chains'] if c['chain_id']==m['chain'])
 p=[];mask=[];n=[]
 for z in m['segments']:
  y=gt[z['start']:z['stop']]
  x,b=transfer(A[ids.index(z['tid'])],np.array(z['map']))
  ok=np.isfinite(x).all(-1)&np.isfinite(y).all(-1)
  R,t,_=M.kabsch_fit(x[ok],y[ok])
  p.append((x@R+t).astype('f'));n.append(ok.sum());mask.append(b)
 mask=np.hstack(mask)
 ev=M.evaluate_prediction_against_query(np.vstack(p),q,mask)
 assert ev==m['stitched']
 d=p[1][0,2]-p[0][-1,2]
 c=m['cut']
 l=np.linalg.norm(gt[c,2]-gt[c-1,2])
 v=d*(l/np.linalg.norm(d)-1)
 p[0]-=v*n[1]/sum(n);p[1]+=v*n[0]/sum(n)
 assert abs(np.linalg.norm(p[1][0,2]-p[0][-1,2])-l)<1e-4
 return M.evaluate_prediction_against_query(np.vstack(p),q,mask)
def one(i):
 q=Q[i];k=q['tid'];L=q['length'];r,m=read(i);sr,gr,osr,ogr,full,prev=ranks[i]
 assert all(old[j] for j in prev)
 v=q['v961_ref'];j0=ids.index(v['v961_tpl'])
 assert j0 in full and r[j0]['verified']
 def best(s,mode='struct',tm=False):
  def key(j):
   a=r[j][mode]
   return (-a['tm_c1'],a['rmsd_3bead'],j) if tm else (a['rmsd_3bead'],-a['tm_c1'],j)
  return min(s,key=key)
 j=best(full);t=best(full,tm=True);b=best(sr[:96],'nw')
 pick=dict(nw_on_v961_tpl=(j0,'nw'),L1_rank1=(sr[0],'nw'),L1_best4=(best(sr[:4],'nw'),'nw'),L1_best96=(b,'nw'),L2=(j,'nw'),L3=(j,'struct'),dated_L3=(best(prev),'struct'),nested_L3=(best(prev|full),'struct'),geo250_L3=(best(gr[:250]),'struct'),geo100_L3=(best(gr[:100]),'struct'),seq96_L3=(best(sr[:96]),'struct'),seq96_NWwinner_3D=(b,'struct'),pool_NW=(best(full,'nw'),'nw'),TMwinner_NW=(t,'nw'),TMwinner_3D=(t,'struct'),dated_TMwinner=(best(prev,tm=True),'struct'))
 # Independent exact replay for every unique pick; reject deviations over the evaluator rounding unit.
 replay={};maxerr=0.
 out={}
 for name,(z,mode)in pick.items():
  if (z,mode)not in replay:
   p,mask=transfer(A[z],m[z][mode]);ex=M.evaluate_prediction_against_query(p,q,mask)
   d=r[z][mode];check(d,ex)
   maxerr=max(maxerr,max(abs(ex[a]-d[a]) for a in metrics))
   replay[(z,mode)]=ex
  out[name]={'tid':ids[z],**replay[(z,mode)]}
 eligible=L>=45 and out['L3']['rmsd_3bead']>5
 assert eligible==(k in mo)
 if eligible:
  tag='+'.join(s['tid']for s in mo[k]['segments'])
  out['L4']=dict(tid=tag,**mo[k]['stitched'])
  out['L4_join']=dict(tid=tag,**join(q,mo[k]))
 else:out['L4']=out['L4_join']=out['L3']
 def rms(a):return out[a]['rmsd_3bead']
 diff=dict(rerank=('L1_rank1','L1_best96'),signed_switch=('L1_best96','L2'),same_template_register=('L2','L3'),within96_realign_and_reselect=('L1_best96','seq96_L3'),recall_at_3D=('seq96_L3','L3'),recall_at_NW=('L1_best96','pool_NW'),mosaic=('L3','L4'),mosaic_join=('L3','L4_join'),date=('dated_L3','L3'),nested_date=('dated_L3','nested_L3'),geometry_extra=('geo250_L3','L3'))
 gaps={c:round(rms(a)-rms(b),4)for c,(a,b)in diff.items()}
 assert abs(sum(gaps[x]for x in ['rerank','within96_realign_and_reselect','recall_at_3D','mosaic'])-rms('L1_rank1')+rms('L4'))<.0003
 assert all(gaps[x]>=0 for x in ['rerank','recall_at_3D','recall_at_NW','nested_date','geometry_extra'])
 C=q['coords_3bead'][:,2];xc=C[np.isfinite(C).all(-1)]
 return dict(qid=k,length=L,n_gt_c1=q['n_c1'],chains=len(q['all_chains']),end_to_end_c1=round(float(np.linalg.norm(xc[0]-xc[-1])),4),n_bp_cww=len(q['bp_cww']),n_full=len(full),n_date=len(prev),n_union=len(r),n_replay=len(replay),max_metric_delta=maxerr,v961_rmsd=v['v961_rmsd'],v961_ident=v['v961_ident'],v961_coverage=v['v961_cov'],nw_v961_seq_id=r[j0]['seq_id'],nw_minus_v961=round(rms('nw_on_v961_tpl')-v['v961_rmsd'],4),seq_rank=r[j]['seq_rank'],geo_rank=r[j]['geo_rank'],seq_id=r[j]['seq_id'],dp_tm=r[j]['dp_tm'],mosaic_eligible=eligible,cut=mo[k]['cut']if eligible else None,raw_seam=mo[k]['seam_c1']if eligible else None,native_seam=mo[k]['native_seam_c1']if eligible else None,layers=out,gaps=gaps)
def flat(r):
 return {**{k:v for k,v in r.items()if k not in ('layers','gaps')},**r['gaps'],**{k+'_'+f:z for k,d in r['layers'].items()for f,z in d.items()if f in metrics+['tid','chain_id','n_c1_eval']}}
def main():
 with mp.get_context('fork').Pool(4)as p:a=p.map(one,range(len(Q)),1)
 rows=[flat(r)for r in a]
 with open('oracle_4layer_39.tsv','w') as f:
  w=csv.DictWriter(f,delimiter='\t',fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 summ={k:ledger([r['layers'][k]for r in a])for k in a[0]['layers']}
 for k,d in summ.items():print(k,*[(x['mean'],x['median'])for x in d.values()])
 D=ledger([r['gaps']for r in a],a[0]['gaps'].keys())
 for k in D:
  v=np.array([r['gaps'][k]for r in a])
  D[k].update(positive=int((v>0).sum()),negative=int((v<0).sum()),abs_ge2=int((abs(v)>=2).sum()))
 counts={key:sum(r[key]for r in a)for key in ['n_full','n_date','n_union','n_replay','mosaic_eligible']}
 sanity=ledger(a,['v961_rmsd','nw_minus_v961'])
 sanity.update(mean_abs_delta=float(np.mean([abs(r['nw_minus_v961'])for r in a])),corr=float(np.corrcoef([r['v961_rmsd']for r in a],[r['layers']['nw_on_v961_tpl']['rmsd_3bead']for r in a])[0,1]),max_replay_delta=max(r['max_metric_delta']for r in a))
 print(counts,sanity)
 sel=[r for r in a if r['mosaic_eligible']]
 ms={k:ledger([r['layers'][k] for r in sel])for k in ('L3','L4','L4_join')}
 ms['local']=ledger(list(mo.values()),['weighted_rmsd','weighted_tm','weighted_lddt','seam_c1','native_seam_c1'])
 save('oracle_4layer_summary.json',dict(n=39,train=7925,dated=4966,definition='min transferred 3-bead RMSD across shared all-chain evaluator, then max TM, then ascending corpus index. TMwinner reverses first two keys. L4 reuses L3 on 23 ineligible cases. Full and dated are separate shortlists. Nested adds dated to full. Scores are diagnostic finite-search oracles.',counts=counts,sanity=sanity,layers=summ,gaps=D,mosaic_subset=ms,queries=a))
if __name__=='__main__':main()
