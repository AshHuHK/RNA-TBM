from ledger import *
import mosaic
from pathlib import Path
# Same shortlists, remove any train template strictly later than the individual query, no backfill.
mosaic.MD=Path("chronological_mosaic")
mosaic.MD.mkdir(exist_ok=True)
def keep(i,j):return A[j]['release_date']<=Q[i]['release_date']
mosaic.ranks=[(*v[:4],{j for j in v[4] if keep(i,j)},v[5])for i,v in enumerate(ranks)]
R=json.loads(Path('oracle_4layer_summary.json').read_text())['queries']
def replay(i):
 r=R[i];k=qids[i];s=mosaic.ranks[i][-2];xs=ranks[i][-2]-s
 assert ids.index(r['layers']['L3']['tid'])in s
 rows,m=read(i)
 same=[j for j in ranks[i][0][:96]if j in s]
 j=best_for(same,{j:v['nw']for j,v in rows.items()})
 h=min(s,key=lambda j:(-rows[j]['struct']['tm_c1'],rows[j]['struct']['rmsd_3bead'],j))
 L1=dict(tid=ids[j],**measure(Q[i],A[j],m[j]['nw'],True))
 TM=dict(tid=ids[h],**measure(Q[i],A[h],m[h]['struct'],True))
 L3=r['layers']['L3'];L4=L3;join_ev=L3
 if r['mosaic_eligible']:
  if xs:
   mosaic.task(i)
   out=json.loads((mosaic.MD/(k+'.json')).read_text())
  else:out=mo[k]
  assert all(keep(i,ids.index(z['tid']))for z in out['segments'])
  tag='+'.join(s['tid'] for s in out['segments'])
  L4={'tid':tag,**out['stitched']}
  join_ev={'tid':tag,**join(Q[i],out)}
 return dict(qid=k,release_date=Q[i]['release_date'],removed=[ids[x]for x in sorted(xs)],L1_best96=L1,L3=L3,TMwinner_3D=TM,L4=L4,L4_join=join_ev)
if __name__=='__main__':
 with mp.get_context('fork').Pool(4)as p:res=p.map(replay,range(39),1)
 sums={k:ledger([z[k] for z in res])for k in ['L1_best96','L3','TMwinner_3D','L4','L4_join']}
 save('time_control.json',dict(method='Exclude post-query templates inside the original full shortlist, no backfill. L3 winner retained 39/39. Recompute affected segment searches. Not a retraining or pretraining date guarantee.',n=39,removed=sum(len(z['removed'])for z in res),summary=sums,queries=res))
 print(sums)
