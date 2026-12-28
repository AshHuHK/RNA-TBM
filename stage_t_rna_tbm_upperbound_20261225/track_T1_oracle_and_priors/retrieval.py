from candidates import *
rr=np.load('retrieval_scores.npz')
methods=['seq','pooled_mean','pooled_max','pooled','maxsim_q','maxsim','combo']
metrics=['rmsd_3bead','tm_c1','lddt_c1','coverage']
def ledger(rows,fields=metrics):
 return {key:dict(mean=round(float(np.mean([r[key]for r in rows])),7),median=round(float(np.median([r[key]for r in rows])),7))for key in fields}
def best_for(js,n):
 return min(js,key=lambda j:(n[j]['rmsd_3bead'],-n[j]['tm_c1'],j))
def get(i):
 q=Q[i];rows,maps=read(i)
 data={}
 x=ranks[i][-2]
 label=min(x,key=lambda j:(rows[j]['struct']['rmsd_3bead'],-rows[j]['struct']['tm_c1'],j))
 high=min(x,key=lambda j:(-rows[j]['struct']['tm_c1'],rows[j]['struct']['rmsd_3bead'],j))
 label_u=ui[label];high_u=ui[high]
 nw={j:r['nw']for j,r in rows.items()}
 for k in methods:
  v=rr[k][i]
  sr=np.argsort(-v[ui],kind='stable')
  ur=np.argsort(-v,kind='stable')
  d=dict(target_tid=ids[label],entity_rank=int(np.where(sr==label)[0][0]+1),seq_group_rank=int(np.where(ur==label_u)[0][0]+1),tm_target_tid=ids[high],tm_entity_rank=int(np.where(sr==high)[0][0]+1),tm_seq_group_rank=int(np.where(ur==high_u)[0][0]+1),top96=[ids[j]for j in sr[:96]])
  if k in ['seq','pooled','maxsim','combo']:
   for j in sr[:96]:
    if j not in nw:
     try:
      m,_=NW(q['seq'],A[j]['seq'])
      nw[j]=measure(q,A[j],m)
     except Exception as err:raise RuntimeError(qids[i],ids[j],k)from err
   d['nw']={}
   for n in [1,4,96]:
    j=best_for(sr[:n],nw)
    d['nw'][str(n)]={'tid':ids[j],**nw[j]}
  data[k]=d
 return data
if __name__=='__main__':
 with mp.get_context('fork').Pool(int(sys.argv[1]))as p:
  a=list(p.imap(get,range(len(Q))))
 sums={}
 for k in methods:
  sums[k]={}
  for label in ['entity_rank','seq_group_rank','tm_entity_rank','tm_seq_group_rank']:
   x=np.array([d[k][label] for d in a])
   sums[k][label]={str(n):{'hits':int((x<=n).sum()),'n':len(x),'recall':round(float((x<=n).mean()),6)} for n in [1,4,96]}
  if 'nw'in a[0][k]:
   sums[k]['nw']={str(n):ledger([d[k]['nw'][str(n)] for d in a]) for n in [1,4,96]}
  print(k,[[sums[k][key][str(n)]['hits']for n in [1,4,96]]for key in ['entity_rank','seq_group_rank','tm_entity_rank']])
 save('rinalmo_retrieval_vs_oracle.json',dict(n=39,entity_count=len(A),seq_group_count=len(U),notes='Ties: corpus index for entities, length then lexicographic for unique sequences. Labels: minimum transferred RMSD or maximum TM within the fixed 3D shortlist. NW values use unchanged scores and best-by-RMSD within K. No structural signals in any ranker.',summary=sums,queries=dict(zip(qids,a))))
