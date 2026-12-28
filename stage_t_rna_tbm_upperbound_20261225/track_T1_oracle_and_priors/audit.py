from candidates import *
from priors import *
from collections import Counter
import csv
a=json.loads(Path('oracle_4layer_summary.json').read_text())
ret=json.loads(Path('rinalmo_retrieval_vs_oracle.json').read_text())
R=a['queries']
assert len(list(csv.DictReader(open('oracle_4layer_39.tsv'),delimiter='\t')))==39
assert set(ids)==set(template_keys()) and set(qids)==set(val()) and set(qids)==set(db()['queries'])
assert len(geo)==len(Q) and geo.shape==(39,7925) and np.isfinite(geo).all()
assert seq.shape==(39,len(U)) and np.isfinite(seq).all()
assert not set(U)&{q['seq'] for q in Q}
assert not set(a0['pdb_id']for a0 in A)&set(q['pdb_id']for q in Q)
assert all(old==np.array([a0['in_train_date'] for a0 in A]))
# Check NW objective and the diagnostic alignment under a proper rigid-body transformation.
def edit(s,t):
 d=list(range(len(t)+1))
 for i,x in enumerate(s,1):
  p=[i]
  for j,y in enumerate(t,1):p.append(min(d[j-1]+(x!=y or x=='X'),d[j]+1,p[-1]+1))
  d=p
 return len(s)+len(t)-3*d[-1]
rng=np.random.default_rng(157)
for z in range(100):
 s=''.join(rng.choice(list('ACGUX'),size=rng.integers(3,96)))
 t=''.join(rng.choice(list('ACGUX'),size=rng.integers(3,96)))
 m,score=NW(s,t)
 assert score==edit(s,t)
 assert all(np.diff(m[m>=0])>0)
q=Q[0];t=dict(q)
t['coords_3bead']=q['coords_3bead']@np.array([[0.,0.,1.],[1.,0.,0.],[0.,1.,0.]])+[25.,-19.,11.]
m,dp,starts=structural(q,t);assert np.array_equal(m,np.arange(q['length']))
test=measure(q,t,m,True)
assert test['rmsd_3bead']<.0002 and test['tm_c1']==1 and test['lddt_c1']==1
maskcnt=0;nmin=100;cands=0;support=[];use=set()
with open('candidate_scores.tsv','w')as f:
 cols=['qid','tid','full','dated','release','seq_rank','geo_rank','nw_score','seq_id','id_max_len','starts','dp_tm','verified','nw_coverage','nw_rmsd_3bead','nw_tm_c1','nw_lddt_c1','nw_chain_id','nw_n_c1_eval','struct_coverage','struct_rmsd_3bead','struct_tm_c1','struct_lddt_c1','struct_chain_id','struct_n_c1_eval']
 writer=csv.DictWriter(f,fieldnames=cols,delimiter='\t');writer.writeheader()
 for i,r in enumerate(R):
  rows,maps=read(i);q=Q[i];sr,gr,osr,ogr,full,prev=ranks[i]
  assert r['qid']==qids[i] and len(full)==r['n_full'] and len(prev)==r['n_date']
  assert set(gr[:250])|set(sr[:100])<=full
  assert set(ogr[:250])|set(osr[:100])<=prev
  assert all(old[j]for j in prev)
  v=ids.index(q['v961_ref']['v961_tpl'])
  assert rows[v]['verified'] and rows[v]['nw']['rmsd_3bead']==r['layers']['nw_on_v961_tpl']['rmsd_3bead']
  for j,b in rows.items():
   assert b['full']==(j in full)and b['dated']==(j in prev)
   assert b['tid']==ids[j] and b['starts']>=2
   nmin=min(nmin,b['starts'])
   cands+=1
   for z in ['nw','struct']:
    m=maps[j][z];ok=m>=0
    assert len(m)==q['length']and (np.diff(m[ok])>0).all() and (m[ok]<A[j]['length']).all()
    d=b[z];assert np.isfinite(d['rmsd_3bead'])and d['rmsd_3bead']>=0 and 0<=d['tm_c1']<=1 and 0<=d['lddt_c1']<=1 and 0<=d['coverage']<=1
    maskcnt+=1
   nmatch=sum(q['seq'][k]==A[j]['seq'][y]!='X'for k,y in enumerate(maps[j]['nw'])if y>=0)
   idmax=nmatch/max(q['length'],A[j]['length'])
   flat={k:v for k,v in b.items()if k in cols}
   for z in ['nw','struct']:flat.update({z+'_'+k:x for k,x in b[z].items()})
   writer.writerow(dict(qid=qids[i],id_max_len=round(idmax,6),**flat))
   if ids[j]==r['layers']['L3']['tid']:support.append(idmax)
  assert ret['queries'][qids[i]]['seq']['target_tid']==r['layers']['L3']['tid']
assert cands==15883 and len(support)==39
print('pairs',cands,'min starts',nmin,'low id',sum(x<=.3 for x in support))
qc={}
for group,raw,seqs in [('val','rinalmo_val39.npz',[q['seq']for q in Q]),('train','rinalmo_train_unique_pooled.npz',U)]:
 z=np.load(raw);mn=z['mean'];mx=z['max']
 assert list(z['seq_sha1'])==[sha(s)for s in seqs]
 err=0.;norm_err=0.;nt=0
 def unit(x):return x/np.linalg.norm(x)
 for j,s in enumerate(seqs):
  h=query(qids[j])if group=='val'else template(index()[sha(s)]['tids'][0])
  assert h.shape==(len(s),1280) and h.dtype==np.float16 and np.isfinite(h).all()

  for p,o in [(unit(h.astype('f').mean(0)),mn[j]),(unit(h.max(0).astype('f')),mx[j])]:
   err=max(err,float(abs(p-o).max()));norm_err=max(norm_err,float(abs(np.linalg.norm(o)-1)))
  nt+=len(s)
 assert err<1e-5 and norm_err<1e-5
 qc[group]=dict(sequences=len(seqs),nt=nt,max_pool_err=err,max_unit_err=norm_err,finite=True)
 print(group,qc[group])
sims=np.load('retrieval_scores.npz');maxerr=0.
for i,j in [(0,0),(3,2959),(5,3432),(8,130),(21,2709),(27,2921),(38,3311)]:
 c=residue_cosine(qids[i],index()[sha(U[j])]['tids'][0])
 val0=(c.max(0).mean()+c.max(1).mean())*.5
 maxerr=max(maxerr,abs(float(sims['maxsim'][i,j]-val0)))
assert maxerr<.00001
allq=[];allt=[];paired=[];pair_stats={}
for qid,v in db()['queries'].items():
 if v:allq.append(qid)
 for h in v:
  assert h['sequence']==Q[qids.index(qid)]['seq'][h['lo']:h['hi']].replace('X','N')
  assert len(h['pp_raw'])==len(h['pp'])==len(h['sequence'])==len(h['match_col'])
  if db()['train'][h['accession']]:paired.append(qid)
  for t in db()['train'][h['accession']]:
   assert t['sequence']==U[t['row']][t['lo']:t['hi']].replace('X','N')
   for tid in t['tids']:
    allt.append(tid)
    z=anchors(qid,tid)
    assert all(0<=ii<len(query(qid))and 0<=jj<len(U[t['row']]) and 0<p1<=1 and 0<p2<=1 for ii,jj,p1,p2,f,c in z)
    pair_stats[qid,tid]=len(z)
print(len(set(allq)),len(set(allt)),len(set(paired)),len(pair_stats),sum(pair_stats.values()))
save('selfcheck.json',dict(sanity_replay=a['sanity'],n_winner_replay=a['counts']['n_replay'],NW_edit_random=100,rigid_body_3D=test,train_val_pdb_overlap=0,train_val_seq_overlap=0,train=7925,dated=4966,train_unique=3433,val=39,geometry_pairs=int(geo.size),seq_pairs=int(len(A)*len(Q)),union_candidates=cands,maps_checked=maskcnt,min_starts=nmin,iterations=5,embedding=qc,max_abs_MaxSim_diff_7=maxerr,rfam_val=allq,rfam_paired=sorted(set(paired)),rfam_train_entities=len(set(allt)),rfam_pair_count=len(pair_stats),rfam_anchor_count=sum(pair_stats.values()),rfam_nonempty_anchor_pairs=sum(x>0 for x in pair_stats.values()),id_max_len_L3=dict(zip(qids,support))))
