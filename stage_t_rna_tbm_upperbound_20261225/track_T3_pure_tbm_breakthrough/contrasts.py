from core3 import *
import csv
def table(p):return list(csv.DictReader(open(p),delimiter='\t'))
rows=table('t3_val39_per_query.tsv')
names=['A_NW','A_RiNALMo','A_RfamSoftPP','A_PairC2F','A_DualGeom']
keys=sorted({r['qid']for r in rows})
pdb,ix=np.unique([k.split('_')[0]for k in keys],return_inverse=True)
rng=np.random.default_rng(159)
w=rng.multinomial(35,np.full(35,1/35),size=10000)[:,ix]
W=w/w.sum(1,keepdims=True)
def diff(a,b):
 x=np.array(a)-np.array(b)
 return dict(mean_gain=float(x.mean()),median_gain=float(np.median(x)),wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()),ci95=np.quantile(W@x,[.025,.975]).tolist())
def col(rows,field='compact_rmsd_3bead'):
 d={k:[]for k in keys}
 for r in rows:d[r['qid']].append(float(r[field]))
 return np.array([d[k]for k in keys])
def vec(scope,budget,stage,sel):
 return col([r for r in rows if r['scope']==scope and r['budget']==str(budget) and r['stage']==stage and r['selection']==sel])[:,0]
D={};pairs=table('t3_matched_candidates.tsv')
for sc in ['prior','cut2021']:
 for k in [20,40]:
  obj=D[sc+'_'+str(k)]={}
  for a,b in zip(names,names[1:]):
   A0,B0=[col([r for r in pairs if r['scope']==sc and int(r['slot'])<=k and r['stage']==t])for t in (a,b)]
   z=A0-B0
   obj[a+'->'+b]=dict(**diff(A0.mean(1),B0.mean(1)),candidate_wtl=[int((z>0).sum()),int((z==0).sum()),int((z<0).sum())],n_changed=int((abs(z)>0).sum()))
  for name1,name2 in [('A_DualGeom','Reranker'),('SeqOnly_PairRidge','Reranker'),('A_PairC2F','Pair_Ridge'),('Reranker','BlindMosaic2'),('SeqOnly_NW','A_NW')]:
   obj[name1+'->'+name2]={s:diff(vec(sc,k,name1,s),vec(sc,k,name2,s))for s in ['rank1','best4','bestK']}
 for a0 in ['Reranker','BlindMosaic2']:
  D[sc+'_40to20_'+a0]={s:diff(vec(sc,40,a0,s),vec(sc,20,a0,s))for s in ['rank1','best4']}
f=table('t3_fixed_L3.tsv')
D['fixed']={}
for a,b in zip(names,names[1:]):
 x,y=[col([r for r in f if r['stage']==t])[:,0]for t in [a,b]]
 D['fixed'][a+'->'+b]=diff(x,y)
g=np.array([load('blind/'+k+'.json')['gate']for k in keys])
for flag in [True,False]:
 z=[r for r in pairs if r['scope']=='prior'and r['stage']=='A_DualGeom'and g[keys.index(r['qid'])]==flag]
 D['gate_'+str(flag)]=dict(n=len(z),overrides=sum(int(r['override'])for r in z))
save('paired_diagnostics.json',D)
