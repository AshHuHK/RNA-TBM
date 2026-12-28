from mcommon import *
import subprocess
active()
R=Path('reranker_refit')
src=load('meta/input_pool.json');reg=load('pool/registry.json')
D=load('meta/deny.json')
deny=set(D['GLOBAL_RNA_DENY'])|set.union(*(set(v)for v in D['targets'].values()))
allrows=[src[q['row']]|q for q in reg if not q['reject']]
assert all(a['pdb']not in deny and not a['excluded']and a['release_date']<='2021-09-30'for a in allrows)
# Sort by length for the 0.85 length-band break in the exhaustive bit-parallel comparison.
U=sorted({q['seq_index'] for q in allrows})
P={u:u for u in U}
def parent(i):
 while P[i]!=i:P[i]=P[P[i]];i=P[i]
 return i
def merge(i,j):
 a,b=sorted((parent(i),parent(j)));P[b]=a
txt=subprocess.check_output(['./lcs85'],input=''.join(S[u]+'\n'for u in U).encode()).decode()
edges=[tuple(map(int,l.split()))for l in txt.splitlines()]
with (R/'cluster_edges.tsv').open('w')as h:
 for i,j,n in edges:
  assert 100*len(S[U[i]])>=85*len(S[U[j]])and 100*n>=85*len(S[U[i]])
  merge(U[i],U[j]);h.write(f'{U[i]}\t{U[j]}\t{n}\n')
def lcs(s,t):
 v=0;mask={c:sum(1<<i for i,k in enumerate(s) if k==c)for c in 'ACGUN'}
 for c in t:
  x=v|mask[c];v=x&~(x-((v<<1)|1))
 return v.bit_count()
# Independently validate the C++ bit-vector implementation for short, multi-word and ambiguous examples.
rng=np.random.default_rng(169)
z={tuple(e[:2]):e[2]for e in edges}
for a,b in [edges[i][:2]for i in range(0,len(edges),max(len(edges)//200,1))]+[tuple(sorted(map(int,rng.choice(len(U),2,replace=False))))for _ in range(300)]:
 s,t=S[U[a]],S[U[b]]
 n=lcs(s,t);assert z.get((a,b))==(n if 100*len(s)>=85*len(t)and 100*n>=85*len(s)else None)
prev={}
for a in allrows:
 u=a['seq_index'];merge(u,prev.setdefault(a['pdb'],u))
for a in allrows:a['component']=parent(a['seq_index'])
cs=Counter(a['component']for a in allrows)
by_date=load('meta/tpl_dates.json')
def early(a):return min(v for v in by_date[a['pdb']]['tpl_date_sources'].values()if v)
def day(a):return str(dt.date.fromisoformat(early(a))-dt.timedelta(days=60))
# Fixed, label-free development eligibility. Only permitted pool rows enter any of these calculations.
def count(a,excluded):
 n=a['length'];d=day(a);ps=set();ss=set()
 for r in allrows:
  if r['component']in excluded or r['release_date']>d or 2*r['length']<n or r['length']>2*n:continue
  if r['pdb']in ps or r['seq_index']in ss:continue
  ps.add(r['pdb']);ss.add(r['seq_index'])
 return len(ss)
rng=np.random.default_rng(169)
bounds=[(23,39,10),(40,59,12),(60,79,12),(80,119,11),(120,199,9),(200,369,6),(23,369,60)]
picked=set();dev=[]
for lo,hi,num in bounds:
 if len(dev)==60:break
 eligible=[a for a in allrows if lo<=a['length']<=hi and 'N'not in a['seq']and cs[a['component']]<=45 and a['n_direct']>=.9*a['length'] and a['release_date']>='2001-01-01']
 rng.shuffle(eligible);added=0
 for a in eligible:
  if a['component']in picked or count(a,picked|{a['component']})<80:continue
  picked.add(a['component'])
  dev.append(a);added+=1
  if added==num or len(dev)==60:break
 print('band',lo,hi,added)
assert len(dev)==len(picked)==60
used={r['pdb']for r in allrows if r['component']not in picked}
assert not used&{a['pdb']for a in dev}
queries=[]
for i,a in enumerate(dev):
 m=count(a,picked);assert m>=32
 queries.append({k:a[k] for k in ['pdb','template_id','row','seq','seq_sha256','component','release_date','length']}|dict(query_date=early(a),query_cutoff=day(a),fold=i%5,n_distinct_before_scoring=m))
save(R/'dev_queries.json',queries)
save(R/'split.json',dict(seed=169,definition='Connected components join identical PDBs or canonical sequences with min/max length >= .85 and LCS / min length >= .85. N treated as equal only for conservative component unions. No edge carry between comparisons.',edges=len(edges),components=len(cs),train_pdb_count=len(used),pool_rows=[r['row'] for r in allrows if r['component']not in picked],omitted_rows=[r['row']for r in allrows if r['component']in picked],components_by_seq_index={str(u):parent(u)for u in U},held_out_components=sorted(picked)))
print('components, edges',len(cs),len(edges),'dev',len(picked),'train pdb',len(used),'min',min(x['n_distinct_before_scoring']for x in queries))
