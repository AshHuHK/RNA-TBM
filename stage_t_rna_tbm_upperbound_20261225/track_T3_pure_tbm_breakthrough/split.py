from core3 import *
from collections import defaultdict,Counter
u=list(range(len(seqs)))
def parent(i):
 while u[i]!=i:u[i]=u[u[i]];i=u[i]
 return i
def merge(i,j):
 a,b=sorted([parent(i),parent(j)]);u[b]=a
for i,j,f in np.loadtxt('cluster_edges.tsv',dtype=int):merge(i,j)
pdb={}
for j,a in enumerate(A):
 k=a['pdb_id']
 if k in pdb:merge(pdb[k],units[j])
 pdb[k]=units[j]
c=[parent(i)for i in units];cnt=Counter(c)
bounds=[(23,39),(40,59),(60,79),(80,119),(120,199),(200,359),(360,780)]
def pool(lo,hi):
 return [j for j,a in enumerate(A) if lo<=a['length']<=hi and a['c1_cov']>=.85 and cnt[c[j]]<=45 and 'X'not in a['seq']]
print(len(cnt),cnt.most_common(6))
print([(k,len(set(c[j]for j in pool(*k))))for k in bounds])
rng=np.random.default_rng(159)
picked=set();dev=[]
for (lo,hi),n in zip(bounds,[9,10,10,10,9,7,5]):
 js=pool(lo,hi);rng.shuffle(js);add=0
 for j in js:
  if c[j]in picked:continue
  dev.append(j);picked.add(c[j]);add+=1
  if add==n:break
while len(dev)<60:
 j=int(rng.choice(pool(23,359)))
 if c[j]not in picked:dev.append(j);picked.add(c[j])
ok=np.array([x not in picked for x in c])
assert len(set(c[j]for j in dev))==len(dev)==60
assert not {A[j]['pdb_id']for j in dev}&{a['pdb_id']for j,a in enumerate(A)if ok[j]}
assert all((parent(i)in picked)==(parent(j)in picked)for i,j,f in np.loadtxt('cluster_edges.tsv',dtype=int))
split=dict(seed=159,definition='Connected components of same PDB or same sequence or LCS/min_length >= 0.85 with min_length/max_length >= 0.85. Superset of >=85% global sequence identity.',num_components=len(cnt),n_train=int(ok.sum()),dev=[dict(**metadata(A[j]),component=int(c[j]),fold=i%5) for i,j in enumerate(dev)],excluded=[ids[j]for j in np.where(~ok)[0]],kept=[ids[j]for j in np.where(ok)[0]],pdb_overlap=0,component_overlap=0)
save('train_dev.json',split)
print('kept',ok.sum(),[A[j]['length']for j in dev])
d=Path('rfdev');d.mkdir(exist_ok=True)
(d/'dev.fa').write_text(''.join('>'+ids[j]+'\n'+A[j]['seq']+'\n'for j in dev))
(d/'train.fa').write_text(''.join(f'>u{i}\n{seqs[i]}\n'for i in sorted(set(units[ok]))))
