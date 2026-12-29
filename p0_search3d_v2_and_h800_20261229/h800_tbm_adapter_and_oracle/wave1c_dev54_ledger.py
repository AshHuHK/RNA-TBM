"""Compare frozen score files and exported final maps, separately from the new GPU audit."""
from wave1c_tm1_check import W,C1,compact,dev,check,np,json,hashlib
import csv
f=C1/'dev54_tm1_results.json';sha=dev.sha(f)
check(sha=='034bfb8046c3f0f097b318959397c8cf6bdca21e136d3fa5eb047361e2056f0c','input')
q1=json.loads(f.read_text())['queries']
q2={q['tid']:q for q in json.loads((W/'oracle/dev54_scalar_tm1.json').read_text())['queries']}
with (W/'oracle/dev54_scalar_tm1.tsv').open() as t:
 lut={(r['tid'],int(r['row'])):r for r in csv.DictReader(t,delimiter='\t')}
d,p=dev.load()
stats={};mismatches={}
def add(field,a,b):
 v=stats.setdefault(field,dict(n=0,different=0,max_abs=0.));v['n']+=1
 if a==b:return
 v['different']+=1
 if type(a) in (float,int):
  delta=abs(a-b)
  if delta>v['max_abs']:v.update(max_abs=delta,example=[k,i,a,b])
 if type(a)!=float:mismatches.setdefault(field,[]).append([k,i,a,b])
def inverse(i):
 ix=compact(p[i]['coords_3bead'][:,2])[1]
 return {int(v):j for j,v in enumerate(ix)}
seen=set()
for q in q1:
 k=q['tid'];r=q2[k];e=q['exhaustive'];g=q['G1_tm1'];i=-1
 add('G1_candidate_order',r['G1']['k'],g['top128']);add('G1_final_order',r['G1']['r'],g['top4_rows'])
 add('exhaustive_final_order',r['exhaustive'],e['top4_rows'])
 for i,a,b,s in zip(e['rows'],e['coarse_tm'],e['fine_tm'],e['best'],strict=True):
  v=lut[k,i];seen.add((k,i))
  add('all_coarse',float.fromhex(v['coarse_tm_hex']),a);add('all_fine',float.fromhex(v['fine_tm_hex']),b)
  add('all_fine_winner',int(v['fine_or_incumbent']),s)
 for t in g['refined']:
  i=t['row'];v=lut[k,i]
  add('G1_fine',float.fromhex(v['fine_tm_hex']),t['fine_tm'])
  add('G1_coarse_winner',int(v['coarse_step']),t['coarse_step'])
  add('G1_fine_winner',int(v['fine_or_incumbent']),t['best'])
 x=inverse(q['pool_row_id'])
 for t in g['top4']:
  i=t['row'];y=inverse(i);a=np.full(len(x),-1,dtype='<i4')
  for u,v in t['mapping']:a[x[u]]=y[v]
  add('G1_top4_map',lut[k,i]['fine_path_sha256'],hashlib.sha256(a.tobytes()).hexdigest())
check(len(seen)==len(lut)==39834 and len(q1)==len(q2)==54,'coverage')
report=dict(source_sha256=sha,stats=stats,structural_differences=mismatches)
(W/'wave1c_dev54_ledger.json').write_text(json.dumps(report,indent=1,sort_keys=True,allow_nan=False)+'\n')
print(stats)
