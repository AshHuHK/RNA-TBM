"""Check sequence/date membership independently of predictions. Only hashed matches and counts retained."""
from common import *
guard()
assert active()
def norm(s):return s.upper().replace('T','U').replace('X','N')
seq={norm(q['seq']):q['id']for q in queries()};pdb={q['pdb'].lower()for q in queries()}
rows=[]
for p in sorted((W15/'data').glob('omni_temporal*jsonl')):
 with p.open()as f:
  entries=[json.loads(l)for l in f if l.strip()]
 dates=[r['release_date'] for r in entries if r.get('release_date')]
 ids={r['pdb'].lower()for r in entries if r.get('pdb')}
 seen={norm(s) for r in entries for s in r.get('sequences',[])}
 seen|={norm(c['sequence']) for r in entries for c in r.get('chains',[])}
 rows.append(dict(filename=p.name,entries=len(entries),unique_chains=len(seen),dated=len(dates),max_date=max(dates,default='NA'),post_cutoff=sum(d>'2021-09-30'for d in dates),pdb_cross=sorted(pdb&ids)if ids else None,identical_query_ids=sorted(seq[k]for k in seen&seq.keys()),sha256=sha(p)))
 log(p.name,len(entries),len(dates),rows[-1]['max_date'],rows[-1]['post_cutoff'],rows[-1]['pdb_cross'],rows[-1]['identical_query_ids'])
assert len(rows)==8
dump('TEMPORAL.json',dict(utc=now(),rows=rows,training_manifest='temporal',run_sha256=sha(tsck.parent/'DONE.json'),warning='Checks recorded manifest PDB dates and exact normalized chain equality only. Undated streams, external pretraining, and historical reports cannot be independently certified from these manifests.'))

