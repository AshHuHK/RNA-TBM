"""Stream original mmCIF digests for the pinned, eligible PDBs only. No structure parsing."""
import csv,json,hashlib,datetime,re
from pathlib import Path
H=Path(__file__).resolve().parent
W=H.parent
ROOT=W.parents[1]
V=ROOT/'work_protenix_v1_0630_20261226'
VC=V/'v2_clean'
REG=VC/'rna_tpl/pool/registry_v2.json'
TIME=ROOT/'group_sync_20261218/work_codex2/v1_clean_rules_257/time257.tsv'
CIF=ROOT.parent/'Protein/data/AI_Models/protenix_v1_dataset/mmcif'
def need(t,msg):
 if not t:raise ValueError(msg)
def hashfile(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
 return h.hexdigest()
def pinned():
 need(hashfile(REG)=='96430bd18d98a106a2677a1d85b55cfe7bf37d9e2f4da113a48e268a3e572655','registry')
 need(hashfile(TIME)=='7a5861da7a80bfcdb93215ac8ec854cc903744baee121d20854fee9a0bbc6121','eligibility')
 rows=json.loads(REG.read_bytes())
 with TIME.open() as f: dates={r["pdb"]:r for r in csv.DictReader(f,delimiter='\t') if r["eligible_pool_pdb"]=="1"}
 need(len(rows)==8182 and len({r["pdb"] for r in rows})==5348,'counts')
 for r in rows:
  p=r['pdb'];d=dates[p]
  need(re.fullmatch('[a-z0-9]{4}',p) and d['late']==d['research']=='0' and d['release_date']==r['release_date'] and d['last_local_revision']==r['last_local_revision'] and r['release_date']<=r['last_local_revision']<='2025-06-30','date or allowlist '+p)
 return rows,dates
def main():
 rows,_=pinned()
 target={r['pdb']:r['snapshot_sha256'] for r in rows}
 total=0
 with (W/'tmp/snap_inprogress').open('w') as out:
  for i,p in enumerate(sorted(target)):
   fp=CIF/(p+'.cif')
   h=hashfile(fp)
   need(h==target[p],'snapshot mismatch '+p)
   total+=fp.stat().st_size
   out.write(h+'  '+p+'\n')
   if (i+1)%250==0:print(i+1,total,flush=True);out.flush()
 (W/'tmp/snap_inprogress').replace(H/'snapshot_verified.tsv')
 print('verified',len(target),total)
if __name__=='__main__':main()
