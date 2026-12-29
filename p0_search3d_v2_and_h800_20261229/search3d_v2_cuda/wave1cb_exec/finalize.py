"""Qualify relative references in the derived ledger. Never change either original lock record."""
from pathlib import Path
import hashlib,json,os
root=Path(__file__).resolve().parent.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,s):
    t=p.with_suffix('.pending')
    with t.open('x')as f:
        f.write(s);f.flush();os.fsync(f.fileno())
    t.replace(p)
locks=root/'locks_p0_v2.jsonl'
raw,second=map(json.loads,locks.read_text().splitlines())
for r in [raw,second]:
    r['raw_ledger']=str(Path(r['directory'])/'locks_p0_v2.jsonl')
    r['raw_ledger_sha256']=sha(Path(r['raw_ledger']))
second.update(child_ledger=None,resources=None,
              child_script=str(root/'wave1cb_exec/g0_audit.py'),output=str(root/'wave1cb/g0_historical_parity.jsonl'),
              note='Single untimed audit subprocess checked via subprocess.run(check=True), no per-job telemetry in this window. The blanket log path defaults in the raw lock helper apply only to the formal run.')
write(locks,''.join(json.dumps(obj,sort_keys=True)+'\n'for obj in [raw,second]))
p=root/'blind_bundles_manifest.json'
m=json.loads(p.read_bytes())
m['locks_sha256']=sha(locks)
m['measurement_note']='Both cold and warm trials use P1-style GPU subprocesses. Four-worker labels specify CPU workers for sequence and reranking stages. Pure geometry remains single-owner GPU. Timed runs use frozen query inputs.'
write(p,json.dumps(m,ensure_ascii=False,sort_keys=True,indent=2)+'\n')
