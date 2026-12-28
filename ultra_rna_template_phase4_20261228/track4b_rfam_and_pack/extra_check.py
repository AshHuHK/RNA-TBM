"""Report independent scan file integrity and 4w statistics after their fixed windows."""
from windows import *
from pack_audit import rows,compare
from collections import Counter

def check_files():
    scans=Counter()
    files=0
    for r in rows('rfam_runs.jsonl'):
        root=W/r['run']
        m=read(root/'run_manifest.json')
        canonical=read(root/'canonical.json')
        assert len(canonical['order'])==int(r['panel'][3:])
        mapping=read(root/'dev2171_projection.json')
        assert len(mapping)==len(canonical['order'])
        assert sum(not v for v in mapping.values())==r['empty']
        if r['arm']=='dynamic':
            scans[r['panel']]+=len(list(root.glob("scan*.tbl")))
            for b in read(root/'commands.json')['scan']['log']:
                table=root/(b['label']+'.tbl')
                assert table.read_bytes().rstrip().endswith(b'# [ok]')
                assert (root/(b['label']+'.log')).read_bytes().rstrip().endswith(b'[ok]')
                files+=1
    assert dict(scans)=={'dev240':276,'dev60':88} and files==364
    return dict(dynamic_batches=files,by_panel=dict(scans),logs_ok=files,tables_ok=files)
if __name__=='__main__':
    with locked('rfam-files-and-4w-summary'):
        scan=check_files()
        p=compare(rows('pack_trials.jsonl'),4)
        save('audit_4w.json',dict(pack=p,rfam=scan))
        print(p['deltas'],p['passed'],scan)
