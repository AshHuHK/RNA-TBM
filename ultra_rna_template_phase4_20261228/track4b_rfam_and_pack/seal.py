"""Create a relative, exhaustive SHA256SUMS including the completed lock journal itself."""
import datetime, subprocess, sys
from windows import W,read,locked,digest,save

def journal():
    rows=[]
    for track,base in (('4A',W.parent/'track4a_gpu_classify'),('4B',W)):
        path=base/('locks_track'+track.lower()+'.jsonl')
        for raw in path.read_text().splitlines():
            x=__import__('json').loads(raw)
            assert x['lock']==str(W.parent/'audit/TIMING_LOCK')
            if track=='4B':assert x['affinity']==[*range(48,64),*range(112,128)]
            rows.append(dict(track=track,label=x.get('stage',x.get('name')),start=x['start'],end=x['end'],pid=x["pid"],
                             ok=x.get('ok',x.get('exit_code')==0)))
    stamp=datetime.datetime.fromisoformat
    rows.sort(key=lambda x:stamp(x["start"]))
    overlaps=[]
    for a,b in zip(rows,rows[1:]):
        if stamp(a["end"])>stamp(b["start"]):overlaps.append([a,b])
    assert not overlaps,overlaps
    return dict(snapshot_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                overlap_count=len(overlaps),windows=rows,counts={k:sum(r['track']==k for r in rows) for k in ('4A','4B')})
def hashes(files):
    return ''.join(digest(f)+'  '+str(f.relative_to(W))+'\n' for f in files)
def check(s):
    subprocess.run(['sha256sum','--quiet','--check','-'],cwd=W,text=True,input=s,check=True)

if __name__=='__main__':
    control=[W/'locks_track4b.jsonl',W/'audit_windows.json',W/'TRACK4B_SUMMARY.md']
    manifest=W/'SHA256SUMS'
    assert not manifest.exists()
    with locked('payload_verification'):
        payload=sorted(p for p in W.rglob('*') if p.is_file() and p not in control+[manifest])
        assert not any(f.is_symlink() for f in payload)
        entries=hashes(payload)
        check(entries)
        print(len(payload),'payloads rehashed OK',flush=True)
    # Only metadata after the timed window. Include its final journal row without a checksum cycle.
    info=journal()
    save(control[1],info)
    header=control[2].read_text().split('## 封存核验')[0].rstrip()
    control[2].write_text(header+'\n')
    with control[2].open("a") as f:
        f.write(f"\n## 封存核验\n\n截至 {info['snapshot_utc']}，4B 有 {info['counts']['4B']} 个锁窗，与同时可见的 4A 的 {info['counts']['4A']} 个锁窗合并检查，UTC 区间重叠数为 0。逐项记录见 audit_windows.json。SHA256SUMS 收录本目录除清单自身外的 {len(payload)+len(control):,} 个文件，按相对路径列出。\n")
    extra=hashes(control)
    check(extra)
    manifest.write_text(entries+extra)
    assert manifest.read_text()==entries+extra
    assert {p for p in W.rglob('*') if p.is_file() and p!=manifest}==set(payload+control)
    print('PASS',len(payload)+len(control),digest(manifest),info['counts'],info['overlap_count'])

