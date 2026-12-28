"""Check the original reference, run directories, trial identities and lock ledger before sealing."""
from pathlib import Path
import os,sys,json,fcntl,resource,subprocess,time
from locked import HERE,AUDIT,LOCK,check,verify,now
from report_track4a import read,readrows,windows,digest
LEDGER='locks_track4a.jsonl'
SUMS='SHA256SUMS'

def files():
    assert not any(f.is_symlink()for f in Path('.').rglob('*'))
    return sorted(str(f) for f in Path('.').rglob('*') if f.is_file() and str(f)!=SUMS)

def hashes(names):
    # Avoid dependence on the command-line argument limit.
    return ''.join(subprocess.check_output(['sha256sum','--',*names[k:k+700]],text=True)
                   for k in range(0,len(names),700))

def entries(data):
    rows=[s.split('  ',1) for s in data.splitlines()]
    mapping={name:h for h,name in rows}
    assert len(mapping)==len(rows)
    return mapping

def match():
    stats=read('parity_track4a.json')
    assert stats['decision']=='EXPLICIT_EXPERIMENTAL_ONLY' and stats['proofs']['audit']['audit_differences']==0
    assert stats['frozen_manifest_sha256']==digest(AUDIT/'PHASE4_FROZEN_MANIFEST.json')
    assert stats['adapter_sha256']==digest('gpu_classify_adapter.py')
    assert stats['lib4_sha256']==digest('lib4.sha256')
    assert all(digest(k)==v for k,v in stats['raw_hashes'].items())
    assert Path('TRACK4A_SUMMARY.md').is_file() and Path('REPRODUCE.md').is_file()
    libs=entries(Path('lib4.sha256').read_text())
    assert set(libs)=={'libclassify4.so','libfinish4.so'} and all(digest(k)==v for k,v in libs.items())
    frozen=read(AUDIT/'PHASE4_FROZEN_MANIFEST.json')['reference_baselines']
    base=Path(frozen['phase1_A_1w'])
    refsum=base.parents[2]/SUMS
    prefix=str(base.relative_to(refsum.parent))+'/'
    ref={name[len(prefix):]:h for name,h in entries(refsum.read_text()).items() if name.startswith(prefix)}
    assert len(ref)==180 and all(digest(base/k)==v for k,v in ref.items())
    assert not windows()['conflicts']
    runs={}
    for tag in ('paired_one_ok','paired_max'):
        for row in readrows(tag+'.jsonl'):
            key=Path('runs')/tag/row['run_id']
            assert key not in runs
            runs[key]=row
    assert len(runs)==52
    seen=set()
    counts={}
    manifests=verified=0
    for folder in sorted({p.parent for p in Path('runs').rglob('*') if p.is_file()}):
        names=sorted(str(p) for p in folder.iterdir() if p.is_file() and p.name!='run_manifest.json')
        output={Path(name).name:h for name,h in entries(hashes(names)).items()}
        assert len(output)==len(names)>0 and all(ref.get(name)==h for name,h in output.items()),folder
        counts[str(folder)]=len(output)
        f=folder/'run_manifest.json'
        if f.exists():
            m=read(f)
            manifests+=1
            assert m['contract']=='FullEvidenceV1' and m['mode']=='exact' and m['run_id']==folder.name
            assert m['outputs']==output and m['cache_source']=='accepted_default' and m['reuse_q']
            assert Path(m['cache_dir'])==Path(frozen['default_mmap_dev'])
            if m['resolved_backend']=='cuda-exact':
                assert m['gpu_libs']==libs and m['resources']['threads']<=6
            else:assert m['resolved_backend']=='cpu-exact'
            if folder in runs:
                row=runs[folder]
                assert m['output_digest']==row['output'] and m['setup']['payload_digest']==row['cache']
                assert m['resolved_backend']==row['backend'] and m['workers']==row['workers']
                assert output==ref
                seen.add(folder)
                verified+=len(output)
        else:assert str(folder) in ('runs/audit_all','runs/smoke')
    assert set(runs)==seen and verified==stats['hashes_verified_during_trials']==9360
    assert counts['runs/audit_all']==180 and counts['runs/smoke']==9
    return dict(reference=str(base),reference_files=len(ref),reference_sums_sha256=digest(refsum),
                production_and_warmup_outputs=verified,production_and_warmup_batches=len(seen),
                all_manifests=manifests,all_outputs=sum(counts.values()),per_directory=counts,
                reference_mismatches=0,closed_windows_before_seal=windows())

def main():
    check()
    assert not Path(SUMS).exists()
    from locked import window
    fd=None
    try:
        with window('seal',[sys.executable,'-Bu','seal.py'])as rec:
            # Preserve this open file description across the final ledger append.
            fd=os.dup(verify())
            info=match()
            Path('seal_checks.json').write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')
            names=files()
            assert not any(k.startswith('tmp/') and k!='tmp/pulse' for k in names)
            names.remove(LEDGER)
            payload=hashes(names)
            assert sorted(entries(payload))==names
            subprocess.run(['sha256sum','--quiet','-c','-'],input=payload,text=True,check=True)
            rec['verified_outputs']=info['all_outputs']
            rec['verified_payload']=len(names)
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        listing=payload+hashes([LEDGER])
        assert sorted(entries(listing))==files()
        with open(SUMS,'x')as out:
            out.write(listing)
            out.flush()
            os.fsync(out.fileno())
        subprocess.run(['sha256sum','--quiet','-c',SUMS],check=True)
        stats=windows()
        assert not stats['conflicts']
        print('sealed',len(listing.splitlines()),'files',info['all_outputs'],'outputs',stats,flush=True)
        print(hashes([SUMS,'TRACK4A_SUMMARY.md','parity_track4a.json','REPRODUCE.md','gpu_classify_adapter.py',
            'lib4.sha256','integration.py',LEDGER,'seal_checks.json','audit_all.jsonl','paired_one_ok.jsonl',
            'paired_max.jsonl','pairs.tsv','batches.tsv','per_key.tsv']))
    finally:
        if fd is not None:os.close(fd)
if __name__=='__main__':main()
