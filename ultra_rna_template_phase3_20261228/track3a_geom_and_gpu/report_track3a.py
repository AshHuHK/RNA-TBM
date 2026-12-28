"""Small-metadata reduction. No GPU or input panels needed."""
import csv,datetime,hashlib,json,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
AUDIT=ROOT.parent/'audit'
def sha(path):return hashlib.sha256((ROOT/path).read_bytes()).hexdigest()
def read(path):return json.loads((ROOT/path).read_text())
def lines(path):return [json.loads(s)for s in (ROOT/path).read_text().splitlines()]
def dist(v):
    v=sorted(v)
    a=.95*(len(v)-1)
    j=int(a)
    return dict(n=len(v),median=statistics.median(v),p95=v[j]+(a-j)*(v[min(j+1,len(v)-1)]-v[j]),min=v[0],max=v[-1])
def dump(path,rows):
    with (ROOT/path).open("w")as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
def stamp(s):return datetime.datetime.fromisoformat(s).timestamp()
def window(r):return stamp(r["start"]),stamp(r["end"])
def overlap(a,b):
    l,h=window(a)
    i,j=window(b)
    return max(l,i)<min(h,j)
def audit_locks():
    locks=lines('locks_track3a.jsonl')
    peer=ROOT.parent/'track3b_pkg_and_cpu/locks_track3b.jsonl'
    check=lines(peer) if peer.is_file()else []
    mismatches=[]
    for i,l in enumerate(locks):
        assert l["gpu"]==0 and l["cpu"]==[*range(32,48),*range(96,112)] and l["lock"]==str(AUDIT/'TIMING_LOCK')
        assert stamp(l["end"])>=stamp(l["start"])
        for other in locks[:i]+check:
            if overlap(l,other):
                mismatches.append((l['name'],other.get('stage',other.get('name'))))
    success=[r for r in locks if r["status"]=="OK"]
    expected={"preflight_ok","nested_fixed","boundary_fixed","parity_fixed","paired_fixed","extra_fixed","cold","indices_portable"}
    assert expected.issubset({r['name']for r in success})
    failed=[r['name']for r in locks if r["status"]!="OK"]
    return {r["name"].removesuffix("_fixed"):r for r in success if r["name"] in expected},dict(
        windows=len(locks),failed_attempts=failed,accepted=sorted(expected),
        peer_completed_snapshot=len(check),peer_latest_end=check[-1]["end"] if check else None,
        overlaps=mismatches)

def main():
    mf=AUDIT/'PHASE3_FROZEN_MANIFEST.json'
    assert sha(mf)=='22c94bc4508e5e25309dece79266d88787a6286f3c87a27e74114ac273095d7b'
    cfg=read(mf)['fixed_search3d_protocol']
    assert (ROOT/'preflight_ok.log').read_text().count(': OK\n')==26
    locks,info=audit_locks()
    par=read('geom_parity.json')
    checks={b:read('checks_'+b+'.json')for b in ('cpu4','cuda')}
    proof={b:read('geom_'+b+'.json')for b in checks}
    paired=lines('paired.jsonl')
    extra=lines('extra.jsonl')
    cold=lines('cold_cli.jsonl')
    for name,rows in [('paired',paired),('extra',extra),('cold',cold)]:
        a,b=window(locks[name])
        for r in rows:
            i,j=window(r)
            assert a<=i<=j<=b
            a=j
    assert len(paired)==24 and len(extra)==92 and len(cold)==4
    assert len({r['pid']for r in paired})==12
    for r in paired+extra:
        if r['key_index']==-1:
            assert r['sha']==par['sha'] and r['pairs']==98388 and r['dp_cells']==11515133280
        if r['backend']=='cuda':
            assert not r['stats']['fallbacks'] and r['stats']['chunks']==1
            assert r['phase']=='warmup' or not r['stats']['grows']
        else:assert not r['stats']
    ab=[]
    hot=[]
    for i,pat in enumerate(cfg['order_pattern'].split(',')):
        r=paired[4*i:4*i+4]
        assert all(t['rep']==i for t in r)
        assert [t['phase']for t in r]==['warmup','borrowed']*2
        assert [t['generation']for t in r]==[1,2]*2
        assert r[0]['pid']==r[1]['pid'] and r[2]['pid']==r[3]['pid']
        assert ''.join('A'if t['backend']=='cpu4'else 'B'for t in r[1::2])==pat
        c,g=sorted(r[1::2],key=lambda t:t['backend'])
        assert c['input_sha256']==g['input_sha256']
        hot.append(g)
        ab.append(dict(rep=i,order=pat,cpu4_ms=c['wall_ms'],cuda_ms=g['wall_ms'],
            paired_speedup=c['wall_ms']/g['wall_ms'],gpu_init_ms=g['init_ms'],
            gpu_native_ms=g['times']['native_ms'],gpu_exec_ms=g['stats']['exec_ms'],
            h2d_ms=g['stats']['upload_ms'],d2h_ms=g['stats']['download_ms'],
            gpu_pid=g['pid'],cpu_pid=c['pid']))
    dump('ab_ba.tsv',ab)
    single=[]
    for i in range(12):
        items=[r for r in extra if r['key_index']==i]
        assert len(items)==7 and items[0]['backend']=='cpu4'
        c=items[0]
        assert all(r['sha']==c['sha'] and r['input_sha256']==c['input_sha256'] and r['pairs']==8199 and
                   r['q_rows']==[hot[0]['q_rows'][i]] for r in items)
        assert all(r['backend']=='cuda'and r['rep']==j for j,r in enumerate(items[1:]))
        single.append(dict(index=i,row=c['q_rows'][0],pairs=c['pairs'],dp_cells=c['dp_cells'],
                          cpu4_ms=c['wall_ms'],**{'cuda_ms_'+k:v for k,v in dist([r['wall_ms']for r in items[1:]]).items()}))
    assert sum(r['dp_cells']for r in single)==par['dp_cells']
    dump('single_keys.tsv',single)
    copies=[r for r in extra if r['phase']=='copy']
    assert len(copies)==6
    assert [r['backend']for r in cold]==['cuda']*3+['cpu4']
    assert len({r['run_id']for r in cold})==4
    for r in cold:
        meta=read(r['manifest'])
        assert sha(r['manifest'])==r['manifest_sha256'] and r['validated']
        assert meta['arrays_sha256']==par['sha'] and meta['output_sha256']==r['sha256']
    data=paired+extra+cold+list(checks.values())+list(proof.values())
    res=dict(max_worker_threads=max(t['threads']for t in data),max_worker_rss_kib=max(t['rss_kib']for t in data),
             max_device_pool_bytes=max(t.get('stats',{}).get('device',0)for t in data),
             max_visible_device_used_bytes=max(t.get('stats',{}).get('used',0)for t in data),
             max_pinned_output_bytes=max(t.get('stats',{}).get('host',0)for t in data))
    speed=dist([r['paired_speedup']for r in ab])
    gpu=dist([r['cuda_ms']for r in ab])
    cpu=dist([r['cpu4_ms']for r in ab])
    perf=dict(cpu4_borrowed_ms=cpu,cuda_borrowed_ms=gpu,paired_speedup=speed,
        ratio_of_medians=cpu['median']/gpu['median'],cuda_copy_ms=dist([r['wall_ms']for r in copies]),
        copy_only_ms=dist([r['times']['copy_ms']for r in copies]),
        cuda_single_ms=dist([r['wall_ms']for r in extra if r['phase']=='single'and r['backend']=='cuda']),
        cuda_single_sum_per_pass_ms=dist([sum(r['wall_ms']for r in extra if r['phase']=='single'and
            r['backend']=='cuda'and r['rep']==i)for i in range(6)]),
        cold_cli_cuda_ms=dist([r['wall_ms']for r in cold if r['backend']=='cuda']),
        cold_cli_cpu4_ms=cold[-1]['wall_ms'],bytes_per_npz=cold[0]['bytes'],
        cold_cuda_write_fsync_and_hash_ms=dist([r['timings']['write_and_hash_ms']for r in cold[:3]]))
    limits=cfg['gates']
    indices=read("single_validation.json")
    imported=read("cpu_loading.json")
    gates=dict(
        compact_map=indices["verdict"]=="PASS" and indices["validated"]==84 and indices["positions"]==14594220,
        cpu_standalone=imported["verdict"]=="PASS" and imported["no_cuda"] and imported["bad_sha_rejected"] and imported["missing_rejected"],
        structured_conversions=(ROOT/'nested_fixed.log').read_text().count("'slice': False")==2,
        negative_tests=all(c['pass_all'] and c['import_clean'] and c['owned_copy'] for c in checks.values())
            and checks['cpu4']['no_cuda_on_cpu'] and len(checks['cuda']['rejected'])>=38 and len(checks['cpu4']['rejected'])>=40,
        arrays=par['verdict']=='PASS' and len(par['sha'])==5 and all(t['sha']==par['sha']for t in proof.values()),
        paths=par['step_path_elements']==175130640 and par['step_path_positions_different']==[0]*12,
        degenerate=par['n_probes']==171 and par['probe_pose_equal'] and par['probe_status_equal'] and
            all(t['probes']['retained']==7 for t in proof.values()),
        numpy=par['numpy']['n']==1024 and par['numpy']['excluded_by_guard']==0 and
            par['numpy']['max_rms_rotation_translation_tm'][-1]<=limits['max_abs_delta_tm_le'],
        median=gpu['median']<=limits['borrowed_median_ms_le'],p95=gpu['p95']<=limits['borrowed_p95_ms_le'],
        speed=speed['median']>=limits['paired_speedup_ge'] and perf['ratio_of_medians']>=limits['paired_speedup_ge'],
        resources=res['max_worker_threads']<=6 and res['max_worker_rss_kib']<64*1024**2 and res['max_device_pool_bytes']<=16*2**30,
        overlap_free=not info['overlaps'])
    result=dict(contract='GeometryV1',adapter_sha256=sha('geom3d_adapter.py'),frozen_manifest_sha256=sha(mf),
                preflight_verified=24,single_checks=indices["validated"],cpu_loader=imported,protocol=cfg,locks=info,negative_checks={k:len(v['rejected'])for k,v in checks.items()},
                parity=par,resources=res,timing=perf,gates=gates,track3a_p0='PASS' if all(gates.values())else 'FAIL')
    (ROOT/'parity_track3a.json').write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:v for k,v in result.items()if k not in ('protocol','parity')},indent=2))
    if not all(gates.values()):raise SystemExit("P0 validation failed")
if __name__=="__main__":main()
