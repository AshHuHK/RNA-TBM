"""Separate lock window. Compare each full-pool G0 score and path vector to the frozen P0/P1 digest."""
import os,sys,time,json,subprocess,hashlib
from pathlib import Path
from runner import HERE,WORK,AUDIT,emit,sync,now,exclusive
PINS={
  'post22':'48a404df3e205817d075381364dfab5615b596fe6cd5549eca61f9306d67902a',
  'val39_cut2021':'e7a6c5900f850fa879c18c92041ccaed0bb977d6b435d1ba6f8163ffd95405e4',
  'val39_prior':'bcf48240fdab55799b4326be93f6ee6d2dc6df2b38f78ae1c3b646a59b19dde6'}
PIN_TIMES=['63ae3c0287b3f12df652d2740e58e367bd2cfdb7d038de3edfb0a8fdbd9b673e','14c2ad5ee8b8e5c0f970e61b737c3cd6a56053733473ca6228ae80db8ee34908']
def compare(where):
    from blind import data,read,P0,P1,METHODS,require,sha,Multi,canon
    import search3d_v2 as api
    import numpy as np
    g0=METHODS['G0']
    report=[]
    for panel,pin in PINS.items():
        src=P0 if panel=='post22'else P1
        oldmethod='ours_search3d_gpu_fullpool'if panel=='post22'else 'ours_search3d_gpu_'+panel
        timefile=src/('timings_trackA.jsonl'if panel=='post22'else 'timings_p1_trackA.jsonl')
        require(sha(timefile)==PIN_TIMES[int(panel!='post22')],'old ledger')
        logged=[v for v in map(json.loads,timefile.read_text().splitlines())if v.get('method_id')==oldmethod and v.get('raw_digest')]
        require(logged and len({z['raw_digest']for z in logged})==1,'historical consistency')
        prior=src/('bundles' if panel=='post22'else 'bundles_'+panel)/oldmethod
        require(sha(prior/'bundle_manifest.json')==pin,'prior pin')
        new=where/'bundles'/panel/g0
        def rows(root):
            m=read(root/'bundle_manifest.json');f=root/'predictions.jsonl'
            require(sha(f)==m['predictions_jsonl_sha256'],'predictions digest')
            return {r['tid']:r for r in map(json.loads,f.read_text().splitlines())}
        oldrows,cur=rows(prior),rows(new)
        d=data(panel,'G0')
        p=Multi(d.bank,d.xyz,d.rows)
        b=api.Batch(p.b.points,p.b.pairs,p.b.original,p.b.offsets)
        with api.Engine()as e:
            results=e.run(b,pose_group=4)
        hashes=[];diff=[];slots=0;points=0
        reference={z['tid']:z for z in logged[0]['queries']}
        for i,q in enumerate(d.qs):
            k=q['tid'];lo,hi=p.starts[i:i+2]
            start,end=b.offsets[lo],b.offsets[hi]
            key=hashlib.sha256(results['scores'][lo:hi].tobytes()+results['winner'][start:end].tobytes()).hexdigest()
            hashes.append(key)
            expect=reference[k]['raw_digest'if panel=='post22'else 'raw']
            if key!=expect:diff.append(k)
            r=cur[k];prev=oldrows[k]
            require(len(prev['slots'])==len(r['slots'])==4 and r['legal_rows_sha256']==prev['legal_rows_sha256'],'identity')
            for x,y in zip(r['slots'],prev['slots']):
                slots+=1
                require(all(x[z]==y[z]for z in ('tpl_tid','tpl_row_id','mapping','pred_sha256','valid_hit')),'slot map',k)
                require(np.float64(x['score']).tobytes()==np.float64(y['score']).tobytes(),'slot TM')
                points+=len(x['mapping'])
        ok=canon(hashes)==logged[0]['raw_digest']
        rec=dict(panel=panel,prior_method_id=oldmethod,per_query_digests=hashes,expected_sha=logged[0]['raw_digest'],actual_sha=canon(hashes),
                 n_queries=len(hashes),n_legal=p.size,fast=results['stats']['fast'],wide=results['stats']['wide'],
                 old_manifest=pin,old_ledger=sha(timefile),n_reference_passes=len(logged),query_mismatches=diff,
                 n_slots=slots,n_mapped_points=points,n_mismatch_slots=0,cpu_fallbacks=0,dropped=0,stats=results['stats'])
        print(panel,len(hashes),p.size,ok,diff,flush=True)
        report.append(rec)
        require(ok and not diff,'historical score/path digest',panel)
    emit(where/'g0_historical_parity.jsonl',dict(status='PASS',panels=report,scope='P0/P1 per-query SHA256 on unrounded float64 best scores followed by complete compact int32 winner maps in legal order. All rows including m>768. Top4 original mappings, exact scores and coordinate digests compared independently.'))
if __name__=='__main__':
    where=Path(sys.argv[1]).resolve()
    if len(sys.argv)==3:
        fd=int(sys.argv[2]);require_fd=os.path.samefile('/proc/self/fd/'+str(fd),AUDIT/'TIMING_LOCK')
        if not require_fd:raise RuntimeError('lock')
        compare(where)
    else:
        sub=where/'parity_lock'
        sub.mkdir(exist_ok=False)
        with exclusive(sub)as fd:
            subprocess.run([sys.executable,'-B','-u',__file__,str(where),str(fd)],pass_fds=(fd,),check=True)
            sync(where/'bundles')
            with (where/'g0_historical_parity.jsonl').open()as f:os.fsync(f.fileno())
