from common import *
from search3d_v2_tm1 import Engine,pack,compact,perf_counter,PAIR,I,P,U,STATS,ptr
import resource
def main():
    start=perf_counter()
    reg=source('registry_v2.json');obs=source('observed.npy')
    rows=json.loads(reg.read_text())
    a=np.load(obs,allow_pickle=False,mmap_mode='r')
    large=[i for i,r in enumerate(rows)if r['length']>768]
    require(len(rows)==len({r['row']for r in rows})==8182 and len(large)==65 and max(r['length']for r in rows)==975,'pool')
    seed=8182065
    rng=np.random.default_rng(seed)
    probe=[];meta=[];full=[];valid={};invalid={}
    def walk(n):return (rng.normal(size=(n,3))*3.0).cumsum(0).astype('f')
    for i,r in enumerate(rows):
        off=r['offset'];length=r['length']
        xyz=a[off:off+length,2]
        idx=np.flatnonzero(np.isfinite(xyz).all(1)).astype('i4')
        require(len(idx)==r['n_direct'],i)
        q=walk(length)
        # The full-length shape sweep does not impute or score any missing observations.
        full.append((q,walk(length)))
        meta.append(dict(registry_index=i,row=r['row'],pdb=r['pdb'],seq_uid=r['seq_uid'],orig_len=length,n=len(idx),m=len(idx),index_sha=digest(idx)))
        if len(idx)<3:
            invalid[i]=(q,xyz[idx])
            continue
        t,idx,inv=compact(xyz)
        require(np.array_equal(inv[idx],np.arange(len(t))),i)
        require(not np.array_equal(q[idx],t),'synthetic collision')
        valid[i]=len(probe)
        probe.append((q[idx],t,idx,idx))
    require(len(valid)==8178 and [rows[i]['row']for i in invalid]==[2435,6490,7307,8458],'invalid rows')
    prepared=perf_counter()
    allb=pack(full);b=pack(probe);l=pack(probe[valid[i]]for i in large)
    before=perf_counter()
    with Engine()as e:
        init=perf_counter()
        sweep=e.run(allb,pose_group=4,scores_only=True)
        fullend=perf_counter()
        raw=e.run(b,pose_group=4,scores_only=True)
        end=perf_counter()
        fine=e.run(l,pose_group=4,force_tiled=True,fine=True)
        endfine=perf_counter()
        for i,(q,t) in invalid.items():
            pts=np.vstack([q,t]);pair=np.array([(0,len(q),len(q),len(t),1.)],dtype=PAIR)
            tmp=np.empty(1,'d');stats=(U*len(STATS))()
            rc=e.lib.tm1_run(e.raw,len(pts),ptr(pts),None,1,ptr(pair),0,0,1,ptr(tmp),*([None]*6),stats)
            require(rc!=0 and b'bad pair'in e.lib.tm1_error(),'expected short-axis rejection')
            meta[i].update(dispatch='rejected_m_lt_3',coarse_tm=None,attempt_n=len(q),attempt_m=len(t),error=e.lib.tm1_error().decode())
    done=perf_counter()
    sw=sweep['stats'];st=raw['stats'];ft=fine['stats']
    require(sw['chunks']==1 and sw['wide']==65 and sw['fast']==8117,'shape',sw)
    require(st['chunks']==1 and st['wide']==sum(x['m']>768 for x in meta)and st['fast']+st['wide']==8178,'route',st)
    require(ft['wide']==65 and ft['fast']==0,'forced',ft)
    require(fine['scores'].tobytes()==raw['scores'][[valid[i]for i in large]].tobytes(),'replay')
    for i,x in enumerate(meta):
        x.update(synthetic_shape_dispatch='fast_warp'if x['orig_len']<=768 else 'wide_tiled',synthetic_shape_tm=sweep['scores'][i])
        if i in valid:x.update(dispatch='fast_warp'if x['m']<=768 else 'wide_tiled',coarse_tm=raw['scores'][valid[i]])
    for j,i in enumerate(large):
        v=fine['fine'][j]
        meta[i].update(forced_dispatch='wide_tiled',fine_tm=v['tm'],best=v['best'],skip=v['skip'],matched=v['matched'])
    out=dict(tm_mode=1,label='Engineering only. Two disjoint diagnostics. No eligibility filter, no test targets, no retrieval or quality claim.',
             shape='All 8182 original lengths. Two independent synthetic walks, no self pair.',
             observed='Independent synthetic query matched to the observed finite mask. 8178 GPU pairs, four explicitly rejected (only 2 finite template points even with full query). No imputation or substitutions.',
             seed=seed,n_rows=len(meta),original_gt768=len(large),max_orig_len=975,effective_gt768=st['wide'],compact_gt768_to_short=65-st['wide'],
             n_masked=sum(x['orig_len']!=x['m']for x in meta),n_forced_wide_and_fine=ft['wide'],coarse_replay_mismatches=0,
             cpu_fallbacks=0,silent_drops=0,shape_pairs_gpu=8182,observed_pairs_gpu=8178,observed_rejected_rows=[rows[i]['row']for i in invalid],
             shape_stats=sw,coarse_stats=st,forced_stats=ft,
             device_used_peak_bytes=max(s['device_used_bytes']for s in (sw,st,ft)),device_accounting='cudaMemGetInfo used incl. unrelated allocations, pre/post reserve and post sync. Fixed arena. Additional 128 MiB headroom.',
             timing_s=dict(read_verify_generate=prepared-start,pack=before-prepared,init=init-before,synthetic_shape=fullend-init,coarse_observed=end-fullend,forced_replay_fine=endfine-end,reject_close=done-endfine,wall=done-start,native_shape=sweep['wall_s'],native_coarse=raw['wall_s'],native_forced=fine['wall_s']),
             peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,registry_sha=sha(reg),observed_sha=sha(obs),library_sha=sha('../libsearch3d_v2_tm1_gpu.so'))
    print(out)
    export('../h800_pool8182_tm1_probe.json',dict(**out,rows=meta))
if __name__=='__main__':main()
