from panel import *
from common import *
import resource,pickle
sys.path.append(str(ROOT.parent/'tm1'))
import search3d_v2_tm1 as old
def inputs():
    path=source('dev_pre2021_legal_manifest.json');p=source('templates_le2021_4966.pkl')
    a=pickle.loads(p.read_bytes())
    m=json.loads(path.read_text())
    oldfile=ROOT.parent/'dev54_tm1_results.json'
    require(sha(oldfile)=='034bfb8046c3f0f097b318959397c8cf6bdca21e136d3fa5eb047361e2056f0c','frozen results')
    v=json.loads(oldfile.read_bytes())
    bank=Bank(a)
    qs=m['queries'];rows=[m['legal'][q['tid']]['legal_rows']for q in qs]
    require(len(qs)==54 and sum(map(len,rows))==39834,'dev54')
    for r,q in zip(v['queries'],qs):require(r['tid']==q['tid']and m['legal'][q['tid']]['legal_rows_sha256']==r['legal_rows_sha256'],'rows')
    return bank,[a[q['pool_row_id']]['coords_3bead'][:,2]for q in qs],rows,v
def batch(e,b,x,rows,g,h,mode='G1_tm1'):
    t=perf_counter()
    panel=Multi(b,x,rows)
    init=perf_counter()
    panel.screen(e,group=g)
    ids=panel.initial(raw=mode.endswith('raw128'))
    mid=perf_counter()
    base=panel.run(ids,'mixed_merged',h)
    top,pools,add=panel.continue_until(base,4,group=h)
    end=perf_counter()
    require(len(panel.logs)==2 and not any(add),'unexpected extra')
    stats=dict(screen_group=g,refine_group=h,build=init-t,screen_and_shortlist=mid-init,refine_and_rank=end-mid,wall=end-t,native_s=sum(q['s']for q in panel.logs),calls=panel.logs)
    return panel,ids,pools,top,stats
def verify(panel,ids,pools,top,v,mode='G1_tm1'):
    k=0;lines=[]
    for i,r in enumerate(v['queries']):
        a=r[mode];ex=r['exhaustive']
        lo,hi=panel.starts[i:i+2]
        require(np.asarray(ex['coarse_tm'],'d').tobytes()==panel.scores[lo:hi].tobytes(),'screen',i)
        require(ids[i]==a['top128']and top[i]==a['top4_rows'],'order',i)
        for j,z in zip(ids[i],a['refined']):
            val,path,f,best=pools[i][j]
            require((j,val,f['best'],f['skip'].tolist(),best)==(z['row'],z['fine_tm'],z['best'],z['skip'],z['coarse_step']),'scored',i,j)
            k+=1
        for j,z in zip(top[i],a['top4']):
            path=panel.mapping(i,j,pools[i][j])
            ii=np.flatnonzero(path>=0)
            require(np.column_stack([ii,path[ii]]).tolist()==z['mapping'],'original path',i)
        lines.append(dict(tid=r['tid'],n_legal=len(ex['rows']),n_refined=len(ids[i]),top4=top[i],score=pools[i][top[i][0]][0]))
    require(k==6902,'count')
    return lines
def main():
    b,x,rows,v=inputs()
    tests=[]
    with Engine()as e:
        for g,h in [(6,12),(6,6),(4,12),(3,12),(6,12)]:
            p,ids,pools,top,stats=batch(e,b,x,rows,g,h)
            lines=verify(p,ids,pools,top,v)
            tests.append(stats)
            print(g,h,[round(j['s'],5) for j in p.logs],round(stats['wall'],6),[j['stats']['chunks']for j in p.logs],flush=True)
        # Reevaluate frozen code on one joint batch to capture all metadata and maps.
        index,subset=p.gather(ids)
        with old.Engine()as ref:
            base=ref.run(old.Batch(subset.points,subset.pairs,subset.original,subset.offsets),fine=True,pose_group=4)
            require(all(base[k].tobytes()==p.last[k].tobytes() for k in ['scores','coarse','winner','fine','fine_winner']),'frozen rerun')
        hashes={k:digest(p.last[k])for k in ('scores','coarse','winner','fine','fine_winner')}
        raw=p.initial(raw=True)
        alt=p.run(raw,'raw128',12)
        rawtop,alt,extra=p.continue_until(alt,4)
        verify(p,raw,alt,rawtop,v,'G1_tm1_raw128')
    for r in tests:
        r['calls']=r['calls'][:2]
    summary=dict(status='PASS',n_queries=54,n_screen=39834,n_fine=6902,mismatches=0,stages='Scores-only with GPU state cache, resume all shortlisted rows, 0 repeated coarse DP. CPU ingress excluded except bank packing. Timings include transfers and synchronization.',old_screen_plus_refine=v['timing']['native_mixed'],old_matcher=v['timing']['matcher_mixed'],frozen_combined_replay_s=base['wall_s'],selected_bytes_sha256=hashes,runs=tests,raw128_rechecked=True,queries=lines,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    export('../dev54_tm1_fast.json',summary)
if __name__=='__main__':main()
