from pathlib import Path
import sys
sys.path.append(str(Path(__file__).resolve().parent.parent/'tm1'))
import a0_test as frozen_suite
import search3d_v2_tm1 as old
import search3d_v2_tm1_fast as fast
from common import *
from time import perf_counter
def same(a,b,history=False):
    fields=['scores','coarse','winner','fine','fine_winner']+(['history','poses']if history else [])
    for k in fields:require(a[k].tobytes()==b[k].tobytes(),k,'bit difference')
def main():
    require(sha('../libsearch3d_v2_tm1_gpu.so')=='33246193cbb90424b2d4a301fa46c3672db65d039e7281eac7f191a76ffebdb4','TM1 frozen')
    log=[];ref=json.loads(Path('../a0_tm1_parity_report.json').read_text())
    cases=frozen_suite.fixtures()
    # Consume the same RNG draws as the original parity report.
    rng=frozen_suite.rng;w=frozen_suite.walk
    with old.Engine()as orig,fast.Engine()as e:
        frozen_suite.rejected(orig)
        orders=[rng.permutation(len(cases))for _ in (1,2,4)]
        low=[(w(513),w(513)),cases['horizontal'],cases['vertical'],(w(701),w(769))]
        groups=[('production',list(cases.values())),('low_baseline',low)]
        groups.extend(('dual'+str(k),[(w(k),w(k))])for k in (4096,4097))
        for name,rows in groups:
            b=fast.pack(rows)
            meta=next(x for x in ref['validation']if x['tag']==name)
            require(digest(b.pairs)==meta['pairs_sha']and digest(b.points)==meta['xyz_sha'],'original fixture identity',name)
            base=orig.run(old.pack(rows),fine=True,history=True,pose_group=4)
            require(all(digest(base[k])==v for k,v in meta['reference_sha'].items()),'old vs frozen CPU',name)
            fresh=e.run(b,fine=True,history=True,pose_group=6)
            same(base,fresh,True)
            st=e.run(b,pose_group=4,save_state=True,scores_only=True)
            require(st['scores'].tobytes()==base['scores'].tobytes(),'coarse')
            runs=[]
            for gp in ([1,2,3,4,6,12]if name=='production'else [12]):
                v=e.run(b,fine=True,cache_index=np.arange(len(rows)),pose_group=gp,force_tiled=gp==3)
                same(base,v)
                runs.append(dict(g=gp,stats=v['stats'],seconds=v['wall_s']))
            if name=='production':
                for g,order in zip([2,4,6],orders):
                    y=fast.pack(rows[j] for j in order)
                    v=e.run(y,fine=True,cache_index=order,pose_group=g)
                    for i,j in enumerate(order):
                        for field in ('coarse','fine','scores'):
                            require(v[field][i].tobytes()==base[field][j].tobytes(),'permutation',i,j,field)
                        for field in ('winner','fine_winner'):
                            x1,x2=b.offsets[j:j+2];y1,y2=y.offsets[i:i+2]
                            require(v[field][y1:y2].tobytes()==base[field][x1:x2].tobytes(),'permutation map')
                checks=[]
                for why in ('wrong index','xyz','orig','scale'):
                    z=fast.pack(rows)
                    idx=np.arange(len(rows))
                    if why=='wrong index':idx[0]=1
                    if why=='xyz':z.points[0,0]+=1
                    if why=='orig':z.original[:3]+=1
                    if why=='scale':z.pairs['scale'][0]+=1
                    try:e.run(z,fine=True,cache_index=idx)
                    except RuntimeError as exc:checks.append(str(exc))
                    else:raise RuntimeError('cache accepted wrong '+why)
            if name=='low_baseline':
                for prefix in (True,False):
                    st=e.run(b,save_state=True,scores_only=True,trace_limit=4*40704,pose_group=6,force_tiled=True,prefix_only=prefix)
                    v=e.run(b,fine=True,cache_index=np.arange(len(rows)),pose_group=12,force_tiled=True,trace_limit=4*40704,prefix_only=prefix)
                    same(base,v)
                    for t in [st,v]:require(t['stats']['shrunk']and t['stats']['serialized'] and t['stats']['prefix_replays'if prefix else 'checkpoint_replays'],'strip')
                    runs.append(dict(prefix=prefix,screen=st['stats'],fine=v['stats']))
            log.append(dict(name=name,count=len(rows),old_s=base['wall_s'],fast_s=fresh['wall_s'],stats=fresh['stats'],resume=runs,xyz_sha=digest(b.points),fine_sha=digest(base['fine']),fine_map_sha=digest(base['fine_winner'])))
            print(name,'PASS',base['wall_s'],fresh['wall_s'],flush=True)
    export('fixture_parity.json',dict(n_frozen_cases=67,additional_low_arena=4,old_cpu_reference_hashes='identical',mismatches=0,cache_rejections=checks,runs=log))
if __name__=='__main__':main()
