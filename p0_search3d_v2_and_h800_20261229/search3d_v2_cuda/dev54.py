"""Pinned dev54 only. Exhaustive fine is a separate diagnostic, never a candidate source."""
import isolation
from common import *
from geometry import *
from search3d_v2 import Engine
import pickle,math,resource,datetime
from collections import Counter
def canon(x):return hashlib.sha256(json.dumps(x,separators=(',',':')).encode()).hexdigest()
def read_inputs():
    path=source('dev_pre2021_legal_manifest.json');p=source('templates_le2021_4966.pkl')
    a=pickle.loads(p.read_bytes())
    m=json.loads(path.read_text())
    require(len(a)==4966 and len(m['queries'])==len(m['legal'])==54,'counts')
    n=0
    for i,q in enumerate(m['queries']):
        tid=q['tid'];r=a[q['pool_row_id']];l=m['legal'][tid];rows=l['legal_rows']
        require(tid==r['tid'] and q['n_c1_finite']==r['n_c1'] and q['length']==r['length'] and i==q['q_idx']==l['q_idx'],'query',i)
        require(q['query_date']<'2022' and str(datetime.date.fromisoformat(q['query_date'])-datetime.timedelta(days=60))==l['query_cutoff']==q['query_cutoff'],'date',i)
        require(rows==sorted(set(rows))and len(rows)==l['n_legal']and canon(rows)==l['legal_rows_sha256'],'digest',i)
        require(all(a[j]['pdb_id']!=q['pdb_id'] and str(a[j]['release_date'])<=q['query_cutoff']and a[j]['n_c1']>=3 for j in rows),'eligibility')
        n+=len(rows)
    require(m['n_total_legal_pairs']==n==39834,'pairs')
    return a,m,dict(manifest_sha=sha(path),template_sha=sha(p))
def perturb(x,mode,i):
    y=x.copy()
    ix=np.flatnonzero(np.isfinite(x).all(1))
    r=np.random.default_rng(540000+i)
    if mode=='rigid':
        y[ix]=x[ix][:,[1,2,0]]+[9.,-12.,3.]
    elif mode=='fragment_shift':
        part=ix[len(ix)//4:3*len(ix)//4]
        y[part]=x[np.roll(part,3)]
    elif mode=='noise':y[ix]+=r.normal(0,2.,(len(ix),3))
    else:require(mode=='original','mode')
    return y
def summarize_pool(s,ids,pool):
    out=[]
    for j in ids:
        val,m,f,k=pool[j];pairs=s.mapping(j,pool[j])
        ii=np.flatnonzero(pairs>=0)
        out.append(dict(row=j,tpl_row_id=j,tid=s.bank.ids[j],pdb=s.bank.keys[j][0],uid=s.bank.keys[j][1],
                        orig_len=s.bank.length[j],m=s.bank.m[j],score=val,coarse_tm=s.scores[j],coarse_step=k,
                        fine_step=None if f is None else f['best'],mapping=np.column_stack([ii,pairs[ii]])))
    return out
def arm_result(s,z,full,ref,rawref):
    first=z['shortlist'];pool=z['pool'];top=z['top']
    require(len(first)==len(set(first))==min(128,len(s.rows)) and len(top)==4,'supply')
    flags=[];keep=0;codes=Counter()
    for j,(val,m,f,k) in pool.items():
        f0=full[j]
        require(val==f0[0] and m.tobytes()==f0[1].tobytes() and f.tobytes()==f0[2].tobytes() and k==f0[3],'independent replay',j)
        codes.update(map(int,f['skip']))
        keep+=int(f['best']==-1)
        flags.append(dict(row=j,tid=s.bank.ids[j],coarse_tm=s.scores[j],fine_tm=val,coarse_step=k,best=f['best'],skip=f['skip']))
    return dict(top128=first,top128_tids=[s.bank.ids[j]for j in first],continuation=z['continuation'],refined=flags,
                n_retained=keep,n_refined=len(pool),incumbent_kept_fraction=keep/len(pool),
                n_degraded=0,seed_codes=dict(codes),top4=summarize_pool(s,top,pool),top4_rows=top,
                stage1_hit1=int(ref[0]in first),stage1_hit4=len(set(ref)&set(first)),
                stage1_vs_rawref_hit4=len(set(rawref)&set(first)),
                stage2_exact1=int(ref[0]==top[0]),stage2_hit4=len(set(ref)&set(top)),
                preserve_g0_top1_in_top4=int(s.order[0]in top),preserve_g0_top1_at_1=int(s.order[0]==top[0]))
def one(e,b,q,xyz,l,mode):
    x=perturb(xyz,mode,q['q_idx'])
    s=Search(e,b,x,l['legal_rows'])
    g0,c=s.G0()
    mix=s.G1();raw=s.G1(True)
    full=s.replay(s.rows,'diagnostic_exhaustive_fine')
    rank=sorted(full,key=lambda j:(-full[j][0],j))
    ref=distinct(rank,b.keys,4)
    require(len(g0)==len(ref)==4,'distinct')
    return dict(tid=q['tid'],q_idx=q['q_idx'],pool_row_id=q['pool_row_id'],component=q['component'],query_cutoff=q['query_cutoff'],
        query_xyz_sha=digest(x),orig_len=len(x),n=len(s.q[0]),n_legal=len(s.rows),legal_rows_sha256=l['legal_rows_sha256'],
        G0=dict(top4=summarize_pool(s,g0,c),top4_rows=g0,top128=s.order[:128],top128_tids=[b.ids[j]for j in s.order[:128]],
                stage2_exact1=int(ref[0]==g0[0]),stage2_hit4=len(set(g0)&set(ref))),
        G1=arm_result(s,mix,full,ref,rank[:4]),G1_raw128=arm_result(s,raw,full,ref,rank[:4]),
        exhaustive=dict(top4=summarize_pool(s,ref,full),top4_rows=ref,raw_top4_rows=rank[:4],
                        rows=s.rows,coarse_tm=[s.scores[j]for j in s.rows],fine_tm=[full[j][0]for j in s.rows],
                        best=[full[j][2]['best']for j in s.rows],skip=[full[j][2]['skip']for j in s.rows]),
        timings=s.logs)
def lower(k,n):
    if k<=0:return 0.
    a,b=0.,1.
    for _ in range(64):
        p=(a+b)/2
        if sum(math.comb(n,i)*p**i*(1.-p)**(n-i)for i in range(k,n+1))>.025:b=p
        else:a=p
    return (a+b)/2
def summary(rows):
    def ratio(arm,key):
        n=len(rows)*(4 if key.endswith('4')else 1)
        h=sum(r[arm][key]for r in rows)
        return dict(hits=h,total=n,recall=h/n)
    d=dict(n_queries=len(rows))
    if not rows:return d
    d['G0']={k:ratio('G0',k)for k in ('stage2_exact1','stage2_hit4')}
    for arm in ['G1','G1_raw128']:
        s={k:ratio(arm,k)for k in ('stage1_hit1','stage1_hit4','stage1_vs_rawref_hit4','stage2_exact1','stage2_hit4')}
        for k in ('stage1_hit1','stage2_exact1'):
            s[k]['exact_binomial_lcb_95_2s']=lower(s[k]['hits'],len(rows))
        num,den=[sum(r[arm][k]for r in rows)for k in ('n_retained','n_refined')]
        s.update(retained=num,refined=den,kept_fraction=num/den,n_degraded=0,n_continuation=sum(len(r[arm]['continuation'])for r in rows),
                 g0_top1_still_first=sum(r[arm]['preserve_g0_top1_at_1']for r in rows),g0_top1_in_top4=sum(r[arm]['preserve_g0_top1_in_top4']for r in rows),
                 miss_top1=[r['tid']for r in rows if not r[arm]['stage1_hit1']],miss_top4=[r['tid']for r in rows if r[arm]['stage1_hit4']<4])
        s['point_thresholds_vs_exhaustive']=s['stage1_hit1']['recall']>=.99 and s['stage1_hit4']['recall']>=.98
        d[arm]=s
    return d

def main():
    start=perf_counter()
    a,m,pins=read_inputs()
    b=Bank(a)
    runs={};meta={}
    with Engine()as e:
        for mode in ('original','rigid','fragment_shift','noise'):
            t=perf_counter()
            rows=[]
            for q in m['queries']:
                x=np.ascontiguousarray(a[q['pool_row_id']]['coords_3bead'][:,2],'f')
                rows.append(one(e,b,q,x,m['legal'][q['tid']],mode))
                if len(rows)%10==0:print(mode,len(rows),round(perf_counter()-t,2),flush=True)
            bins={'n_le_50':lambda r:r['orig_len']<=50,'n_51_100':lambda r:50<r['orig_len']<=100,'n_gt_100':lambda r:r['orig_len']>100,
                  'all_finite':lambda r:r['orig_len']==r['n'],'missing':lambda r:r['orig_len']!=r['n']}
            s=summary(rows)
            sub={k:summary([r for r in rows if cond(r)])for k,cond in bins.items()}
            for key in ['G1','G1_raw128']:
                s[key]['strata_pass']=all(z[key][k]['recall']>=.95 for z in sub.values()for k in ('stage1_hit1','stage1_hit4'))
            meta[mode]=dict(overall=s,strata=sub,seconds=perf_counter()-t,peak_used_bytes=max(log['stats']['device_used_bytes']for r in rows for log in r['timings']))
            runs[mode]=rows
            print(mode,[(key,s[key]['stage1_hit1']['hits'],s[key]['stage1_hit4']['hits'],s[key]['stage2_exact1']['hits'],s[key]['stage2_hit4']['hits'])for key in ('G1','G1_raw128')],flush=True)
    require(not any(isolation.calls.values()),'T2')
    out=dict(scope='Wave 1A. Frozen dev54 overrides provisional dev58. No test, timing lock, US-align reference or training.',
        n_queries=54,n_legal_pairs=39834,query_normalization='n = finite query count. d0(n), scale float32, divide by n. Both axes restored to original indices in output maps. No interpolation.',
        stress=dict(rigid='cyclic proper axis permutation + (9,-12,3)',fragment_shift='middle half of observed query positions rolled forward by 3',noise='iid Gaussian sigma 2 per finite coordinate, seed 540000+q_idx'),
        conventions='G1 is 64 raw + 64 diverse + fill, G1_raw128 raw. top128 and top4_rows are global template row IDs. Fine step -1 is incumbent, otherwise 4*seed + iteration. Distinct PDB and UID reference unless marked rawref. hit4 counts intersection. Strata use original length or missingness. Exact binomial is a query-level descriptive interval, not a cluster-robust claim.',
        skip_codes={0:'active',1:'too_few',2:'zero',3:'collinear',4:'ambiguous',6:'missing_index_gap',7:'window_unavailable',8:'duplicate'},
        library_sha=sha('libsearch3d_v2_gpu.so'),**pins,summary=meta,legacy_counts=dict(isolation.calls),cpu_fallbacks=0,
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_before_export_s=perf_counter()-start)
    export('dev54_summary.json',out)
    export('dev54_search3d_v2_results.json',dict(**out,queries=runs.pop('original'),stress_queries=runs))
if __name__=='__main__':main()
