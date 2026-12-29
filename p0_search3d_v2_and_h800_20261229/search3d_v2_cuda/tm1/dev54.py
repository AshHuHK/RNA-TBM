"""Pinned dev54 only. Exhaustive fine is a separate diagnostic, never a candidate source."""
import isolation
from common import *
from geometry import *
from search3d_v2_tm1 import Engine,d0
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
                preserve_coarse_top1_in_top4=int(s.order[0]in top),preserve_coarse_top1_at_1=int(s.order[0]==top[0]))
def one(e,b,q,xyz,l,mode,us,legacy):
    x=perturb(xyz,mode,q['q_idx'])
    s=Search(e,b,x,l['legal_rows'])
    g0,c=s.coarse_top4()
    start=perf_counter();mix=s.G1();t1=perf_counter()
    raw=s.G1(True);t2=perf_counter()
    full=s.replay(s.rows,'diagnostic_exhaustive_fine')
    t3=perf_counter()
    rank=sorted(full,key=lambda j:(-full[j][0],j))
    ref=distinct(rank,b.keys,4)
    require(len(g0)==len(ref)==4,'distinct')
    return dict(tid=q['tid'],q_idx=q['q_idx'],pool_row_id=q['pool_row_id'],component=q['component'],query_cutoff=q['query_cutoff'],
        query_xyz_sha=digest(x),orig_len=len(x),n=len(s.q[0]),n_legal=len(s.rows),legal_rows_sha256=l['legal_rows_sha256'],
        coarse_tm1=dict(top4=summarize_pool(s,g0,c),top4_rows=g0,top128=s.order[:128],top128_tids=[b.ids[j]for j in s.order[:128]],
                stage2_exact1=int(ref[0]==g0[0]),stage2_hit4=len(set(g0)&set(ref))),
        G1_tm1=arm_result(s,mix,full,ref,rank[:4]),G1_tm1_raw128=arm_result(s,raw,full,ref,rank[:4]),
        exhaustive=dict(top4=summarize_pool(s,ref,full),top4_rows=ref,raw_top4_rows=rank[:4],
                        rows=s.rows,coarse_tm=[s.scores[j]for j in s.rows],fine_tm=[full[j][0]for j in s.rows],
                        best=[full[j][2]['best']for j in s.rows],skip=[full[j][2]['skip']for j in s.rows]),
        timings=s.logs,matched_wall_s=dict(screen=s.coarse_s,mixed=t1-start,raw=t2-t1,exhaustive=t3-t2),
        reference_compare=against(s,full,ref,mix,raw,g0,us,legacy))
def lower(k,n):
    if k<=0:return 0.
    a,b=0.,1.
    for _ in range(64):
        p=(a+b)/2
        if sum(math.comb(n,i)*p**i*(1.-p)**(n-i)for i in range(k,n+1))>.025:b=p
        else:a=p
    return (a+b)/2

arms=('G1_tm1','G1_tm1_raw128')
def against(s,full,ref,mix,raw,g0,us,legacy):
    usref=us['top4_rows'];j=usref[0]
    def rescore(j):
        # Same GPU pose and same path. Change only denominator and d0 for sensitivity.
        x=s.q[0].astype('d');n0=len(s.q[2])
        tm,path,f,_=full[j]
        p=f['pose'];t=s.bank.data[j][0]
        hit=path>=0
        e=x[hit]@p[:3].T+p[3]-t[path[hit]]
        d2=np.sum(e*e,axis=1)
        val=float(np.sum(1./(1.+d2*float(np.float32(1./d0(len(x))**2))))/len(x))
        require(abs(val-tm)<1e-12,'unpaired pose',j)
        return float(np.sum(1./(1.+d2/d0(n0)**2))/n0)
    original=legacy['exhaustive']
    d=dict(usalign_tm=us['top1']['tm'],usalign_top4=usref,usalign_top4_tm=[z['tm']for z in us['top4']],
         usalign_row_tm1=full[j][0],usalign_row_tm1_orig_L=rescore(j),usalign_row_tm0=original['fine_tm'][original['rows'].index(j)],
         usalign_row_coarse_tm1=s.scores[j],usalign_row_rank=s.order.index(j)+1,tm1_coarse_top1=s.scores[g0[0]],
         tm1_exhaustive_top1=full[ref[0]][0],tm1_exhaustive_orig_L=rescore(ref[0]),tm0_exhaustive_top1=legacy['exhaustive']['top4'][0]['score'],
         tm0_G0=legacy['G0']['top4'][0]['score'],tm0_G1=legacy['G1']['top4'][0]['score'],
         same_exhaustive_top1=int(ref[0]==j),same_exhaustive_hit4=len(set(ref)&set(usref)))
    for key,v in zip(arms,[mix,raw]):
        ids=v['top'];first=v['shortlist']
        d[key]=dict(top1_tm=full[ids[0]][0],tm_orig_L=rescore(ids[0]),
                    top4_mean_tm=float(np.mean([full[k][0]for k in ids])),
                    vs_us_delta=full[ids[0]][0]-d['usalign_tm'],vs_us_orig_L_delta=rescore(ids[0])-d['usalign_tm'],
                    vs_exhaustive_delta=full[ids[0]][0]-d['tm1_exhaustive_top1'],
                    us_stage1_hit1=int(j in first),us_stage1_hit4=len(set(first)&set(usref)),
                    us_stage2_exact1=int(ids[0]==j),us_stage2_hit4=len(set(ids)&set(usref)),us_stage2_hit1_in4=int(j in ids))
    return d
def summary(rows):
    if not rows:return {}
    count=len(rows)
    a=[r['reference_compare']for r in rows]
    avg=lambda data,k:sum(z[k]for z in data)/len(data)
    def ratio(data,key,n):
        num=sum(z[key]for z in data)
        return dict(num=num,den=n,ratio=num/n,**(dict(lcb95_exact_2s=lower(num,n))if n==count else {}))
    means={key:avg(a,key)for key in ('usalign_tm','tm0_G0','tm0_G1','tm0_exhaustive_top1','tm1_coarse_top1','tm1_exhaustive_top1','tm1_exhaustive_orig_L','usalign_row_tm1','usalign_row_tm1_orig_L','usalign_row_coarse_tm1','usalign_row_tm0')}
    out=dict(n=count,means=means,exhaustive_minus_us=means['tm1_exhaustive_top1']-means['usalign_tm'],
        exhaustive_orig_L_minus_us=means['tm1_exhaustive_orig_L']-means['usalign_tm'],
        exhaustive_vs_us_top1=ratio(a,'same_exhaustive_top1',count),exhaustive_vs_us_top4=ratio(a,'same_exhaustive_hit4',4*count))
    for key in arms:
        items=[r[key]for r in rows];vs=[r[key]for r in a]
        d={k:avg(vs,k)for k in ('top1_tm','top4_mean_tm','tm_orig_L','vs_us_delta','vs_us_orig_L_delta','vs_exhaustive_delta')}
        d['retained']=sum(r['n_retained']for r in items)
        d['n_refined']=sum(r['n_refined']for r in items)
        d['n_degraded']=sum(r['n_degraded']for r in items)
        d['n_extra']=sum(len(r['continuation'])for r in items)
        d['vs_exhaustive']={k:ratio(items,k,count*(4 if k.endswith('4')else 1))for k in ('stage1_hit1','stage1_hit4','stage2_exact1','stage2_hit4')}
        d['vs_us']={k:ratio(vs,'us_'+k,count*(4 if k.endswith('4')else 1))for k in ('stage1_hit1','stage1_hit4','stage2_exact1','stage2_hit4')}
        d['us_top1_in_final_four']=ratio(vs,'us_stage2_hit1_in4',count)
        d['missing_exhaustive_top1']=[r['tid']for r in rows if not r[key]['stage1_hit1']]
        d['missing_us_top1']=[r['tid']for r in rows if not r['reference_compare'][key]['us_stage1_hit1']]
        out[key]=d
    return out
def timing(rows):
    logs=[r['timings']for r in rows]
    require(all([z['tag']for z in v]==['coarse_scores','coarse_winners','G1_initial','G1_initial','diagnostic_exhaustive_fine']for v in logs),'unexpected continuation')
    native=dict(zip(['scores','coarse_replay4','mix_replay_and_fine','raw_replay_and_fine','exhaustive_replay_and_fine'],
                    [sum(x[j]['native_s']for x in logs)for j in range(5)]))
    times={k:sum(r['matched_wall_s'][k]for r in rows)for k in ('screen','mixed','raw','exhaustive')}
    return dict(units='seconds. Native wall times of blocking GPU calls including packing within C++, transfers and sync. Branch times share screen. Diagnostics, no formal timing lock.',
        native=native,native_mixed=native['scores']+native['mix_replay_and_fine'],native_raw=native['scores']+native['raw_replay_and_fine'],
        matcher=times,matcher_mixed=times['screen']+times['mixed'],matcher_raw=times['screen']+times['raw'],
        peak_device_used_bytes=max(z['stats']['device_used_bytes']for v in logs for z in v),
        total_cpu_fallbacks=0,total_drops=0,coarse_pairs=sum(v[0]['stats']['valid_pairs']for v in logs))

def main():
    start=perf_counter()
    a,m,pins=read_inputs()
    b=Bank(a)
    usfile=Path(os.environ['DIAG']);old=Path('../dev54_search3d_v2_results.json')
    require(sha(usfile)=='f66f648c9b262f235ddadd834a3b9abc253b37877adcf4ef1a5429bc584b9235'and sha(old)=='4b16b825df5660b772c473869e9110292e8c5338bf3fb021d900c98a122256fa','diagnostic pins')
    us=json.loads(usfile.read_text());legacy=json.loads(old.read_text())['queries']
    require(us['manifest_sha256']==pins['manifest_sha']and us['pool_sha256']==pins['template_sha']and us['n_pairs']==39834 and us['n_queries']==len(us['queries'])==len(legacy)==54 and us['args'][4:6]==['-TMscore','0'],'US reference')
    rows=[];ready=perf_counter()
    with Engine()as e:
        begin=perf_counter()
        for q,u,g in zip(m['queries'],us['queries'],legacy):
            k=q['tid'];l=m['legal'][k]
            require(u['tid']==g['tid']==k and u['q_idx']==g['q_idx']==q['q_idx']and l['legal_rows_sha256']==u['legal_rows_sha256']==g['legal_rows_sha256'],'bind')
            require(u['top4_rows']==[p['row_id']for p in u['top4']]and set(u['top4_rows'])<=set(l['legal_rows']) and u['top1_row']==u['top4_rows'][0],'us ids')
            x=np.ascontiguousarray(a[q['pool_row_id']]['coords_3bead'][:,2],'f')
            rows.append(one(e,b,q,x,l,'original',u,g))
            if len(rows)%10==0:print(len(rows),round(perf_counter()-begin,3),flush=True)
        stop=perf_counter()
    bins={'n_le_50':lambda r:r['orig_len']<=50,'n_51_100':lambda r:50<r['orig_len']<=100,'n_gt_100':lambda r:r['orig_len']>100,
          'all_finite':lambda r:r['orig_len']==r['n'],'missing':lambda r:r['orig_len']!=r['n']}
    s=summary(rows)
    sub={k:summary([r for r in rows if cond(r)])for k,cond in bins.items()}
    for key in arms:
        for typ in ('vs_exhaustive','vs_us'):
            obj=s[key][typ]
            obj['pass_stage1']=obj['stage1_hit1']['ratio']>=.99 and obj['stage1_hit4']['ratio']>=.98
            obj['pass_strata']=all(z[key][typ][k]['ratio']>=.95 for z in sub.values()for k in ('stage1_hit1','stage1_hit4'))
    require(not any(isolation.calls.values()),'legacy')
    out=dict(scope='Wave 1B dev54 only. Diagnostic GPU time. No formal benchmark or training.',tm_mode=1,
         n_queries=54,n_pairs=39834,normalization='Engine uses compact query n, scale float32(1/d0(n)^2). US scores printed at 5 decimals normalized by original L with PDB xyz .3f. orig_L is a post-hoc rescore of the same native winner/pose/map with original length and FP64 d0, no re-selection.',
         ordering='Top1 and dual-key Top4 reference. Hit1 is presence in candidate set, exact1 means final first row is identical, hit4 is intersection size divided by 4. Separate query-level two-sided 95% Clopper-Pearson lower bounds. Strata are original lengths and finite-mask status.',
         us_sha=sha(usfile),us_args=us['args'],us_diagnostic_wall_s=us['elapsed_s'],legacy_dev_sha=sha(old),library_sha=sha('../libsearch3d_v2_tm1_gpu.so'),**pins,
         summary=s,strata=sub,timing=timing(rows),read_inputs_s=ready-start,init_s=begin-ready,validation_s=stop-begin,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(out['timing']);print(s['means'])
    for k in arms:
        print(k,*(s[k][d][x]['num']for d in ('vs_exhaustive','vs_us')for x in ('stage1_hit1','stage1_hit4','stage2_exact1','stage2_hit4')),s[k]['top1_tm'])
    export('../dev54_tm1_summary.json',out)
    export('../dev54_tm1_results.json',dict(**out,queries=rows))
if __name__=='__main__':main()
