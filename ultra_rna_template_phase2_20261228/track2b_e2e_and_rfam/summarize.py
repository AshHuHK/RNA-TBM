"""Reduce paired timings without dropping slow or short cases."""
from common import *
from collections import Counter
from statistics import median as md
import csv

def read(name):
    return [json.loads(line) for line in (W/name).read_text().splitlines()]

def tsv(name,rows):
    with open(W/name,'w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=list(rows[0]),delimiter='\t',lineterminator='\n')
        wr.writeheader()
        wr.writerows(rows)
def paired(xs,kind,phase,n):
    a=sorted([x for x in xs if x['kind']==kind and x['phase']==phase],key=lambda x:x['rep'])
    assert [x['rep'] for x in a]==list(range(n))
    return a

def distribution(ls):
    return [float(y) for y in np.percentile(ls,[50,95])]
def len_group(L):
    return 'le32' if L<=32 else '33_128' if L<=128 else '129_256' if L<=256 else 'gt256'

def query_panels(data,prefix=''):
    totals=[]
    details=[]
    points=[]
    results=[]
    for r in data:
        common=dict(workers=r['workers'],phase=r['phase'],rep=r['rep'],order=r['order'],kind=r['kind'])
        details.append(dict(**common,start=r['start'],ready_s=r['ready_s'],batch_s=r['batch_s'],
                       wall_s=r['wall_s'],rss_upper_mib=r['rss_upper_kib']/1024,
                       geom_build_s=r['build_s'],unit_build_s=r['unit_s'],
                       geom_bytes=r['bytes'],unit_bytes=r['unit_bytes']))
        for q in r['queries']:
            points.append(dict(**common,index=q['index'],key=q['key'],L=q['L'],bucket=len_group(q['L']),
                          pairs=q['pairs'],uids=q['uids'],seconds=q['seconds'],zero_edge=int(q['zero_edge']),
                          edges=q['edges'],scanned=q['scanned'],n_std=q['n_std'],n_high=q.get('n_high',''),
                          n_nom=q['n_nom'],**{k:q.get(k,'') for k in ('classify_s','intermediate_s','pack_s','write_s')},
                          **{k:q['dp'].get(k,0) for k in ('calls','first','no_edges','no_first','no_second','fixed','second')}))
    for w in (1,4):
        for k0,k1 in ('AB','SC'):
            rows=[r for r in data if r['workers']==w and r['kind'] in (k0,k1)]
            if len(rows)!=18:continue
            a=paired(rows,k0,'warm',5)
            b=paired(rows,k1,'warm',5)
            c=paired(rows,k0,'cold',3)
            d=paired(rows,k1,'cold',3)
            for block in (a,b,c,d):
                for row in block:
                    qs=row['queries']
                    assert len(qs)==60 and sum(v['pairs']for v in qs)==70773
                    assert sum(v['uids']for v in qs)==19728 and sum(v['cells']for v in qs)==603032992
                    assert sum(v['nw_cells']for v in qs)==130192756
                    assert all(v['index']==i for i,v in enumerate(qs))
            for aa,bb in ((a,b),(c,d)):
                assert all((s['order'],t['order'])==(i%2,1-i%2) for i,(s,t) in enumerate(zip(aa,bb)))
            speed=[x['batch_s']/y['batch_s']for x,y in zip(a,b)]
            cold0=md(x['wall_s']for x in c)
            cold1=md(y['wall_s']for y in d)
            ref=a[0]['queries']
            buckets={'all':list(range(60))}
            for buck in ('le32','33_128','129_256','gt256'):
                buckets[buck]=[i for i,q in enumerate(ref) if len_group(q['L'])==buck]
            buckets['zero_edge']=[i for i,q in enumerate(ref) if q['zero_edge']]
            buckets['short_std8']=[i for i,q in enumerate(ref) if q['n_std']<8]
            if k0=='A':
                buckets['short_high4']=[i for i,q in enumerate(ref) if q['n_high']<4]
                buckets['empty_high']=[i for i,q in enumerate(ref) if q['n_high']==0]
            else:
                buckets['under20']=[i for i,q in enumerate(ref) if q['n_nom']<20]
            for tag,ids in buckets.items():
                vals=lambda seq:[q['queries'][i]['seconds']for q in seq for i in ids]
                qms=lambda seq:[md(q['queries'][i]['seconds']for q in seq) for i in ids]
                v0,v1=vals(a),vals(b)
                stats=dict(workers=w,branch=k0+k1,bucket=tag,queries=len(ids),
                           chains=sum(ref[i]['pairs']for i in ids),scanned=sum(b[0]['queries'][i]['scanned']for i in ids),
                           p50_ref=None,p50_new=None,p95_ref=None,p95_new=None,p95_ratio=None,
                           median_query_speed=None,ratio_p95_of_key_medians=None,slower_keys=0)
                if ids:
                    xm,ym=qms(a),qms(b)
                    x,y=distribution(v0),distribution(v1)
                    stats.update(p50_ref=x[0],p50_new=y[0],p95_ref=x[1],p95_new=y[1],
                                 p95_ratio=y[1]/x[1],median_query_speed=md(u/v for u,v in zip(xm,ym)),
                                 ratio_p95_of_key_medians=distribution(ym)[1]/distribution(xm)[1],
                                 slower_keys=sum(int(x<y)for x,y in zip(xm,ym)))
                if tag=='all':allstats=stats
                results.append(stats)
            dp=sum((Counter(q['dp']) for q in b[0]['queries']),Counter())
            if k1 in 'BC':
                assert dp['calls']==dp['first']+dp['no_first']+dp['no_edges']
                assert dp['first']==dp['second']+dp['fixed']+dp['no_second']
            wins=sum(z>1 for z in speed)
            threshold=3.5 if k1=='B' else 10 if w==1 else 8
            gate=md(speed)>=threshold and cold1<=cold0 and allstats['p95_ratio']<=1.
            totals.append(dict(workers=w,pair=k0+k1+'2',warm_ref=md(t['batch_s']for t in a),
                          warm_new=md(t['batch_s']for t in b),speed=md(speed),wins=wins,threshold=threshold,
                          ratio_of_medians=md(x['batch_s']for x in a)/md(x['batch_s']for x in b),
                          warm_ratios=','.join(f'{s:.6f}' for s in speed),
                          setup_s=b[0]['total_s'],graph_s=b[0]['graph_s'],
                          cold_pairs=md(p['wall_s']/q['wall_s']for p,q in zip(c,d)),
                          cold_ref=cold0,cold_new=cold1,cold_ratio=cold1/cold0,
                          p50_ref=allstats['p50_ref'],p50_new=allstats['p50_new'],
                          p95_ref=allstats['p95_ref'],p95_new=allstats['p95_new'],
                          p95_ratio=allstats['p95_ratio'],pass_speed=gate,scanned=allstats['scanned'],
                          peak_rss_upper_mib=max(r['rss_upper_kib']for r in rows)/1024,
                          warm_build_s=b[0]['build_s'],warm_unit_s=b[0]['unit_s'],
                          **{k:dp[k] for k in ('calls','no_edges','no_first','first','fixed','no_second','second')}))
    if len(totals)==4 or prefix:
        tsv(prefix+'query_summary.tsv',totals)
        tsv(prefix+'query_buckets.tsv',results)
        tsv(prefix+'query_detail.tsv',details)
        tsv(prefix+'per_key.tsv',points)
    return totals,results


def rfam():
    import rfam_exact as rf
    xs=read('rfam_times.jsonl')
    assert len(xs)==16
    totals=[]
    for name in ('dev60','dev240'):
        fa,seqs=rf.panel(name)
        p=[x for x in xs if x['panel']==name]
        assert len(p)==8 and [x['cpu']for x in p[:2]]==[1,0]
        assert all(x['phase']=='serial_check' for x in p[:2])
        lead=p[0]
        assert lead['max_child_threads']==2 and p[1]['max_child_threads']==1
        for x in p:
            d=W/'rfam'/x['stage']
            data=load(d/'canonical.json')
            assert data['order']==list(seqs)
            assert all(len(v)==17 for v in data['hit17'])
            assert digest(d/'canonical.json')==x['sha256']==lead['sha256']
            assert digest(d/'hit17.tsv')==x['hit17_sha256']==lead['hit17_sha256']
            ids,errors=rf.check_projection(seqs,data)
            assert sorted(ids)==sorted(load(d/'projection.json')['ids']) and not errors and not x['projection_errors']
            assert x['max_scan_threads']==x['max_align_threads']==x['cpu']+1
            assert x['max_child_threads']<=(x['cpu']+1)*x['n']
            for group in load(d/'commands.json').values():
                assert all(q['returncode']==0 for q in group['log'])
        aa,bb=[[x for x in p[2:]if x['n']==n]for n in [1,4]]
        assert all((a['rep'],b['rep'],a['order'],b['order'])==(k,k,k%2,1-k%2) for k,(a,b)in enumerate(zip(aa,bb)))
        s=[a['wall_s']/b['wall_s']for a,b in zip(aa,bb)]
        def mid(key):return [md(x[key] for x in rows)for rows in (aa,bb)]
        a,b=mid('wall_s')
        out=dict(panel=name,n_seqs=len(seqs),nt=sum(map(len,seqs.values())),n_hits=lead['n_hits'],
                 hit_seqs=lead['hit_seqs'],accessions=lead['accessions'],
                 serial_one_s=p[0]['wall_s'],serial_zero_s=p[1]['wall_s'],
                 serial_threads=p[0]['max_child_threads'],single_threads=p[1]['max_child_threads'],
                 max_threads_4w=max(x['max_child_threads']for x in bb),wall_1w=a,wall_4w=b,
                 paired_median=md(s),ratio_of_medians=a/b,ratios=s,
                 scan_s=mid('scan_s'),fetch_s=mid('fetch_s'),align_s=mid('align_s'),
                 sha256=lead['sha256'],hit17_sha256=lead['hit17_sha256'],
                 sto_remapped=lead['sto_renumbered'],sto_total=lead['sto_map'],
                 byte_equal=True,projection_errors=0,checks=len(p),pass_speed=md(s)>=2.8 if name=='dev240' else None)
        totals.append(out)
    tsv('rfam_summary.tsv',totals)
    tsv('rfam_detail.tsv',xs)
    return totals

def audit_probe():
    from gpu_probe import G,CM,tbl,compare
    res=load(W/'probe_result.json')
    sub=load(G/'subset.json')
    assert res['build_ok'] and res['elapsed_s']<1800 and res['build_total_s']<=600
    assert len(set(sub['known_hits']))==21 and len(set(sub['first100']))==100
    assert set(sub['known_hits'])|set(sub['first100'])==set(sub['accessions']) and digest(CM)==sub['cm_sha']
    assert not res['go']
    reads=read('probe_times.jsonl')
    assert all(r['rc']==0 and r['gpu_delta_bytes']<=16*2**30 for r in reads)
    for r in reads:
        if r['label'].startswith('scan_gpu'):assert r['gpu']==1
    def stream_lines(f):
        return [l for l in f.read_text().splitlines() if l.strip() and not l.startswith('#')]
    checks=[]
    def extend(a,b):
        d=compare(a,b)
        def overlap(indices):
            def ct(x):return Counter(tuple(t[i]for i in indices)for t in x)
            return sum((ct(a)&ct(b)).values())
        d['same_locus_e']=overlap([0,1,2,3,4,6])
        d['same_locus_trunc']=overlap([0,1,2,3,4,7])
        d['same_locus_trunc_bounds']=overlap([0,1,2,3,4,7,8,9])
        d['truncated_ref']=sum(t[7]!='no'for t in a)
        d['truncated_alt']=sum(t[7]!='no'for t in b)
        return d
    base=tbl(G/'cmscan0.tbl',True)
    gpu0=tbl(G/'refined0/hits.tbl',False)
    def add(k,x,y): checks.append(dict(pair=k,**extend(x,y)))
    for row in res['measurements']:
        i=row['rep']
        s=tbl(G/f'cmscan{i}.tbl',True)
        c=tbl(G/f'cmsearch{i}.tbl',False)
        g=tbl(G/f'refined{i}/hits.tbl',False)
        assert s==base
        full=stream_lines(G/f'candidates{i}.tsv')
        stream=[x for f in (G/f'stream{i}').glob('*.tsv') for x in stream_lines(f)]
        assert sorted(full)==sorted(stream) and len(full)==row['candidates']
        assert len(g)==row['hits']
        add(f'cmscan_vs_search_{i}',s,c)
        add(f'cmscan_vs_gpu_{i}',s,g)
        add(f'cmsearch_vs_gpu_{i}',c,g)
        if i:add(f'gpu_vs_repeat_{i}',gpu0,g)
    if 'matched_search_s' in res:add('same_flags_vs_gpu',tbl(G/'matched0.tbl',False),gpu0)
    tsv('probe_parity.tsv',checks)
    tsv('probe_summary.tsv',res['measurements'])
    tsv('probe_commands.tsv',reads)
    res['parity_counts']=checks
    return res


def dynamic_summary(base):
    from bench_native import expected_hashes,folder
    from bench_dynamic import folder as dispatchdir
    ref=expected_hashes()
    batches=read('dynamic/query_times.jsonl')
    digests=read('dynamic/query_hashes.jsonl')
    assert len(digests)==len(batches)==18
    for x,r in zip(batches,digests):
        assert x['workers']==4 and x['kind']in 'AB'
        assert all(x[k]==r[k]for k in ('phase','kind','workers','rep'))
        assert not r['bad'] and len(r['hashes'])==180
        assert all(ref[f"runs/4/A/{key}"]==s for key,s in r['hashes'].items())
        if x['kind']=='B':assert x['rows']==7695
    for k in ('A','B'):
        paths=sorted(dispatchdir(4,k).iterdir())
        assert len(paths)==180
        for f in paths:
            assert f.read_bytes()==(folder(4,k)/f.name).read_bytes()
            assert digest(f)==ref['runs/4/A/'+f.name]
    totals,bucks=query_panels(batches,'dynamic/')
    assert len(totals)==1
    prim=next(r for r in base if r['pair']=='AB2' and r['workers']==4)
    extra=totals[0]
    for k in ('scanned','calls','first','no_edges','no_first','fixed','no_second','second'):
        assert prim[k]==extra[k]
    # Report imbalance from the original assignment. No measured time is used to set dispatch order.
    imbalance=[]
    for x in read('query_times.jsonl'):
        if x['workers']!=4 or x['kind']not in 'AB' or x['phase']!='warm':continue
        qs=x['queries']
        parts=partitions(4,[q['cells']+5000*q['pairs']for q in qs])
        for j,ids in enumerate(parts):
            imbalance.append(dict(rep=x['rep'],kind=x['kind'],worker=j,keys=len(ids),cells=sum(qs[i]['cells']for i in ids),
                                  uid_cells=sum(qs[i]['nw_cells']for i in ids),seconds=sum(qs[i]['seconds']for i in ids)))
    tsv('dynamic/static_imbalance.tsv',imbalance)
    work=[md(x['seconds']for x in imbalance if x['kind']=='B' and x['worker']==j)for j in range(4)]
    return dict(batches=len(batches),hash_checks=sum(len(x['hashes'])for x in digests),failed_batches=0,
                last_files_byte_equal=360,static_worker_median_s=work,metrics=extra,
                pass_after_dispatch=extra['pass_speed'] and all(x['pass_speed'] for x in base if x is not prim))

def confirm_locks():
    blocks=read('locks_track2b.jsonl')
    stages={x['stage']:x for x in blocks}
    assert len(blocks)==len(stages) and all(x['ok'] and x['lock']==manifest2['timing_lockfile'] for x in blocks)
    assert all(u['end']<v['start'] for u,v in zip(blocks,blocks[1:]))
    def enclosed(stage,start,duration):
        lock=stages[stage]
        def stamp(k):return dt.datetime.fromisoformat(k)
        assert stamp(lock['start'])<=stamp(start) and stamp(start)+dt.timedelta(seconds=duration)<=stamp(lock['end'])+dt.timedelta(milliseconds=5),(lock,start,duration)
    for x in read('probe_times.jsonl'):
        enclosed('2B-3-sm89',x['utc'],x['seconds'])
    for x in read('rfam_times.jsonl'):
        enclosed('2B-2-'+x['panel'],x['start'],x['wall_s'])
    for x in read('query_times.jsonl'):
        branch='AB' if x['kind']in 'AB' else 'SC'
        enclosed(f"query-{branch}-w{x['workers']}",x['start'],x['batch_s'])
    for x in read('dynamic/query_times.jsonl'):
        enclosed("dynamic-query-AB-w4",x['start'],x['batch_s'])
    return blocks

def final():
    assert verify2()==load(W/'verified_inputs.json')
    spec=ROOT/'phase2_discussion/PHASE2_FROZEN_SPEC_v1.md'
    assert digest(spec)=='e97366d021f770b970762b0d9003820ef6737439cde87f047321639d0560d38d'
    query=read('query_times.jsonl')
    h=read('query_hashes.jsonl')
    assert len(query)==len(h)==72
    from bench_native import expected_hashes
    ref=expected_hashes()
    for x,r in zip(query,h):
        assert all(x[k]==r[k]for k in ('phase','kind','workers','rep'))
        k='A' if r['kind']in 'AB' else 'S'
        assert not r['bad'] and len(r['hashes'])==(180 if k=='A' else 60)
        assert all(ref[f"runs/{r['workers']}/{k}/{name}"]==s for name,s in r['hashes'].items())
        if x['kind']in 'BC':assert x['rows']==7695
    q,b=query_panels(query)
    assert len(q)==4
    npass=load(W/'parity_native.json')
    assert npass['passed'] and npass['adversarial']['passed'] and npass['adversarial']['phase1']['passed']
    assert len(npass['adversarial']['phase1']['checks'])==14
    for w in npass['workers']:
        assert w['keys']==60 and w['full_elements']==9754681 and w['std_elements']==540380
        assert len([k for k in w['fields'] if k.startswith('A_B')])==37
        assert all(v['keys']==60 and v['bad']==0 for v in w['fields'].values())
    rs=rfam()
    ps=audit_probe()
    disp=dynamic_summary(q)
    windows=confirm_locks()
    summary=dict(dynamic=disp,phase2_spec=digest(spec),phase2_manifest=digest(mf2),phase1_manifest=digest(MF),
                 native=npass,cpu_speeds=q,rfam=rs,probe=ps,locks=windows,
                 pass_native_parity=npass['passed'],pass_native_speed=all(row['pass_speed'] for row in q),
                 pass_rfam=all(row['byte_equal'] and not row['projection_errors'] for row in rs) and rs[1]['pass_speed'],
                 decision_gpu='NO-GO',snapshot_files=sum(len(x['hashes'])for x in h))
    save(W/'parity_track2b.json',summary)
    for x in q:print(x)
    print('Rfam',summary['pass_rfam'],'GPU',summary['decision_gpu'],'locks',len(windows),'snapshots',summary['snapshot_files'])
if __name__=='__main__':final()

