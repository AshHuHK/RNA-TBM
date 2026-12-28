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

def operators(prefix=''):
    xs=read(prefix+'ops_times.jsonl')
    assert len(xs)==(32 if prefix else 64)
    detail=[]
    totals=[]
    for w in ((4,) if prefix else (1,4)):
        for op in ('Op-A','Op-B'):
            data=[x for x in xs if x['op']==op and x['workers']==w]
            out={'op':op,'workers':w}
            for phase,n in [('cold',3),('warm',5)]:
                aa=paired(data,'direct',phase,n)
                bb=paired(data,'cached',phase,n)
                for i,(a,b) in enumerate(zip(aa,bb)):
                    assert (a['order'],b['order'])==(i%2,1-i%2)
                    assert [y['check'] for y in a['measurements']]==[y['check'] for y in b['measurements']]
                build=md(x['build_s'] for x in bb)
                out[phase+'_build_s']=build
                for k in (1,2,8):
                    a=[x['measurements'][k-1]['elapsed'] for x in aa]
                    b=[x['measurements'][k-1]['elapsed'] for x in bb]
                    c=[y+x['build_s'] for x,y in zip(bb,b)]
                    wall0=[y+x.get('ready_s',0) for x,y in zip(aa,a)]
                    wall1=[y+x.get('ready_s',0) for x,y in zip(bb,b)]
                    hot=md(i/j for i,j in zip(a,b))
                    incl=md(i/j for i,j in zip(a,c))
                    wall=md(i/j for i,j in zip(wall0,wall1))
                    detail.append(dict(op=op,workers=w,phase=phase,visits=k,orig_s=md(a),cached_s=md(b),
                               build_s=build,cache_plus_build_s=md(c),access_ratio=hot,incl_build_ratio=incl,
                               wall0_s=md(wall0),wall1_s=md(wall1),wall_ratio=wall))
                    if phase=='warm' and k==8:
                        diff=(md(a)-md(b))/8
                        out.update(direct_s=md(a)/8,gather_s=md(b)/8,hot=hot,with_build=incl,
                                   break_even=math.ceil(build/diff) if diff>0 else None)
                    if phase=='cold':out['cold'+str(k)]=wall
            out['pass_speed']=out['hot']>=2 and (op!='Op-B' or out['with_build']>=1.25)
            out['max_rss_upper_mib']=max(x['rss_upper_kib']for x in data)/1024
            totals.append(out)
    tsv(prefix+'ops_detail.tsv',detail)
    tsv(prefix+'ops_summary.tsv',totals)
    return totals

def distribution(ls):
    return [float(y) for y in np.percentile(ls,[50,95])]
def len_group(L):
    return 'le32' if L<=32 else '33_128' if L<=128 else '129_256' if L<=256 else 'gt256'

def query_panels(data):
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
            if k1=='B':
                assert dp['calls']==dp['first']+dp['no_first']+dp['no_edges']
                assert dp['first']==dp['second']+dp['fixed']+dp['no_second']
            wins=sum(z>1 for z in speed)
            gate=(md(speed)>=1.3 and wins>=4 and cold1/cold0<=1.1 and allstats['p95_ratio']<=1.10
                  if k1=='B' else md(speed)>=2 and allstats['p95_ratio']<=1)
            totals.append(dict(workers=w,pair=k0+k1,warm_ref=md(t['batch_s']for t in a),
                          warm_new=md(t['batch_s']for t in b),speed=md(speed),wins=wins,
                          cold_ref=cold0,cold_new=cold1,cold_ratio=cold1/cold0,
                          p50_ref=allstats['p50_ref'],p50_new=allstats['p50_new'],
                          p95_ref=allstats['p95_ref'],p95_new=allstats['p95_new'],
                          p95_ratio=allstats['p95_ratio'],pass_speed=gate,scanned=allstats['scanned'],
                          peak_rss_upper_mib=max(r['rss_upper_kib']for r in rows)/1024,
                          warm_build_s=b[0]['build_s'],warm_unit_s=b[0]['unit_s'],
                          **{k:dp[k] for k in ('calls','no_edges','no_first','first','fixed','no_second','second')}))
    if len(totals)==4:
        tsv('query_summary.tsv',totals)
        tsv('query_buckets.tsv',results)
        tsv('query_detail.tsv',details)
        tsv('per_key.tsv',points)
    return totals,results

if __name__=='__main__':
    for x in operators():print(x)
    if (W/'parity_shared_Op-B.json').is_file():
        for x in operators('shared_'):print('shared',x)
    if (W/'query_times.jsonl').is_file():
        q,b=query_panels(read('query_times.jsonl'))
        for x in q:print(x)

