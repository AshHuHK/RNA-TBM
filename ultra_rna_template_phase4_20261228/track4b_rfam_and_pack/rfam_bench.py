"""Same installed version on both arms. Run the CLI directly in a new interpreter."""
from windows import *
import csv,statistics as st
from collections import Counter

names=('hit17.tsv','canonical.json','projection.json','dev2171_projection.json')
def run(panel,n,schedule,rep,pos):
    folder=W/'rfam_runs'/panel/f'w{n}'/str(rep)/schedule
    folder.mkdir(parents=True)
    cmd=[site/'bin/ultra-tbm','rfam','--workers',str(n),'--panel',panel,'--mode','exact',
         '--schedule',schedule,'--out-dir',folder]
    with (folder/'console.log').open('w') as log:
        start=utc()
        t=time.perf_counter()
        subprocess.run(cmd,cwd=W/'offline/empty',env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        total=time.perf_counter()-t
    path,=folder.glob('*/run_manifest.json')
    root=path.parent
    report=read(path)
    commands=read(root/'commands.json')
    expected=69 if panel=='dev240' else 22
    assert report['schedule']==schedule
    assert report['stats']['batches']==(expected if schedule=='dynamic' else n)
    assert report['stats']['empty']==(172 if panel=='dev240' else 35)
    actual={f:digest(root/f) for f in names}
    assert report['outputs']==actual
    assert all(g['peak_children_threads']<=n for g in commands.values())
    assert all(c['returncode']==0 and c['threads']==1 for g in commands.values() for c in g['log'])
    children=commands['scan']['log']
    assert len(children)==report['stats']['batches']
    if schedule=='dynamic':
        seen=Counter(k for r in children for k in r['keys'])
        assert seen==Counter(read(root/'canonical.json')['order'])
        assert all('-Z' not in r['cmd'] and r['cmd'][1:7]==['--cpu','0','--noali','--rfam','--cut_ga','--toponly'] for r in children)
    row=dict(arm=schedule,panel=panel,n=n,rep=rep,pos=pos,utc=start,wall_s=total,
             scan_s=report['stages_s']['scan'],fetch_s=commands['fetch']['wall_s'],align_s=commands['align']['wall_s'],
             aggregate_child_s=sum(r['seconds']for r in children),verify_s=report['stages_s']['verify'],
             launch_count=len(children),peak_children=report['stats']['max_children'],
             peak_rss_kib=max(r['max_rss_kib']for r in children),empty=report['stats']['empty'],
             run=str(root.relative_to(W)),hashes=actual)
    append("rfam_runs.jsonl",row)
    print(panel,n,rep,schedule,round(total,3),round(row['scan_s'],3),len(children),flush=True)
    return row
def check(rows):
    ref=W/rows[0]['run']
    for row in rows:
        assert row['hashes']==rows[0]['hashes']
        for k in names:assert (W/row['run']/k).read_bytes()==(ref/k).read_bytes()
def main():
    for panel in ("dev240","dev60"):
        for rep in range(3):
            with locked(f"rfam-{panel}-w4-pair{rep}"):
                arms=("static","dynamic")[::1 if rep%2==0 else -1]
                check([run(panel,4,s,rep,i) for i,s in enumerate(arms)])
    for panel in ("dev60","dev240"):
        with locked(f"rfam-{panel}-w1"):
            check([run(panel,1,s,0,i)for i,s in enumerate(("static","dynamic"))])
def reduce():
    rows=list(map(json.loads,(W/'rfam_runs.jsonl').read_text().splitlines()))
    assert len(rows)==16
    d={}
    expanded=[]
    for panel in ('dev240','dev60'):
        group=[r for r in rows if r['panel']==panel]
        check(group)
        static,dynamic=([r['wall_s']for r in group if r['n']==4 and r['arm']==k]for k in ('static','dynamic'))
        assert len(static)==len(dynamic)==3
        ratios=[x/y for x,y in zip(static,dynamic)]
        d[panel]=dict(static_s=static,dynamic_s=dynamic,ratios=ratios,speedup=st.median(ratios),
                      ratio_of_medians=st.median(static)/st.median(dynamic),wins=sum(v>1 for v in ratios),
                      hashes=group[0]['hashes'],empty=group[0]['empty'],equal_runs=len(group))
        for r in group:
            root=W/r['run']
            for b in read(root/'commands.json')['scan']['log']:
                log=root/(b['label']+'.log')
                keys=[line.split()[1]for line in log.read_text().splitlines() if line.startswith('Query:')]
                if r['arm']=='dynamic':assert keys==b['keys']
                expanded.append(dict(panel=panel,workers=r['n'],schedule=r['arm'],rep=r['rep'],batch=b['label'],
                    n=len(keys),keys=','.join(keys),seconds=b['seconds'],start_s=b.get('start_s',''),
                    end_s=b.get('end_s',''),rss_kib=b['max_rss_kib'],rc=b['returncode'],threads=b['threads']))
    for name,records in [('rfam_runs',rows),('rfam_batches',expanded)]:
        with (W/(name+'.tsv')).open("w") as f:
            w=csv.DictWriter(f,fieldnames=records[0].keys(),delimiter='\t',lineterminator='\n')
            w.writeheader()
            w.writerows(records)
    d['passed']=d['dev240']['speedup']>=1.2 and d['dev240']['wins']>=2 and 1/d['dev60']['speedup']<=1.05
    save(W/'rfam_metrics.json',d)
    print(d)
if __name__=='__main__':
    if len(sys.argv)==1:main()
    with locked('rfam-audit'):reduce()
