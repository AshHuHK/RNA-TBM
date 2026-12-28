"""Before scheduling trials, use equal query work in all four process counts."""
from windows import *
from ultra_rtbm.assets import Assets
from ultra_rtbm import _infernal
import statistics as st
from collections import defaultdict
import re

orders=((16,8,4,1),(1,4,8,16),(4,16,1,8),(8,1,16,4))
def sample(assets,entries,size,rep):
    root=W/'calibration'/str(rep)/str(size)
    root.mkdir(parents=True)
    tasks=[]
    for i in range(0,len(entries),size):
        label='b%02d'%(i//size)
        f=root/(label+'.fa')
        _infernal.make_fa(f,entries[i:i+size])
        cmd=[assets.RB/'cmscan','--cpu','0','--noali','--rfam','--cut_ga','--toponly','--tblout',
             root/(label+'.tbl'),assets.M/'rfam/Rfam.cm',f]
        tasks.append((label,cmd,root/(label+'.log')))
    result=_infernal.execute(tasks,4)
    save(root/'commands.json',result)
    assert result['peak_children_threads']<=4 and len(result['log'])==len(tasks)
    full=0.
    observed=[]
    hit=[]
    for label,args,log in tasks:
        text=log.read_text()
        assert text.strip().endswith('[ok]')
        observed.extend(re.findall(r'^Query:\s+(\S+)',text,re.M))
        for h,m,s in re.findall(r'Elapsed:\s+(\d+):(\d+):([\d.]+)',text):
            full+=3600*int(h)+60*int(m)+float(s)
        for line in log.with_suffix('.tbl').read_text().splitlines():
            if line and not line.startswith('#'):hit.append(line.split()[:17])
    assert observed==[k for k,_ in entries]
    row=dict(rep=rep,size=size,processes=len(tasks),keys=len(entries),seconds_sum=sum(t['seconds'] for t in result['log']),
             scan_wall_s=result["wall_s"],reported_key_elapsed=full,
             canonical_sha256=hashlib.sha256(json.dumps(hit,sort_keys=True).encode()).hexdigest(),
             peak_threads=result['peak_children_threads'])
    append("rfam_calib.jsonl",row)
    print(rep,size,row['processes'],round(row['seconds_sum'],4),round(row['scan_wall_s'],4),flush=True)
    return row

def main():
    assets=Assets()
    assets.rfam('dev240')
    _,seqs=_infernal.panel(assets,'dev240')
    subset=sorted(seqs.items(),key=lambda q:len(q[1]))[:64]
    assert max(map(lambda x:len(x[1]),subset))<100
    meta=dict(rule="64 shortest dev240 records, ties by original position, contiguous equal-work groups. Four slots, cyclic balanced orders, fixed DB and flags.", 
              keys=[k for k,s in subset],lengths=[len(s)for k,s in subset],orders=orders,
              method="Difference of summed child wall times versus 4 launches (size 16), divided by extra launches. Includes fork, filesystem contention, process I/O and parent polling. Wall times include idle tail. Log durations only diagnostic.")
    save(W/'calib_panel.json',meta)
    table=[sample(assets,subset,k,i) for i,order in enumerate(orders) for k in order]
    assert len({t['canonical_sha256'] for t in table})==1
    met={}
    for size in [1,4,8,16]:
        rows=[z for z in table if z['size']==size]
        delta=[(r['seconds_sum']-next(u['seconds_sum'] for u in table if u['rep']==r['rep'] and u['size']==16))/(r['processes']-4) for r in rows] if size!=16 else []
        met[size]=dict(n_processes=64//size,sum_median_s=st.median(x['seconds_sum']for x in rows),
                       wall_median_s=st.median(x['scan_wall_s']for x in rows),extra_s_per_process=delta,
                       marginal_median_s=st.median(delta) if delta else None)
    slopes=[]
    for rep in range(len(orders)):
        rows=[r for r in table if r['rep']==rep]
        slopes.append(st.linear_regression([r['processes']for r in rows],[r['seconds_sum']for r in rows]).slope)
    meta.update(rows=table,metrics=met,slopes=slopes,median_slope_s=st.median(slopes),projected_65_extra_per_four_s=st.median(slopes)*65/4)
    save(W/'rfam_overhead_calib.json',meta)
    print('slope',meta['median_slope_s'],'seconds per launch',flush=True)
if __name__=='__main__':
    with locked('rfam-calibration'):main()
