"""Balanced full 2**5 factorial on an actual on-disk classification per query.
No profiling instrumentation is ever active during the wall-clock trials.
"""
from windows import *
from ultra_rtbm import reference as ref,cache
from ultra_rtbm.assets import Assets
from ultra_rtbm.pack_opt_adapter import PARTS,PackAdapter
from collections import Counter
import csv
import numpy as np

def flags(i):
    return tuple(part for j,part in enumerate(PARTS) if i&(1<<j))
def label(i):return ','.join(flags(i)) or 'off'

@contextmanager
def exclusive(e):
    stack=[]
    ns=Counter()
    calls=Counter()
    original={}
    def bind(fn,name):
        def wrapped(*args,**kwargs):
            t=time.perf_counter_ns()
            stack.append(0)
            try:return fn(*args,**kwargs)
            finally:
                dt=time.perf_counter_ns()-t
                inside=stack.pop()
                if stack:stack[-1]+=dt
                ns[name]+=dt-inside
                calls[name]+=1
        return wrapped
    try:
        for name in ('retrieve','rank','nominate','chosen','views','pre_u','align','corridor','pairmap',
                     'features','medoid','feature_score','arrays','fill'):
            original[name]=getattr(e,name)
            setattr(e,name,bind(original[name],name))
        yield ns,calls
    finally:
        for name,fn in original.items():setattr(e,name,fn)

def key(e,opt,i,a,mode_dir):
    # One genuine classification, including complete candidate maps; no oracle inputs.
    with opt.query(("uid",)):
        q,z=e.alignall(a)
        prepared=dict(opt._h)
        assert opt.misses==len(prepared)==a['n_eligible_uids'] and opt.hits==0
    assert not opt._h and opt._q is None
    p=mode_dir/(str(a["row"])+".work.npz")
    np.savez_compressed(p,**z)
    del z
    expected=Path(mf['reference_baselines']['phase1_A_1w'])
    base=mode_dir/str(a['row'])
    suffix=('.npz','.evidence.npz','.json')
    oracle={s:digest(expected/(str(a['row'])+s)) for s in suffix}
    for j in range(32):
        mask=(i*7+j*13)%32
        options=flags(mask)
        # Each variant reloads the compressed intermediate independently.
        with np.load(p,allow_pickle=False) as z:work=dict(z)
        e.counts.fill(0)
        with opt.query(options,prepared=(q,prepared)):
            with exclusive(e) as (net,calls):
                t=time.perf_counter_ns()
                out,data,hits=e.finish(a,work,q)
                pack=time.perf_counter_ns()-t
            assert e.counts[0]==len(out['nominated_rows'])==calls['pairmap']==calls['pre_u']
            assert calls['align']==3*calls['pairmap']
            if 'uid' in options:assert opt.hits==calls['pre_u'] and not opt.misses
            else:assert opt.hits==0
            row=dict(index=i,key=a['key'],mask=mask,label=label(mask),order=j,pack_ns=pack,
                     exclusive_ns=dict(net),calls=dict(calls),reuse_hits=opt.hits,prepared=len(prepared),
                     residual_ns=pack-sum(net.values()),dp=e.counts.tolist())
        assert row["residual_ns"]>=0
        assert not opt.active and not opt._h and opt._q is None
        meta=ref.ledger(a,out,hits)
        e.serialize(base.with_suffix('.npz'),data)
        e.serialize(base.with_suffix('.evidence.npz'),out)
        base.with_suffix('.json').write_text(json.dumps(meta,sort_keys=True,allow_nan=False)+'\n')
        row['hashes']={s:digest(base.with_suffix(s)) for s in suffix}
        assert row['hashes']==oracle,(a['key'],options,row['hashes'],oracle)
        append('pack_factorial.jsonl',row)
    p.unlink()
    print(utc(),i,a['key'],len(prepared),"32/32",flush=True)

def reduce():
    rows=list(map(json.loads,(W/'pack_factorial.jsonl').read_text().splitlines()))
    assert len(rows)==1920
    totals={}
    for mask in range(32):
        rr=[r for r in rows if r["mask"]==mask]
        assert sorted(r['index']for r in rr)==list(range(60))
        net=Counter()
        counts=Counter()
        for r in rr:
            net.update(r['exclusive_ns'])
            counts.update(r['calls'])
        t=sum(r['pack_ns'] for r in rr)
        assert counts["pairmap"]==1218 and counts["align"]==3654
        totals[mask]=dict(mask=mask,label=label(mask),pack_s=t/1e9,coverage=sum(net.values())/t,
            residual_s=(t-sum(net.values()))/1e9,calls=dict(counts),net_s={k:v/1e9 for k,v in net.items()},
            n_reused=sum(r["reuse_hits"]for r in rr),files=180)
    table=[]
    for k,z in totals.items():
        z['speedup']=totals[0]['pack_s']/z['pack_s']
        table.append({j:v for j,v in z.items() if j not in ['net_s','calls']}|z['net_s'])
    with (W/'pack_factorial.tsv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=table[0].keys(),delimiter='\t',lineterminator='\n')
        wr.writeheader()
        wr.writerows(table)
    effects={}
    for i,part in enumerate(PARTS):
        bit=1<<i
        values=[totals[k]['pack_s']-totals[k|bit]['pack_s'] for k in range(32) if not k&bit]
        effects[part]=dict(mean_saved_s=sum(values)/16,single_s=totals[bit]['pack_s'],
                           all_except_s=totals[31-bit]['pack_s'],factors=values)
    summary=dict(method="Rotating (7*i+13*j) mod 32, each mask once per query. Native CPU m3 replays all nominations independently. Mutually exclusive Python monotonic time excluding z reload and publication. The complete API wall-clock trial includes both.", 
                 n_keys=60,n_masks=32,outputs_verified=5760,summaries=totals,effects=effects,
                 ratio=totals[31]['speedup'],reduction=1-1/totals[31]['speedup'])
    save(W/'profile_pack_factorial.json',summary)
    print('pack',totals[0],totals[31],flush=True)

if __name__=='__main__':
    with locked('pack-independent-factorial'):
        root=W/'factorial_check'
        root.mkdir(exist_ok=True)
        a=Assets()
        a.search()
        e=ref.engine(a)
        cache.attach(e,mf['reference_baselines']['default_mmap_dev'])
        opt=PackAdapter(e)
        for i,item in enumerate(e.Q):key(e,opt,i,item,root)
        reduce()
