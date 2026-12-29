"""One legal query. Supply an initialized Search and (for multimodal arms) a frozen PairRidge."""
import isolation
from geometry import Search,distinct
from frozen import PairRidge
from common import require
from search3d_v2 import perf_counter
import numpy as np

def G0(search):return search.G0()
def G1(search,raw=False):return search.G1(raw)
def check(search,model):
    require(isinstance(model,PairRidge)and model.legal==search.legal,'legal mismatch')
    require(search.bank.ids==model.a.ids,'bank mismatch')
    x=model.f['x'].astype('f')
    require(len(search.q[2])==len(x) and np.array_equal(x,search.q[0]),'unpaired rank1 geometry')
    require(not any(isolation.calls.values()),'legacy sentinel tripped')
def score(search,model,js,pool,nw=None):
    require(len(js)==20,'legal pool exhausted: insufficient unique candidates',len(js))
    provided={j:search.mapping(j,pool[j])for j in js}
    result=model.score(js,provided,nw)
    require(not any(isolation.calls.values()),'legacy sentinel tripped')
    return result
def R1(search,model):
    start=perf_counter()
    check(search,model)
    r=search.refine('R1')
    out=score(search,model,r['top'],r['pool'])
    return dict(**out,continuation=r['continuation'],elapsed_with_screen_s=search.coarse_s+perf_counter()-start)
def mix(search,s10):
    keys=search.bank.keys
    require(len(s10)==10 and distinct(s10,keys,10)==s10 and search.legal.issuperset(s10),'S10')
    r=search.refine('R2',occupied=s10)
    g10=r['top']
    require(len(g10)==10,'pool exhausted after S10',len(g10))
    missing=[j for j in s10 if j not in r['pool']]
    t=perf_counter()
    extra=search.replay(missing,'R2_missing_S10')if missing else {}
    elapsed=perf_counter()-t
    js=[j for pair in zip(s10,g10)for j in pair]
    require(js==distinct(js,keys,20),'R2 collision')
    return js,{**r['pool'],**extra},dict(S10=s10,G10=g10,extra_s10=missing,extra_s10_s=elapsed,continuation=r['continuation'])
def R2(search,model):
    start=perf_counter()
    check(search,model)
    order,nw=model.seq()
    s10=distinct(order,search.bank.keys,10)
    js,pool,log=mix(search,s10)
    out=score(search,model,js,pool,nw)
    return dict(**out,**log,elapsed_with_screen_s=search.coarse_s+perf_counter()-start)
def R3(search,model,panel,fixed_rows,detached_legacy_maps):
    # Caller supplies an authorized, detached R0 record. No T2 filesystem access.
    start=perf_counter()
    require(panel=='POST22_47' and model.a.model=='T5b','R3 panel')
    check(search,model)
    js=list(map(int,fixed_rows))
    require(len(js)==20 and distinct(js,search.bank.keys,20)==js and search.legal.issuperset(js),'fixed R0 candidates')
    require(set(detached_legacy_maps)==set(js),'R0 map identifiers')
    pool=search.replay(js,'R3_fixed')
    v2=score(search,model,js,pool)
    old=model.score(js,detached_legacy_maps)
    require(v2['candidates']==old['candidates']==js and not any(isolation.calls.values()),'ablation')
    return dict(v2=v2,legacy=old,elapsed_with_screen_s=search.coarse_s+perf_counter()-start)
