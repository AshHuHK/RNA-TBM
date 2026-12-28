"""M2 dev-only baseline. Extract allowlisted functions from hash-pinned source.
No top-level code or imports from upstream modules are executed.
The common runner uses the baseline for A, with isolated substitutions for B.
"""
import datetime as dt, hashlib, json, math
from pathlib import Path
import numpy as np
from .assets import digest, load, now, sha
from collections import defaultdict
from types import ModuleType
import ctypes as ct
import ast
from functools import lru_cache

def source(assets,name):
    M,TBM,manifest=assets.M,assets.TBM,assets.m1
    path=(M if name.startswith("M2/") else TBM)/name.split('/',1)[1]
    raw=path.read_bytes()
    assert hashlib.sha256(raw).hexdigest()==manifest['source_hashes'][name],name
    return raw.decode()

def definitions(assets,env,name,names,constants=(),replace=()):
    code=source(assets,name)
    for old,new in replace:
        assert code.count(old)==1,old
        code=code.replace(old,new)
    nodes=[]
    for node in ast.parse(code).body:
        if isinstance(node,ast.FunctionDef) and node.name in names.split():
            nodes.append(node)
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in constants:
            nodes.append(node)
    assert len(nodes)==len(names.split())+len(constants),name
    exec(compile(ast.Module(nodes,type_ignores=[]),name,'exec'),env)

def section(assets,name,start,end):
    code=source(assets,name)
    i=code.index(start)
    return code[i:code.index(end,i)]

def read_panel(assets):
    PROJ,M=assets.PROJ,assets.M
    qs=load(PROJ/'dev60_manifest.json')['queries']
    ref=load(M/'reranker_refit/dev_queries.json')
    dev={r['template_id']:r for r in ref}
    assert len(qs)==len(dev)==60
    for q in qs:
        r=dev[q['key']]
        assert all(q[f]==r[f] for f in ('pdb','row','seq','seq_sha256','query_cutoff','query_date'))
        assert q['L']==len(q['seq'])==r['length']
        assert q['seq_sha256']==sha(q['seq'])
    return qs

def engine(assets):
    M,AUD,PROJ,manifest=assets.M,assets.AUD,assets.PROJ,assets.m1
    e=ModuleType('dev60')
    e.__dict__.update(np=np,dt=dt,math=math,lru_cache=lru_cache,defaultdict=defaultdict,sha=sha,
                      M2ROOT=M,hashlib=hashlib,Path=Path)
    e.G=ModuleType('tbm_geometry_ext')
    e.G.__dict__.update(np=np,math=math)
    definitions(assets,e.G.__dict__,'TBM/tbm_geometry_ext.py','extract_stem_blocks stem_skeleton_corridor_bonus')
    e.M=ModuleType('tbm_metrics')
    definitions(assets,e.M.__dict__,'TBM/tbm_metrics.py','rna_tm_d0')
    so=AUD/'affine_ref.so'
    assert digest(so)==manifest['source_hashes']['audit/affine_ref.so']
    e.dp=ct.CDLL(str(so)).affine
    e.dp.argtypes=[ct.c_int]*3+[ct.c_char_p]*2+[ct.c_void_p]*2+[ct.c_float]*3+[ct.c_void_p]
    e.dp.restype=ct.c_float
    e.params=load(M/'reranker_refit/LOCKED.json')['grid_choice']
    assert e.params==manifest['locked_grid_choice']
    e.model=load(M/'reranker_refit/pairridge.json')
    e.assets=assets
    e.Q=read_panel(assets)
    # Exact M2 reason bit construction. Only the two paths are changed.
    e.load=lambda p:load(M/p)
    e.R=Path('reranker_refit')
    init=section(assets,'M2/engine.py',"A=load('meta/input_pool.json')",'def reasons(')
    init=init.replace("np.load('pool/observed.npy'","np.load(M2ROOT/'pool/observed.npy'")
    exec(compile(init,'M2/engine.py:29-49','exec'),e.__dict__)
    del e.load
    e.rows=np.flatnonzero((e.reject==0)&~e.devdeny)
    assert len(e.rows)==7695
    # The numeric upstream IDs are retained. No mixed ID table is accessed.
    ui=load(PROJ/'dev2171_uid_map.json')
    e.S={int(k):v for k,v in ui['uid_to_seq'].items()}
    e.uid={v:k for k,v in e.S.items()}
    authorized=set(e.units[e.rows])|{q['uid'] for q in e.Q}
    assert len(e.uid)==len(e.S)==len(authorized)==2171 and set(e.S)==authorized
    assert all(e.S[e.units[j]]==e.A[j]['seq'] for j in e.rows)
    h=np.load(PROJ/'dev2171_ri.npy',mmap_mode='r',allow_pickle=False)
    with np.load(PROJ/'dev2171_ri_pool.npz',allow_pickle=False) as z:
        ids=z['auth_uids']
        off=z['off']
        assert list(ids)==ui['auth_uids']
        e.H={u:h[off[i]:off[i+1]] for i,u in enumerate(ids)}
        assert all(e.H[k].shape==(len(s),1280) for k,s in e.S.items())
        e.means=np.full((max(e.S)+1,1280),np.nan,'f')
        e.maxes=e.means.copy()
        e.means[ids]=z['means']
        e.maxes[ids]=z['maxes']
    fam={int(k):v for k,v in load(PROJ/'dev2171_rfam_pp.json')['hits'].items()}
    assert set(fam)<=authorized and sum(map(len,fam.values()))==648
    e.family=lambda:fam
    definitions(assets,e.__dict__,'M2/engine.py',
        'nw align matrix unit reasons pp_rows edges pair2d prep retrieve tplgraph pre_u pre corridor pairmap views safe direct features medoid feature_score',
        replace=[("np.load('prior/mono/'+sha(s)+'.npz'","np.load(M2ROOT/('prior/mono/'+sha(s)+'.npz')")])
    definitions(assets,e.__dict__,'M2/compact.py','arrays orthogonal confidence fill serialize',('FIELDS','ALPH','VERSION'))
    definitions(assets,e.__dict__,'M2/pack.py','nominate rank chosen')
    # Retain the exact statement order, dev eligibility, and checks in the original functions.
    classify=section(assets,'M2/classify.py','def alignall(a):',' f=work/')
    classify=classify.replace(' t0=time.time()\n','').replace('prep(a,False','prep(a,True')
    classify+=' return q,z\n'
    exec(compile(classify,'M2/classify.py:10-36','exec'),e.__dict__)
    pack='def finish(a,z,reused=None):\n n=a["L"]\n'
    pack+=section(assets,'M2/pack.py',' q=prep(a,False',' path=Path(').replace('prep(a,False','prep(a,True')
    # The upstream date-source file is outside the input whitelist. Do not fabricate provenance.
    pack+=section(assets,'M2/pack.py',' data=arrays(',' serialize(path,data)').replace("tpl_date_sources=tpl_dates[t['pdb']]['tpl_date_sources'],","")
    pack+=section(assets,'M2/pack.py',' legal=np.flatnonzero(',' serialize(evidence,z)')
    pack+=' return z,data,hits\n'
    pack=pack.replace("q=prep(a,True,params['alpha'])",
                      "q=prep(a,True,params['alpha']) if reused is None else reused")
    assert pack.count('if reused is None')==1
    exec(compile(pack,'M2/pack.py:42-71','exec'),e.__dict__)
    for q in e.Q:
        assert e.uid[q['seq']]==q['uid']
        js=np.flatnonzero(e.reasons(q,True)==0)
        us=np.unique(e.units[js])
        assert js.tolist()==q['eligible_rows'] and us.tolist()==q['eligible_uids']
        assert q['mode0_cells']==q['L']*sum(len(e.S[u]) for u in us)
        assert q['chain_cells']==int(q['L']*e.lens[js].sum())
    assert sum(len(q['eligible_rows'])for q in e.Q)==70773
    assert sum(len(q['eligible_uids'])for q in e.Q)==19728
    return e

def ledger(q,z,hits):
    rows=z['nominated_rows'].tolist()
    return dict(key=q['key'],query_cutoff=q['query_cutoff'],eligible_rows=z['eligible_rows'].tolist(),
                retrieval_rows=z['retrieval_rows'].tolist(),nominations=rows,normalization=rows,
                medoid=rows,scored=rows,top=z['selected_rows'].tolist(),
                std_le95=z['nominated_rows'][z['nominated_tier']==1].tolist(),
                high_id=z['nominated_rows'][z['nominated_tier']==2].tolist(),hits=hits)

def full(e,a,directory,reuse=False):
    t=now()
    q,z=e.alignall(a)
    t1=now()
    root=Path(directory)/str(a['row'])
    tmp=root.with_suffix('.work.npz')
    np.savez_compressed(tmp,**z)
    with np.load(tmp,allow_pickle=False) as f:
        z=dict(f)
    tmp.unlink()
    t2=now()
    z,data,hits=e.finish(a,z,q if reuse else None)
    t3=now()
    meta=ledger(a,z,hits)
    e.serialize(root.with_suffix('.npz'),data)
    e.serialize(root.with_suffix('.evidence.npz'),z)
    root.with_suffix('.json').write_text(json.dumps(meta,sort_keys=True,allow_nan=False)+'\n')
    t4=now()
    return dict(seconds=t4-t,classify_s=t1-t,intermediate_s=t2-t1,pack_s=t3-t2,write_s=t4-t3,
                zero_edge=not len(q['e'][0]),edges=len(q['e'][0]),n_std=min(8,len(meta['std_le95'])),
                n_high=min(4,len(meta['high_id'])),n_nom=len(meta['nominations']),scanned=len(q['js']))
