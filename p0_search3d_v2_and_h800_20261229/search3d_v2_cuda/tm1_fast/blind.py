"""Pre-registered blind arm runner. Data loader invoked only under the Wave 1C-B launcher."""
from panel import *
import isolation
from frozen import numerics,PairRidge
from common import sha,source,digest
import hashlib,os,pickle,json,resource,importlib.util,traceback
from types import SimpleNamespace
from multiprocessing import get_context
BASE=Path(os.environ['BASE'])
BENCH=BASE/'work_tbm_benchmark_20261228'
P0=BENCH/'trackA_ours_and_3d'
P1=BENCH/'p1_trackA_ours_and_3d'
METHODS=dict(G0='ours_search3d_gpu_unbounded',G1='ours_search3d_v2_gpu',R2='ours_search3d_v2_reranker_mix20',
             R1='ours_search3d_v2_reranker_geom20',R3='ours_search3d_v2_map_ablation')
PANELS={'post22':(47,76417,4966),'val39_cut2021':(39,54730,4966),'val39_prior':(39,86027,7925)}
FINGERPRINT=dict(post22='5dd89fcdc5898df4d439354e0e3d74b728bcc8df35b12443b27d646ec9ff8675',
 val39_cut2021='47539687e9759c9246f63ca64668d89ce29405a6859b60af9dd35c9128053788',
 val39_prior='ec80520c22c2193b99ec115b4c486759c52b96d5d7dca42f65bf807274932d2a')
def read(p):return json.loads(Path(p).read_bytes())
def canon(x):return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def contract():
    path=source('shared_eval_contract.py')
    spec=importlib.util.spec_from_file_location('shared_eval_contract',path)
    mod=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
def rfhash(db):
    def hit(h):return [h[k]for k in ('accession','lo','hi','match_col','pp','bit_score')]+[h.get('tids')]
    return canon({k:{q:[hit(h)for h in r]for q,r in v.items()}for k,v in db.items()if k in ('train','queries')})
def data(panel,arm):
    require(arm in METHODS and panel in PANELS and (arm!='R3'or panel=='post22'),'unregistered arm')
    post=panel=='post22';prior=panel=='val39_prior'
    n,npair,nt=PANELS[panel]
    qfile=source('post22_47_blind_queries.json'if post else 'val39_blind_queries.json')
    lfile=source('legal_rows_by_query.json'if post else 'legal_rows_'+panel+'.json')
    tpl=source('templates_prior_7925.pkl'if prior else 'templates_le2021_4966.pkl')
    shared=source('v05_query_c1_manifest.json'if post else 'v05_val39_manifest.json')
    if int(np.__version__.split('.')[0])<2:
        sys.modules['numpy._core.numeric']=np.core.numeric
        sys.modules['numpy._core.multiarray']=np.core.multiarray
    a=pickle.loads(tpl.read_bytes());qs=read(qfile);legal=read(lfile)['queries']
    require(len(qs)==len(legal)==n and len(a)==nt and sum(l['n_legal'] for l in legal.values())==npair,'size')
    bank=Bank(a)
    share=read(shared)['queries'];src=[];xyz=[];rows=[]
    for i,q in enumerate(qs):
        tid=q['tid'];l=legal[tid];r=l['legal_rows'];m=share[tid]
        require(q['q_idx']==l['q_idx']==i and len(r)==l['n_legal'] and canon(r)==l['legal_rows_sha256']and r==sorted(set(r)),'legal')
        require(q['length']==len(q['seq'])and hashlib.sha256(q['seq'].encode()).hexdigest()==q['seq_sha256']and not any('coord'in k for k in q),'blind')
        p=shared.parent/m['npz'];require(sha(p)==m['npz_sha256'],'3D query')
        with np.load(p,allow_pickle=False)as z:x=z['c1']
        require(digest(x)==m['c1_sha256'] and x.shape==(q['length'],3)and np.isfinite(x).all(),'C1')
        xyz.append(x);rows.append(r)
        if arm[0]=='R':
            p=shared.parent/m['five_sample_path']
            require(sha(p)==m['source_sha256'],'support hash')
            with np.load(p,allow_pickle=False)as z:y={k:z[k]for k in ('coords_3bead','ranking_score','plddt','ptm')}
            k=int(y['ranking_score'].argmax())
            require(k==m['rank1_sample']and np.array_equal(y['coords_3bead'][k,:,2].astype('f'),x),'support pairing')
            src.append(y)
    meta=dict(template_pkl_sha256=sha(tpl),legal_pools_sha256=sha(lfile),queries_sha256=sha(qfile),shared_v05_manifest=sha(shared))
    d=SimpleNamespace(panel=panel,a=a,bank=bank,qs=qs,legal=legal,xyz=xyz,rows=rows,src=src,meta=meta,contract=contract())
    if arm[0]!='R':return d
    bankdir=P1/'bank_prior'if prior else P0/'bank'
    manifest=bankdir/'manifest.json'
    require(sha(manifest)==('c46b8bc5b5619796b25cc3dc150fa13e8a81e5dbd0093b66416cc11ba2496681' if prior else '7ba6f6270055ef18d189bef9a2cbc636d2d4827e07966b070c67c98d444bd684'),'features')
    require(all(sha(bankdir/k)==h for k,h in read(manifest)['files'].items()),'feature hashes')
    emb=np.load(bankdir/'train.npy',mmap_mode='r');off=np.load(bankdir/'offsets.npy')
    with np.load(bankdir/'pooled.npz',allow_pickle=False)as z:packed=(z['mean'],z['mx'])
    byid={r['tid']:int(r['uid_idx'])for r in a}
    def template(tid):
        u=byid[tid];return emb[off[u]:off[u+1]]
    d.alg=numerics('T3'if prior else 'T5b',a,template,lambda:packed)
    loc=P1/('snapshot_'+panel);pin=P1/('snapshot_fingerprint_'+panel+'.json')
    require(sha(pin)==FINGERPRINT[panel],'snapshot')
    info=read(pin);d.db=read(loc/'family.json')
    require(rfhash(d.db)==info['rfam'],'family')
    d.feats={}
    for q in qs:
        k=q['tid']
        with np.load(loc/(k+'.npz'),allow_pickle=False)as z:t=tuple(z[u]for u in ('ri','ts','vienna'))
        require([digest(u)for u in t]==info['features'][k],'snapshot rows')
        d.feats[k]=t
    meta.update(weights=d.alg.config_sha,snapshot=sha(pin),feature_bank=sha(manifest),features='verified frozen P1 observational query features')
    if arm=='R3':
        root=P0/'bundles/ours_t5b_reranker_3d'
        manifest=root/'bundle_manifest.json'
        require(sha(manifest)=='363f64411bff7785a4a9c1fbf3a84fb79d21c993de4aef4be186d3b9bc161d05','R0')
        manifest_data=read(manifest)
        pred=root/'predictions.jsonl'
        require(sha(pred)==manifest_data['predictions_jsonl_sha256']and manifest_data['pool_sha256']==sha(tpl),'R0 predictions')
        r0={r['tid']:r for r in map(json.loads,pred.read_text().splitlines())}
        d.fixed=[]
        for i,q in enumerate(qs):
            item=r0[q['tid']]
            js=[d.alg.idx[tid]for tid in item['candidate_ids']]
            require(item['legal_rows_sha256']==legal[q['tid']]['legal_rows_sha256']and len(js)==20 and set(js)<=set(rows[i])and distinct(js,bank.keys,20)==js,'fixed IDs')
            d.fixed.append(js)
        meta.update(fixed_r0_predictions_sha=sha(pred),r0_reference='frozen POST22 R0 bundle, same twenty IDs in original order')
    return d

def model(d,i):
    r=PairRidge(d.alg,d.qs[i],d.feats,d.db,d.src[i],d.rows[i])
    require(np.array_equal(r.f['x'].astype('f'),d.xyz[i]),'pairing')
    return r

def _send(conn,fn):
    try:
        value=fn()
        require(not any(isolation.calls.values()),'legacy call in child')
        conn.send((True,value))
    except BaseException:conn.send((False,traceback.format_exc()))
    finally:conn.close()
def parallel(fns):
    # One GPU child OR disjoint CPU workers. Never fork a CUDA-initialized parent.
    ctx=get_context('fork');jobs=[];out=[]
    try:
        for fun in fns:
            a,b=ctx.Pipe(duplex=False);p=ctx.Process(target=_send,args=(b,fun))
            p.start();b.close();jobs.append((p,a))
        out=[a.recv()for _,a in jobs]
    finally:
        for p,a in jobs:a.close()
        for p,a in jobs:p.join()
    for (p,_),(ok,value)in zip(jobs,out):
        if not ok:raise RuntimeError(value)
        require(p.exitcode==0,'worker exit')
    return [r for _,r in out]
def distribute(fn,n,w):
    require(w in (1,4),'worker count')
    if w==1:return [fn(i)for i in range(n)]
    # The dispatcher participates as one of the four CPU workers.
    ctx=get_context('fork');jobs=[];out=[]
    def part(g):return [(i,fn(i))for i in range(g,n,w)]
    try:
        for g in range(1,w):
            a,b=ctx.Pipe(duplex=False)
            p=ctx.Process(target=_send,args=(b,lambda:part(g)))
            p.start();b.close();jobs.append((p,a))
        out=part(0)
        for p,a in jobs:
            ok,v=a.recv()
            if not ok:raise RuntimeError(v)
            out.extend(v)
    finally:
        for p,a in jobs:a.close()
        for p,a in jobs:p.join()
    require(all(p.exitcode==0 for p,_ in jobs)and len(out)==n,'workers')
    return [v for _,v in sorted(out)]

def geometry(d,arm,seq=None):
    t=perf_counter()
    n=len(d.qs)
    require(arm in METHODS and (arm!='R3'or d.panel=='post22'),'arm')
    if arm=='G0':
        from search3d_v2 import Engine as Runtime
    else:Runtime=Engine
    with Runtime()as engine:
        begin=perf_counter()
        p=Multi(d.bank,d.xyz,d.fixed if arm=='R3'else d.rows)
        start=perf_counter()
        p.screen(engine,group=4 if arm=='G0'else 6,save=arm!='G0')
        shortlist_s=perf_counter()
        extra=[[]for _ in range(n)];need=[[]for _ in range(n)]
        if arm=='G0':
            lists=[distinct(o,d.bank.keys,4)for o in p.orders]
            pools=p.run(lists,'G0_top4',4,legacy=True)
        elif arm=='R3':
            lists=d.fixed
            pools=p.run(lists,'R3_fixed20')
        else:
            base=p.run(p.initial(),'joint_shortlist')
            if arm=='R2':
                seqorder=[q[0]for q in seq]
                lists,pools,extra,need=p.mix(base,seqorder)
            else:lists,pools,extra=p.continue_until(base,4 if arm=='G1'else 20)
        match=perf_counter()
        out=[]
        for i,js in enumerate(lists):
            require(len(js)==(4 if arm[0]=='G'else 20)and set(js)<=set(d.rows[i]) and js==distinct(js,d.bank.keys,len(js)),'selected')
            maps={j:p.mapping(i,j,pools[i][j])for j in js}
            out.append((js,maps,[pools[i][j][0]for j in js],dict(continuation=extra[i],extra_s10=need[i])))
        end=perf_counter()
    return out,dict(gpu_context_s=begin-t,packing_s=start-begin,screen_s=shortlist_s-start,matcher_s=match-begin,
                    restore_s=end-match,native_s=sum(r['s']for r in p.logs),gpu_calls=p.logs,child_s=perf_counter()-t)

def rebuild(d,i,arm,item,seq):
    t=perf_counter()
    q=d.qs[i];k=q['tid'];l=d.legal[k];n=q['length']
    js,maps,tm,info=item
    metadata=dict(candidate_ids=[d.bank.ids[j]for j in js],n_candidates=len(js),candidate_tm=tm,**info)
    if arm.startswith('R'):
        r=model(d,i)
        out=r.score(js,maps,seq[1]if seq is not None else None)
        order=out['order'];maps=out['final_maps'];scores=dict(zip(js,out['scores']))
        metadata.update(ranked_ids=[d.bank.ids[j]for j in order],rerank_scores=out['scores'].tolist(),sample=out['sample'],gate=out['gate'],blend=out['blend_weight'],
                        candidate_maps_sha256=canon([maps[j].tolist()for j in js]),geometry_selected=[bool(x)for x in out['geometry_selected']])
    else:order=js;scores=dict(zip(js,tm))
    post=perf_counter()
    rec=dict(tid=k,q_idx=q['q_idx'],length=n,n_legal=l['n_legal'],legal_rows_sha256=l['legal_rows_sha256'],
             n_scored=20 if arm=='R3'else len(d.rows[i]),n_hits=len(js),slots=[],**metadata)
    arrays={}
    for rank,j in enumerate(order[:4]):
        tpl=d.a[j];m=maps[j];want=m>=0;ii=np.flatnonzero(want)
        pairs=np.column_stack([ii,m[ii]]).tolist()
        y,stats=d.contract.reconstruct_3bead_unified(n,tpl['coords_3bead'],pairs)
        name='slot'+str(rank)
        if y is not None:
            direct=np.zeros(n,bool);direct[ii]=np.asarray(tpl['c1_finite_mask'])[m[ii]]
            require(int(direct.sum())==stats['n_direct_c1']and np.isfinite(y).all(),'reconstruction')
            arrays[name]=y;arrays[name+'_direct_c1']=direct
        rec['slots'].append(dict(slot_idx=rank,is_fallback=False,is_synthetic_fill=False,tpl_row_id=int(j),tpl_tid=tpl['tid'],
                tpl_pdb_id=tpl['pdb_id'],tpl_uid=int(tpl['uid_idx']),score=float(scores[j]),mapping=pairs,coord_key=name if y is not None else None,**stats))
    require(len(rec['slots'])==4,'top4')
    return rec,arrays,dict(tid=k,pairridge_s=post-t,rebuild_s=perf_counter()-post)
def run(d,arm,workers):
    n=len(d.qs);start=perf_counter()
    seq=distribute(lambda i:model(d,i).seq(),n,workers)if arm=='R2'else [None]*n
    done=perf_counter()
    (items,times),=parallel([lambda:geometry(d,arm,seq)])
    match=perf_counter()
    results=distribute(lambda i:rebuild(d,i,arm,items[i],seq[i]),n,workers)
    stop=perf_counter()
    require(not any(isolation.calls.values()),'legacy access')
    records=[x[0]for x in results]
    coords={r[0]['tid']:r[1]for r in results}
    sig=canon([records,{k:{z:digest(v)for z,v in data.items()}for k,data in coords.items()}])
    times.update(sequence_s=done-start,matching_process_s=match-done,rerank_rebuild_s=stop-match,
                 panel_pipeline_s=stop-start,queries=[x[2]for x in results],legacy_calls=dict(isolation.calls),
                 semantic_sha256=sig,worker_count=workers,rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                 child_maxrss_kib=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss)
    return records,coords,times
def publish(d,arm,rec,coords,out,signature):
    method=METHODS[arm]
    require(not out.exists(),'immutable location',out)
    path=d.contract.write_method_bundle(out,method_id=method,tier='G',description=arm+' frozen blind geometry arm',view='unified_3bead',
        pool_sha256=d.meta['template_pkl_sha256'],query_records=rec,coords_by_tid=coords,
        extra_meta=dict(**d.meta,panel=d.panel,arm=arm,tm_mode=0 if arm=='G0'else 1,arm_semantic_sha256=signature,
                        matcher_sha=sha(ROOT.parent/('libsearch3d_v2_gpu.so' if arm=='G0'else 'libsearch3d_v2_tm1_fast_gpu.so'))))
    m=read(path)
    require(m['predictions_jsonl_sha256']==sha(out/'predictions.jsonl')and all(sha(out/k)==v for k,v in m['coord_files'].items()),'bundle digest')
    return sha(path)
