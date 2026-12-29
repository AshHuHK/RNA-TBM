"""Offline unit and integration tests. No official test queries, embeddings or predictions."""
import isolation
from arms import *
from common import *
from geometry import Bank,shortlist
from frozen import numerics
from search3d_v2 import Engine
from dev54 import read_inputs
import types,sys

class Fixed(Search):
    def __init__(self,keys):
        self.bank=types.SimpleNamespace(keys=keys)
        self.order=self.rows=list(range(len(keys)))
        self.legal=set(self.order);self.calls=[]
    def replay(self,rows,tag,fine=True):
        self.calls.append((tag,rows.copy()))
        return {j:(1./(1+j),None,None,0)for j in rows}

def rules():
    k=[(i,100+i)for i in range(10)]+[(100+i,i)for i in range(10)]
    k+=k[:1]*108+[(100+i,100+i)for i in range(10)]+[(i,i)for i in range(10)]
    h=Fixed(k)
    s=h.order[138:]
    require(len(distinct(h.order[:128],k,20))==20 and not distinct(h.order[:128],k,10,s),'counterexample')
    before=h.G1()
    js,pool,info=mix(h,s);after=h.G1()
    require(info['continuation']==h.order[128:] and js[1::2]==h.order[128:138]and js[::2]==s and before==after,'R2 continuation')
    # Ten usable diverse rows already present. Sequence candidates outside shortlist need their own maps.
    a=Fixed([(i,i)for i in range(200)])
    js,pool,extra=mix(a,a.order[-10:])
    require(not extra['continuation']and extra['extra_s10']==a.order[-10:]and a.calls[-1][0]=='R2_missing_S10'and len(pool)==138,'S10 replay')
    # The diverse scan sees the raw prefix's UID set. Geometric dedup leaves just one.
    b=Fixed([(0,i%64)for i in range(128)]+[(1+i,i)for i in range(23)])
    for arm,count in [('G1',4),('R1',20)]:
        x=b.refine(arm)
        require(len(x['top'])==count and len(x['continuation'])==23,arm)
    f=Fixed([(0,i)for i in range(300)])
    z=f.refine('R1')
    require(z['exhausted']and len(z['top'])==1 and [len(i[1])for i in f.calls]==[128,128,44],'exhaustion')
    k=[(i,i)for i in range(64)]+[(1,90),(90,2)]+[(i,i)for i in range(128,192)]
    require(shortlist(list(range(len(k))),k)==list(range(64))+list(range(66,130)),'two independent sets')
    require(shortlist(list(range(87)),[(0,i)for i in range(87)])==list(range(87)),'backfill')
    return dict(R2_counterexample=info,missing_maps=extra,exhaustion_batches=[len(i[1])for i in f.calls],pass_dual_key=True,isolated_G1=True)
def negative():
    a=types.ModuleType('sentinel_test')
    isolation.bind(a)
    for name in ('direct_geom','contours','backfill','shortlist','legacy_read'):
        try:
            if name=='legacy_read':
                # Audit hook raises before the OS open. No T2 path exists in this fixture.
                open('tmp/protenix3d_fold_search_top20.json','rb')
            else:getattr(a,name)()
        except isolation.LegacyUse as exc:require(str(exc)==name,name)
        else:raise RuntimeError('missed sentinel',name)
    require(all(n==1 for n in isolation.calls.values()),'probe counters')
    export('a2_sentinel_negative.json',dict(expected_exceptions=dict(isolation.calls),real_legacy_files_accessed=0))

def smoke():
    tests=rules()
    a,m,_=read_inputs();b=Bank(a)
    q=m['queries'][0];n=q['length'];tid=q['tid'];allowed=m['legal'][tid]['legal_rows']
    rng=np.random.default_rng(89031)
    ix={r['tid']:i for i,r in enumerate(a)}
    def embed(name):
        t=a[ix[name]]
        return np.random.default_rng(t['uid_idx']+17000).standard_normal((t['length'],1280),dtype='f')
    total=len(set(r['uid_idx']for r in a))
    fake=tuple(rng.standard_normal((total,1280),dtype='f')*.02 for _ in range(2))
    def pooled():return fake
    db=dict(queries={tid:[]},train={})
    h=rng.standard_normal((n,1280),dtype='f')
    mat=np.zeros((n,n),'f')
    mat[2,16]=.9;mat[3,15]=.8;mat[4,14]=.6
    features={tid:(h,mat,mat*.8)}
    x=a[q['pool_row_id']]['coords_3bead'].astype('d')
    samples=np.repeat(x[None],5,axis=0)
    samples[1:]+=rng.normal(0,.7,samples[1:].shape)
    src=dict(coords_3bead=samples,plddt=[50.,61.,52.,62.,50.],ptm=[.33,.5,.5,.5,.4],ranking_score=[.9,.1,.2,.6,.7])
    logs=[]
    with Engine()as e:
        for k in ('T5b','T3'):
            # Both real coefficient sets are exercised on the dev-only bank.
            z=numerics(k,a,embed,pooled,fixture=True)
            model=PairRidge(z,q,features,db,src,allowed)
            s=Search(e,b,x[:,2],allowed)
            ids,c=G0(s);initial=G1(s)
            r1=R1(s,model)
            require(not any(r['stage']=='full_seqonly'for r in model.log),'R1 full pool')
            r2=R2(s,model)
            require(len([r for r in model.log if r['stage']=='full_seqonly'])==1,'R2 SeqOnly')
            require(r2['candidates'][::2]==r2['S10']and r2['candidates'][1::2]==r2['G10'],'interleave')
            require(r1['gate'] and r2['gate'] and r1['blend_weight']>0,'gate equality')
            require(initial['top']==G1(s)['top'],'pollution')
            record=dict(model=k,config=z.config_sha,G0=ids,G1=initial['top'])
            for arm,result in [('R1',r1),('R2',r2)]:
                require(len(result['top4'])==4 and len(result['scores'])==20 and len(result['final_maps'])==20,arm)
                record[arm]=dict(rows=result['candidates'],top4=result['top4'],scores_sha=digest(result['scores']),n_overrides=sum(result['geometry_selected']),gate=result['gate'],w=result['blend_weight'])
            record['R2']['missing_s10']=r2['extra_s10']
            js=r1['candidates']
            legacy={j:s.mapping(j,v)for j,v in s.replay(js,'synthetic_detached_R0',False).items()}
            try:R3(s,model,'val39_prior',js,legacy)
            except RuntimeError as exc:require('R3 panel'in str(exc),str(exc))
            else:raise RuntimeError('bad panel')
            if k=='T5b':
                # Panel routing unit fixture only. Query remains dev54 row zero.
                r3=R3(s,model,'POST22_47',js,legacy)
                require(r3['v2']['scores'].tobytes()==r1['scores'].tobytes(),'R3 IDs')
                record['R3']=dict(fixed_ids=js,v2=r3['v2']['top4'],legacy_fixture=r3['legacy']['top4'])
            off=PairRidge(z,q,features,db,dict(src,ptm=[np.nextafter(.33,0.),.5,.5,.5,.4]),allowed)
            bypass=R1(s,off)
            require(not bypass['gate']and not any(bypass['geometry_selected'])and bypass['blend_weight']==0.,'bypass')
            record.update(gate_below_ptm_bypass=True,model_log=model.log,sentinel_calls=dict(isolation.calls))
            logs.append(record)
            print(k,r1['top4'],r2['top4'],flush=True)
    require(not any(isolation.calls.values()),'legacy retrieval')
    export('a2_adapter_tests.json',dict(status='PASS',scope='dev54 single query only. Synthetic feature matrices, five samples, pooled embeddings. Both frozen weight sets tested on the 4966 fixture. R3 uses detached coarse fixture maps, no actual POST22/val39 runs.',tests=tests,runs=logs,production_legacy_calls=dict(isolation.calls)))
if __name__=='__main__':
    if sys.argv[1:]==['negative']:negative()
    else:smoke()
