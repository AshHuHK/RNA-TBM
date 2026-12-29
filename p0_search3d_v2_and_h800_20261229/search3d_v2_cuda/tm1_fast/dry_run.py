"""Exercise the formal stack on pre-2021 fixture queries only. Never invoke the timing launcher or load a blind panel."""
from blind import *
from common import export
import tempfile,types
def fixtures():
    a=pickle.loads(source('templates_le2021_4966.pkl').read_bytes())
    dev=read(source('dev_pre2021_legal_manifest.json'))
    qs=dev['queries'][:4];bank=Bank(a)
    ids={r['tid']:r for r in a}
    def fake(tid):
        r=ids[tid]
        return np.random.default_rng(int(r['uid_idx'])+90000).standard_normal((r['length'],1280),dtype='f')
    rng=np.random.default_rng(249)
    nseq=len(set(r['seq']for r in a))
    packed=tuple(rng.standard_normal((nseq,1280),dtype='f')*.02 for _ in range(2))
    d=SimpleNamespace(a=a,bank=bank,qs=qs,legal=dev['legal'],src=[],feats={},xyz=[],rows=[],fixed=[],
        db=dict(queries={},train={}),contract=contract(),meta=dict(template_pkl_sha256=sha(source('templates_le2021_4966.pkl')),fixture_only=True))
    for q in qs:
        k=q['tid'];L=q['length']
        xyz=a[q['pool_row_id']]['coords_3bead'].astype('d')
        require(np.isfinite(xyz[:,2]).all(),'fixture')
        d.xyz.append(xyz[:,2].astype('f'))
        mat=np.zeros((L,L),'f')
        mat[2,16]=.8;mat[3,15]=.7;mat[4,14]=.6
        d.feats[k]=(rng.standard_normal((L,1280),dtype='f'),mat,mat*.75)
        samples=np.repeat(xyz[None],5,0)
        samples[1:]+=rng.normal(0,.6,samples[1:].shape)
        d.src.append(dict(coords_3bead=samples,plddt=[60.,51.,58.,62.,50.],ptm=[.4,.5,.5,.5,.3],ranking_score=[.8,.2,.4,.5,.2]))
        d.db['queries'][k]=[]
        rows=d.legal[k]['legal_rows']
        d.rows.append(rows);d.fixed.append(distinct(rows,bank.keys,20))
    for name in PANELS:
        d.panel=name
        d.alg=numerics('T3'if name=='val39_prior'else 'T5b',a,fake,lambda:packed,fixture=True)
        yield d
def negative():
    a=types.ModuleType('test')
    isolation.bind(a)
    for k in isolation.calls:
        try:
            if k=='legacy_read':open(ROOT/'tmp/protenix3d_fold_search_top20.json','rb')
            else:getattr(a,k)()
        except isolation.LegacyUse as exc:require(str(exc)==k,'unexpected sentinel')
        else:raise RuntimeError(k)
    require(all(x==1 for x in isolation.calls.values()),'negative')
    export('negative.json',dict(expected=dict(isolation.calls),actual_legacy_reads=0))
def main():
    log=[]
    with tempfile.TemporaryDirectory(prefix='bundle_fixture_',dir=ROOT/'tmp')as temp:
        for d in fixtures():
            if d.panel!='post22':
                try:geometry(d,'R3')
                except RuntimeError as exc:require('arm'in str(exc),'R3 route')
                else:raise RuntimeError('R3 on val')
            for arm in METHODS:
                if arm=='R3' and d.panel!='post22':continue
                signatures=[];runs=[]
                for workers in (1,4):
                    records,arr,times=run(d,arm,workers)
                    require(len(records)==4 and all(len(r['slots'])==4 for r in records),'fixture size')
                    signatures.append(times['semantic_sha256'])
                    path=Path(temp)/d.panel/arm/str(workers)
                    publish(d,arm,records,arr,path,times['semantic_sha256'])
                    runs.append(dict(workers=workers,queries=len(records),slots=16,native=times['native_s'],calls=times['legacy_calls']))
                require(signatures[0]==signatures[1],d.panel,arm,'worker drift')
                log.append(dict(route=d.panel,arm=arm,digest=signatures[0],runs=runs))
                print(d.panel,arm,'dry PASS',flush=True)
    require(len(log)==13 and not any(isolation.calls.values()),'coverage')
    export('../blind_dry_run.json',dict(status='PASS',source='Only dev54 queries 0..3, 4966 fixture, synthetic five samples and feature matrices, synthetic R0 IDs. Route labels only. No formal target, lock, or timing acceptance.',routes=log,legacy_calls=dict(isolation.calls),sentinels=read('negative.json')))
if __name__=='__main__':
    if sys.argv[1:]==['negative']:negative()
    else:main()
