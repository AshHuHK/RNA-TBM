"""Score frozen candidates with existing numerical functions. Never import T2 retrieval."""
import isolation
from common import *
from functools import lru_cache
import ast,types,ctypes as ct,importlib.util
from search3d_v2 import perf_counter
pins={'align3.py':('f3c07a4c13278d5e6600d0418d30d15e2e0201d5baa61546e74eb3782f533080','b4792070d763c1cf6c49555fd1ecce5e3902bebca83107bc8507f74824cf35bb'),
      'omni.py':'237a2147b99ec1303f6fb4ce78a083a7074a118d11c991a130fcdd998bf41ad7',
      'fold.py':'a8a12b6d75b5b532d8d1be02e803a8eced2b2bee239950ba6596b0ce21d16769',
      'affine.so':'4e24931469f8c34c5eaee34d200873ae5da27bd2804eff86b41baf28d01d9589',
      'tbm_metrics.py':'3f3608780b4cd9f2535f7e516a1c71de327c7fb038c6924f7cf858898cc76d58',
      'tbm_geometry_ext.py':'00822cc79b67b1894ed061bd37f0e2c6da3057ef6f29b9fbf23fa396a8fd1d2d'}
def helper(root,name):
    path=root/(name+'.py')
    require(sha(path)==pins[path.name],'helper',path)
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m
def numerics(model,templates,template,pooled,*,fixture=False):
    require(__debug__ and model in ('T5b','T3'),'frozen mode')
    prior=model=='T3'
    if not fixture:require(len(templates)==(7925 if prior else 4966),'wrong pool')
    cfg=source('LOCKED_T3_CONFIG.json'if prior else 'LOCKED_T5B_PRE2021.json')
    root=cfg.parent
    scripts=root.parent/'scripts'
    a=types.ModuleType('frozen_'+model)
    a.model=model;a.fixture=fixture
    a.np=np;a.ct=ct;a.lru_cache=lru_cache;a.A=templates
    a.M=a.mt=helper(scripts,'tbm_metrics');a.G=helper(scripts,'tbm_geometry_ext')
    a.config_sha=sha(cfg)
    a.conf=json.loads(cfg.read_text())['payload'if prior else 'grid_branch']
    a.ids=[r['tid']for r in templates];a.idx={k:i for i,k in enumerate(a.ids)}
    a.seqs=sorted(set(r['seq']for r in templates),key=lambda x:(len(x),x))
    a.units=np.array([x['uid_idx']for x in templates])
    a.lens=np.array([x['length']for x in templates])
    require(len(a.ids)==len(a.idx)and all(r['seq']==a.seqs[r['uid_idx']]for r in templates),'template index')
    a.P=types.SimpleNamespace(template=template)
    a.pooled=pooled
    require(sha(root/'affine.so')==pins['affine.so'],'NW')
    a.dp=ct.CDLL(str(root/'affine.so')).affine
    a.dp.argtypes=[ct.c_int]*3+[ct.c_char_p]*2+[ct.c_void_p]*2+[ct.c_float]*3+[ct.c_void_p]
    a.dp.restype=ct.c_float
    def bind(file,selection):
        path=root/file
        pin=pins[file][int(prior)]if file=='align3.py'else pins[file]
        require(sha(path)==pin,'numerics',file)
        names=selection.split()
        nodes=[n for n in ast.parse(path.read_text()).body if isinstance(n,ast.FunctionDef)and n.name in names]
        require(len(nodes)==len(names),'selection')
        exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),vars(a))
    bind('align3.py','nw align matrix unit maps coords score1d valid_range arr dmat distance_features')
    bind('omni.py','order retrieval pp_rows edges pair2d makeq tplgraph pre corridor pairmap views safe pairphysics features medoid feature_score')
    bind('fold.py','fit_many calc_tm localfold agree one_template rate')
    isolation.bind(a)
    return a

class PairRidge:
    def __init__(self,a,r,features,db,src,legal):
        self.a=a;self.legal=set(legal);self.record=r
        n=r['length'];s=r['seq'].replace('N','X')
        h,ts,v=features[r['tid']]
        require(h.shape==(n,1280)and ts.shape==v.shape==(n,n),'query features')
        self.active=np.zeros(len(a.A),bool);self.active[list(legal)]=True
        require(a.valid_range(n)[self.active].all(),'length')
        self.q=a.makeq(dict(r,seq=s),h,ts,v,db,a.conf['align']['alpha'])
        c=np.array(src['coords_3bead'],dtype='d',copy=True)
        pl=np.asarray(src['plddt'],float);pt=np.asarray(src['ptm'],float)
        value=np.asarray(src['ranking_score'])
        require(c.shape==(5,n,3,3) and pl.shape==pt.shape==value.shape==(5,)and all(np.isfinite(x).all()for x in (pl,pt,value,c[:,:,2])),'five samples')
        f=dict(C=c,pl=pl,pt=pt,best=int(value.argmax()))
        self.f=a.localfold(f,0,n,dict(gate_plddt=50.,gate_ptm=.33))
        self.log=[]
    def seq(self):
        t=perf_counter();a=self.a;p=a.conf['align'];q=self.q
        nw,sim=a.score1d(q['seq'],q['raw'],self.active)
        values=a.retrieval(nw,sim,q['fam'],len(q['seq']),p['pool'],p['family'])
        order=list(map(int,a.order(values,self.active)))
        require(set(order)==self.legal and len(order)==len(self.legal),'SeqOnly order')
        self.log.append(dict(stage='full_seqonly',n=len(order),seconds=perf_counter()-t))
        return order,nw
    def score(self,js,provided,nw=None):
        t=perf_counter();a=self.a;f=self.f;q=self.q
        require(len(js)==len(set(js))==20 and self.legal.issuperset(js),'candidates')
        require(len({a.A[j]['pdb_id']for j in js})==len({a.units[j]for j in js})==20,'dual uniqueness')
        require(all(j in provided and provided[j]is not None for j in js),'missing mapping')
        full=nw is not None
        if not full:nw={j:a.nw(q['seq'],a.A[j]['seq'])[0]for j in js}
        cs=[]
        for j in js:
            m=np.asarray(provided[j])
            require(m.shape==(len(q['seq']),)and m.dtype.kind=='i' and m.min()>=-1 and m.max()<a.lens[j]and np.all(np.diff(m[m>=0])>0),'map',j)
            cs.append(a.one_template(q,f,j,a.conf['align'],nw[j],m,True))
        ridge,blend,med=a.rate(cs,a.conf['ridge'],f)
        require(np.isfinite(blend).all()and np.isfinite(ridge).all(),'finite')
        # Recheck the frozen P1 arithmetic and stable candidate ordering.
        agr=np.array([z['features']['agreement']for z in cs])
        def zn(x):return (x-x.mean())/max(1.e-8,float(x.std()))
        w=f['blend']
        ref=(1-w)*zn(ridge)+w*zn(agr)if w>0 else zn(ridge)
        require(ref.tobytes()==blend.tobytes(),'frozen blend')
        ix=np.argsort(-blend,kind='stable')
        order=[js[i]for i in ix]
        self.log.append(dict(stage='PairRidge',n=20,full_seqonly=full,seconds=perf_counter()-t))
        return dict(candidates=js,order=order,top4=order[:4],scores=blend,ridge=ridge,agreement=agr,medoid=med,
                    gate=f['gate'],blend_weight=w,sample=f['best'],geometry_selected=[z['override']for z in cs],
                    final_maps={j:cs[i]['maps'][4]for i,j in enumerate(js)},config_sha=a.config_sha)
