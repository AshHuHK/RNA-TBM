"""Offline byte comparisons. The membership, order, dtype and shape are separate checks."""
from common import *
from collections import Counter
from bench_native import folder
import native as n
from ctypes import byref
from native import addr
import ref_replay as ref
import std_only as std
import geometry
import pair_exact as opt

def readz(path):
    with np.load(path,allow_pickle=False) as f:return dict(f)

def compare(w,qs):
    stats={}
    problems=[]
    nkeys=0
    top=Counter()
    all_rows=[]
    def compare_dict(label,ref,alt,key):
        if ref.keys()!=alt.keys():
            problems.append([key,label,'keys'])
        for name,a in ref.items():
            b=alt[name]
            st=stats.setdefault(label+'/'+name,dict(keys=0,elements=0,bad=0,max_abs=0.))
            st['keys']+=1
            st['elements']+=a.size
            if a.shape!=b.shape or a.dtype!=b.dtype:
                problems.append([key,label,name,'layout'])
                continue
            av=a.ravel().view('u'+str(a.itemsize))
            bv=b.ravel().view('u'+str(b.itemsize))
            bad=int(np.count_nonzero(av!=bv))
            if bad:
                st['bad']+=bad
                st['max_abs']=max(st['max_abs'],float(np.max(np.abs(a.astype(float)-b.astype(float)))))
                problems.append([key,label,name,bad])
    for q in qs:
        key=q['key']
        nkeys+=1
        for model,reference in [('B','A'),('C','S')]:
            for suffix in (['.json','.evidence.npz','.npz']if model=='B' else ['.npz']):
                fn=str(q['row'])+suffix
                got=folder(w,model)/fn
                old=TRACK1/'runs'/str(w)/reference/fn
                if got.read_bytes()!=old.read_bytes():problems.append([key,model,fn])
        f=lambda k,s:folder(w,k)/(str(q['row'])+s)
        z=readz(f('A','.evidence.npz'))
        b=readz(f('B','.evidence.npz'))
        s=readz(f('S','.npz'))
        c=readz(f('C','.npz'))
        m=load(f('A','.json'))
        if f('A','.json').read_bytes()!=f('B','.json').read_bytes():
            problems.append([key,'ledger'])
        compare_dict('A_B_evidence',z,b,key)
        compare_dict('A_B_compact',readz(f('A','.npz')),readz(f('B','.npz')),key)
        compare_dict('A_S_standard',std.from_full(z),s,key)
        compare_dict('S_C_standard',s,c,key)
        ids=z['retrieval_rows']
        assert ids.tolist()==m['retrieval_rows']==q['eligible_rows']
        assert np.flatnonzero(z['reasons']==0).tolist()==q['eligible_rows']
        assert np.isin(z['nominated_rows'],ids).all()
        assert z['feature_values'].shape==(len(z['nominated_rows']),15)
        assert z['four_maps'].shape==(len(z['nominated_rows']),4,q['L'])
        assert (z['tier']==0).sum()==(z['n_aligned']==0).sum()
        assert np.all(z['pair_map']>=-1)
        assert np.array_equal((z['pair_map']>=0).sum(1),z['n_aligned'])
        nom_ix=np.searchsorted(ids,z['nominated_rows'])
        assert np.array_equal(z['pair_map'][nom_ix],z['four_maps'][:,3,:])
        assert (z['n_usable'][nom_ix]>=2).all()
        assert len(set(h['pdb'] for h in m['hits']))==len(m['hits'])
        ns=len(m['std_le95'])
        nh=len(m['high_id'])
        assert ns<=20 and nh<=20
        ns8=min(ns,8)
        assert z['selected_rows'].tolist()==m['top']==[r['pool_row']for r in m['hits']]
        for name,d,e in [('top8',z['selected_rows'][:ns8],b['selected_rows'][:ns8]),
                         ('top4',z['selected_rows'][ns8:],b['selected_rows'][ns8:]),
                         ('std8',s['selected_rows'],c['selected_rows'])]:
            top[name+'_rank1']+=int(d[:1].tolist()==e[:1].tolist())
            top[name+'_ordered']+=int(d.tolist()==e.tolist())
            top[name+'_set']+=int(set(d)==set(e))
            top[name+'_empty']+=int(len(d)==0)
            top[name+'_slots']+=len(d)
        all_rows.append(dict(key=key,chains=len(ids),n_std=ns,n_high=nh,unmapped=int((z['tier']==0).sum()),
                             low_usable=int((z['n_usable']<2).sum()),top=m['top'],
                             tied_retrieval=int(len(ids)-len(np.unique(z['retrieval']))),
                             tied_scores=int(ns+nh-len(np.unique(z['scores'][:ns]))-len(np.unique(z['scores'][ns:])))))
    return dict(workers=w,keys=nkeys,passed=not problems,problems=problems,counts=dict(top),fields=stats,rows=all_rows)


def check():
    from audit_track1 import adversarial
    oracle=adversarial()
    e=ref.engine()
    n.bind(e)
    checks=[]
    q=e.Q[0]
    for count in (0,1,15,16,17,31,32,33):
        us=np.array(q['eligible_uids'][:count],dtype='i4')
        got=n.avx_nw(e,q['seq'],us)
        old=np.array([e.nw(q['seq'],e.S[i])[0]for i in us])
        assert got.tobytes()==old.tobytes()
    checks.append('mode0_empty_1_15_16_17_31_32_33')
    def stem(cnt,p=1.,shift=0):
        return dict(n_bp=cnt,span=12,mid=.5,mean_prob=p,pairs=[(i+shift,19-i-shift,p)for i in range(cnt)])
    for tag,qst,tst in [('empty',[],[stem(4)]),('both_empty',[],[]),('score_one',[stem(1)],[stem(1)]),
                        ('just_above_one',[stem(2,.5000000000000001)],[stem(2)]),
                        ('half_even_down',[stem(3)],[stem(2)]),('half_even_up',[stem(3)],[stem(4)]),
                        ('overlap',[stem(4),stem(5,.65,1)],[stem(4),stem(4,.8,1)]),
                        ('equal_block_ties',[stem(4),stem(4,shift=1)],[stem(4)]),
                        ('tie_horizontal',[stem(4)],[stem(4),stem(4,shift=2)])]:
        t,hold=n.pack_stems(20,tst)
        tmp=n.Template(t,None,None,None)
        # Hold the query and its packed backing storage throughout the native call.
        q0=dict(seq='A'*20,e=([],[],np.array([],dtype='f'),qst))
        obj=n.query_pack(e,q0)
        y=np.empty((20,20),'f')
        s=e.exact.exact_corridor(byref(obj),byref(tmp),addr(y))
        x,score=e.G.stem_skeleton_corridor_bonus(20,qst,20,tst,bonus_strength=1.)
        assert x.tobytes()==y.tobytes() and score==round(s,4),tag
        checks.append(tag)
    coords=np.zeros((6,3,3),'f')
    coords[:,2,0]=[0,18,18.001,10.5,5,6]
    coords[4,2]=np.nan
    e.A=[dict(coords_3bead=coords)]
    x=coords[:,2]
    valid=np.isfinite(x).all(1)
    direct=np.isfinite(x[:,0])
    al=geometry.adjacency(6,np.array([[0,1],[1,3]]))
    tab=geometry.table_for(x,al)
    ts,hold=n.pack_stems(6,[])
    tpl=n.Template(ts,addr(tab),addr(valid),addr(direct))
    for ii,jj in [([],[]),([0,1,1,1],[1,0,0,4]),([4],[4]),([1,1,3],[0,3,1])]:
        raw=dict(seq='ACGACU',e=(np.array(ii,'i8'),np.array(jj,'i8'),np.full(len(ii),.73,'f'),[]))
        qq=n.query_pack(e,raw)
        sp=e.matrix('ACGACU','ACGACU')
        c=np.zeros_like(sp)
        refmap=e.pairmap(raw,0,sp,c,al,1.5,2.4)
        m=np.empty(6,'i4')
        e.exact.exact_path(byref(qq),byref(tpl),addr(sp),addr(c),addr(m))
        assert refmap.tobytes()==m.tobytes()
    assert e.counts[1]>0 and e.counts[5]>0
    checks.extend(['scatter_repeat_18A','fixed','no_valid_edges','missing_C1','zero_edge'])
    e.params.update(alpha=.9)
    def scenario(spec):
        L=20
        s='A'*L
        js=np.arange(len(spec))
        e.templates=(n.Template*len(js))()
        z0=np.zeros((L,L),'f')
        e.A=[]
        e.S={u:ss for p,u,ss,nvalid in spec}
        e.units=np.asarray([u for p,u,ss,_ in spec],int)
        hold=[]
        for i,(p,u,ss,nvalid) in enumerate(spec):
            x=np.zeros((L,6,3),'f')
            x[nvalid:,2]=np.nan
            v=np.isfinite(x[:,2,0])
            t,buf=n.pack_stems(L,[])
            a=np.zeros((L,L),bool)
            mat=geometry.table_for(x[:,2],a)
            e.A.append(dict(xyz=x,pdb=p,coords_3bead=x[:,:3]))
            e.templates[i]=n.Template(t,addr(mat),addr(v),addr(v))
            hold.append((x,v,buf,mat))
        e.prep=lambda a,dev,alpha:dict(seq=s,js=js,reasons=np.zeros(len(js),'u2'),z=np.zeros((len(js),3)),e=(np.empty(0,'i8'),np.empty(0,'i8'),np.zeros(0,'f'),[]))
        e.retrieve=lambda q,p:np.zeros(len(js))
        e.pre_u=lambda q,u:dict(cos=z0,base=np.full((L,L),-1000.,'f')if u==9 else np.eye(L,dtype='f')*2,center=z0,pp=z0)
        e.corridor=lambda q,j,h:(z0,0.,np.zeros((L,L),bool))
        key=dict(seq=s)
        refstate=e.alignall(key)[1]
        state=n.classify(e,key)[1]
        for k,x in state.items():assert x.tobytes()==refstate[k].tobytes(),k
        state.update(retrieval_rank=np.zeros(len(js),'i4'),decision=np.ones(len(js),'u1'))
        got=e.nominate(state,1,set())
        return state,got
    s='A'*19+'U'
    z,idx=scenario([('a',0,s,1),('a',0,s,20),('a',1,s,20),('b',0,s,20),('b',2,'N'+s[1:],20),
                    ('z',9,s,20),('r',4,'A'*20,20)])
    assert idx==[(1,1),(4,4)] and z['tier'].tolist()==[1,1,1,1,1,0,2]
    assert z['n_match'][4]==18 and z['n_usable'][0]==1
    assert scenario([])[1]==[] and scenario([('r',0,'A'*20,20)])[1]==[]
    assert len(scenario([(str(i),i,s,20)for i in range(25)])[1])==20
    checks.extend(['N','duplicate_PDB','duplicate_UID','retrieval_tie','19/20','one_usable','all_high','all_empty','gap_only','20_of_25'])
    return dict(phase1=oracle,native=checks,passed=True)

def final():
    result=dict(adversarial=check(),workers=[])
    qs=ref.read_panel()
    for w in (1,4):
        out=compare(w,qs)
        out['full_elements']=sum(s['elements']for k,s in out['fields'].items() if k.startswith('A_B'))
        out['std_elements']=sum(s['elements']for k,s in out['fields'].items() if k.startswith('S_C'))
        print(w,out['passed'],out['full_elements'],out['std_elements'],out['problems'][:3])
        result['workers'].append(out)
    hashes=[json.loads(x)for x in (W/'query_hashes.jsonl').read_text().splitlines()]
    result['snapshots']=len(hashes)
    result['failed_batches']=sum(bool(x['bad'])for x in hashes)
    result['passed']=all(x['passed']for x in result['workers']) and len(hashes)==72 and not result['failed_batches']
    save(W/'parity_native.json',result)
    assert result['passed']
if __name__=='__main__':
    if sys.argv[1:]==['check']:print(check())
    else:final()

