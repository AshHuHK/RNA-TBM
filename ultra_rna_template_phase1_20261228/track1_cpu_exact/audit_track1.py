"""Offline byte comparisons. The membership, order, dtype and shape are separate checks."""
from common import *
from collections import Counter
from bench_replay import folder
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

def adversarial():
    e=ref.engine()
    checks=[]
    v,m=e.nw('NN','NN',True)
    assert np.array_equal(m,[0,1]) and v==-0.75 and e.matrix('N','N')[0,0]==-1.5
    checks.append('N_mismatch')
    x=np.zeros((6,3,3),'f')
    x[:,2,0]=[0,18,18.001,10.5,5,6]
    x[4,2]=np.nan
    adj=geometry.adjacency(6,np.array([[0,1],[1,3]]))
    e.A=[dict(coords_3bead=x)]
    tab=geometry.table_for(x[:,2],adj)
    counters=Counter()
    for i,j in [([],[]),([0,1,1,1],[1,0,0,4]),([4],[4]),([1,1,3],[0,3,1])]:
        q=dict(e=(np.array(i,'i8'),np.array(j,'i8'),np.ones(len(i),'f'),[]))
        start=e.matrix('ACGACU','ACGACU')
        got=opt.update(e.align,start,opt.directed(q),x[:,2],tab,2.4,counters)
        oracle=e.pairmap(q,0,start,np.zeros_like(start),adj,1.5,2.4)
        assert np.array_equal(got,oracle)
    assert counters['no_edges']>0 and counters['fixed']>0
    checks.extend(['repeated_scatter','missing_C1','empty_edges','fixed_point'])
    # Scripted mappings for exact threshold, gaps, all-high and zero candidates.
    def fixture(spec):
        seq='A'*20
        n=len(spec)
        js=np.arange(n)
        e.S={u:s for _,u,s,_ in spec}
        e.A=[dict(pdb=p,xyz=np.zeros((len(s),6,3),'f')) for p,u,s,m in spec]
        e.units=np.array([u for p,u,s,m in spec],int)
        e.prep=lambda a,dev,alpha:dict(seq=seq,js=js,reasons=np.zeros(n,'u2'),z=np.zeros((n,3)),e=([],[],[],[]))
        e.retrieve=lambda q,p:np.zeros(n)
        e.pre_u=lambda q,u:dict(cos=np.ones((20,20),'f'),base=0.,center=0.,pp=0.)
        e.corridor=lambda q,j,h:(j,0.,None)
        e.pairmap=lambda q,j,*args:np.asarray(spec[j][3],dtype='i4')
        a=dict(seq=seq)
        q,z=e.alignall(a)
        _,other,scanned=std.lazy(e,a)
        for state in (z,other):
            state.update(retrieval_rank=np.zeros(n,'i4'),decision=np.ones(n,'u1'))
        ids=e.nominate(z,1,set())
        assert ids==e.nominate(other,1,set())
        return z,ids,scanned
    s='A'*19+'U'
    m=list(range(20))
    low=[0]+[-1]*19
    none=[-1]*20
    z,ix,_=fixture([('a',0,s,low),('a',0,s,m),('a',1,s,m),('b',0,s,m),
                     ('b',2,'N'+s[1:],m),('z',3,s,none),('r',4,'A'*20,m)])
    assert ix==[(1,1),(4,4)] and z['n_match'][1]==19 and z['tier'][1]==1
    assert z['tier'][5]==0 and z['tier'][6]==2 and z['n_match'][4]==18
    assert z['n_usable'][0]==1
    checks.extend(['stable_tie','duplicate_PDB','duplicate_UID','19_of_20','one_usable','no_alignment'])
    for spec in [[('r',0,'A'*20,m)],[]]:
        z,ix,_=fixture(spec)
        assert not ix
    z,ix,nt=fixture([(str(i),i,s,m)for i in range(25)])
    assert nt==20 and len(ix)==20
    checks.extend(['all_high','empty_pool','lazy_20_of_25'])
    return dict(passed=True,checks=checks,counters=dict(counters))

def final():
    result=dict(operators=load(W/'parity_ops.json'),adversarial=adversarial())
    qs=ref.read_panel()
    result['workers']=[compare(w,qs) for w in (1,4)]
    # Every timed run, including cold starts, is separately fingerprinted.
    hashes=[json.loads(x) for x in (W/'query_hashes.jsonl').read_text().splitlines()]
    assert len(hashes)==72
    checks={}
    for kind in ['AB','SC']:
        rs=[x for x in hashes if x['kind'] in kind]
        assert len(rs)==36
        base=rs[0]['hashes']
        checks[kind]=dict(snapshots=len(rs),files=len(base),different=sum(r['hashes']!=base for r in rs))
    result['repeat_files']=checks
    result['passed']=all(x['passed']for x in result['workers']) and result['operators']['passed'] and not any(r['different']for r in checks.values())
    save(W/'parity_track1.json',result)
    print('parity',result['passed'],checks)
    assert result['passed']
if __name__=='__main__':
    if sys.argv[1:]==['adversarial']:print(adversarial())
    else:final()

