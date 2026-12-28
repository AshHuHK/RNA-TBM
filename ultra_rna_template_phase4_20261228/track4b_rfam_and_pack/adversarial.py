"""Re-execute the Phase 1 and Phase 2 adversarial suites on the installed backend."""
from ultra_rtbm import reference as ref, standard as std, geometry, native as n
from ultra_rtbm.native import addr
from ultra_rtbm.assets import Assets, save
import numpy as np
from ctypes import byref
from collections import Counter
from types import SimpleNamespace
from pathlib import Path
def directed(q):
    if 'directed' not in q:
        ii,kk,ww=q['e'][:3]
        q['directed']=(np.r_[ii,kk],np.r_[kk,ii],np.r_[ww,ww])
    return q['directed']

def supported(m,b,x):
    ids=m[b]
    valid=(ids>=0)&np.isfinite(x[ids]).all(1)
    return valid,ids[valid]

def update(align,orig,edges,x,table,wp,counters):
    """Skip the last DP only if its entire ordered additive input is unchanged."""
    m=align(orig)
    counters['calls']+=1
    a,b,w=edges
    if not len(b):
        counters['no_edges']+=1
        return m
    valid,v=supported(m,b,x)
    if not len(v):
        counters['no_first']+=1
        return m
    counters['first']+=1
    for rep in range(2):
        u=a[valid]
        sc=orig.copy()
        np.add.at(sc,u,(wp*w[valid,None]*table[v]).astype('f'))
        m=align(sc)
        if rep:return m
        mask,next_v=supported(m,b,x)
        if not len(next_v):
            counters['no_second']+=1
            return m
        if np.array_equal(mask,valid) and np.array_equal(next_v,v):
            counters['fixed']+=1
            return m
        counters['second']+=1
        valid,v=mask,next_v
    raise AssertionError('unreachable')


opt=SimpleNamespace(update=update,directed=directed)
def adversarial():
    e=ref.engine(assets)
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

def check():
    oracle=adversarial()
    e=ref.engine(assets)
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


if __name__=="__main__":
    assets=Assets()
    assets.search()
    result=check()
    result['count']=len(result['phase1']['checks'])+len(result['native'])
    assert result['count']==39
    save('adversarial.json',result)
    print(result)
