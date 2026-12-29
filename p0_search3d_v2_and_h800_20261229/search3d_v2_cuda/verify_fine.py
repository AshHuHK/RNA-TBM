"""Independent seed enumeration and fine-step validation for the dev54 reference top four."""
import isolation
from common import *
from search3d_v2 import *
from geometry import Bank,Search
from dev54 import read_inputs
def anchors(q,t,iq,it,pose,path):
    n=len(q);m=len(t);k=min(n,m)
    maps=np.full((12,n),-1,'i4');code=np.zeros(12,'i4')
    starts=[(-1,-1,int((path>=0).sum()))]
    def gap(ix,start,L):return not np.all(np.diff(ix[start:start+L])==1)
    def loc(L,z,p):return int(np.clip(np.floor(p*(L-1)-(z-1)/2),0,L-z))
    for h,(u,v)in enumerate([(.5,.5),(.25,.25),(.75,.75),(.25,.5),(.5,.25),(.5,.75),(.75,.5)],1):
        z=max(3,k//(2 if h<4 else 3))
        x,y=loc(n,z,u),loc(m,z,v)
        starts.append((x,y,z))
        if gap(iq,x,z)or gap(it,y,z):code[h]=6
    z=min(8,k);stride=max(1,k//16)
    def windows(x,ix):
        positions=sorted(set(range(0,len(x)-z+1,stride))|{len(x)-z})
        pos=[p for p in positions if not gap(ix,p,z)]
        i,j=np.tril_indices(z,-1)
        return [(p,np.linalg.norm(x[p+i].astype('d')-x[p+j].astype('d'),axis=1))for p in pos]
    a=windows(q,iq);b=windows(t,it)
    ranked=sorted((np.sqrt(np.mean((l-r)**2))/d0(n),x,y)for x,l in a for y,r in b)
    used=set()
    for _,x,y in ranked:
        if y-x in used:continue
        used.add(y-x);starts.append((x,y,z))
        if len(used)==3:break
    while len(starts)<11:
        code[len(starts)]=7;starts.append((-1,-1,0))
    js=np.flatnonzero(path>=0);z=max(3,len(js)//2)
    residual=[]
    for j in js:
        v=list(map(float,q[j]));p=pose.tolist()
        d=[sum(v[h]*p[r][h]for h in range(3))+p[3][r]-float(t[path[j],r])for r in range(3)]
        residual.append(sum(x*x for x in d))
    trials=[]
    for i in range(len(js)-z+1):
        x,y=js[i],js[i+z-1]
        if gap(iq,x,y-x+1)or gap(it,path[x],path[y]-path[x]+1):continue
        trials.append((sum(residual[i:i+z]),i))
    if trials:
        _,i=min(trials);ix=js[i:i+z];maps[11,ix]=path[ix]
        starts.append((ix[0],path[ix[0]],z))
    else:
        code[11]=1 if len(js)<3 else 6
        starts.append((-1,-1,z))
    seen=set()
    for h,(x,y,z)in enumerate(starts):
        if h==0 or code[h]:continue
        if h<11:maps[h,x:x+z]=np.arange(y,y+z)
        key=maps[h].tobytes()
        if key in seen:code[h]=8
        seen.add(key)
    return maps,code,np.asarray(starts,'i4')
def main():
    lib=c.CDLL(str(ROOT/'libverify_fine.so'))
    test=lib.verify_fine
    test.argtypes=[P,I,P,I,c.c_float]+[P]*6;test.restype=None
    data=json.loads(Path('dev54_search3d_v2_results.json').read_bytes())
    a,m,_=read_inputs();bank=Bank(a)
    count=active=0;fail=[];rows=[];seeds=np.zeros(13,'i4')
    with Engine()as e:
        for q,r in zip(m['queries'],data['queries']):
            require(q['tid']==r['tid'],'query')
            x=a[q['pool_row_id']]['coords_3bead'][:,2]
            Q,iq,_=compact(x)
            target=r['exhaustive']['top4_rows']
            b=bank.batch((Q,iq,None),target)
            ref=scalar(b)
            v=e.run(b,history=True,fine=True,force_tiled=True,pose_group=4)
            require(all(v[k].tobytes()==z.tobytes()for k,z in ref.items()),'coarse')
            ex=r['exhaustive']
            rank=[j for _,j in sorted(zip([-f for f in ex['coarse_tm']],ex['rows']))]
            for i,j in enumerate(target):
                count+=1
                T,it,_=bank.data[j]
                start,end=b.offsets[i:i+2]
                base=ref['coarse'][i:i+1];win=ref['winner'][start:end]
                maps,why,loc=anchors(Q,T,iq,it,base['pose'][0],win)
                f=np.zeros(1,FINE);out=np.empty(len(Q),'i4')
                test(ptr(Q),len(Q),ptr(T),len(T),float(b.pairs[i]['scale']),ptr(base),ptr(win),ptr(maps),ptr(why),ptr(f),ptr(out))
                for h,k in enumerate(('start_q','start_t','length')):f[0][k]=loc[:,h]
                actual=v['fine'][i]
                for k in FINE.names:
                    require(f[0][k].tobytes()==actual[k].tobytes(),q['tid'],j,k,f[0][k],actual[k])
                require(out.tobytes()==v['fine_winner'][start:end].tobytes(),'final map')
                require(f[0]['tm']==ex['fine_tm'][ex['rows'].index(j)],'dev record')
                seed=-1 if actual['best']==-1 else int(actual['best']//4)
                seeds[seed+1]+=1
                active+=int(np.sum(why==0)-np.sum((actual['skip']!=0)&(why==0)))
                row=dict(tid=q['tid'],reference_rank=i+1,row=j,coarse_rank=rank.index(j)+1,seed=seed,final_tm=actual['tm'],coarse_tm=v['scores'][i],in_mixed=j in r['G1']['top128'],in_raw=j in r['G1_raw128']['top128'])
                if not row['in_mixed']:fail.append(row)
                rows.append(row)
    require(count==216 and len(fail)==28 and len([r for r in fail if r['reference_rank']==1])==5,'accounting')
    export('verify_fine_report.json',dict(status='PASS',n_reference_top4=count,seed_slots=count*12,active_seeds=active,active_steps=4*active,
        winner_histogram_incumbent_then_seed0_to_11=seeds,mixed_misses=fail,rows=rows,mismatches=0,
        method='Separate NumPy window enumeration and full sort, independently generated anchor correspondences, host loop using shared pinned Kabsch primitive and scalar affine_ref.so. Compared every skip, fit, start, 48 values, best pose/map and TM against forced tiled replay and original dev scores. No external oracle claim.'))
    print([r for r in fail if r['reference_rank']==1])
if __name__=='__main__':main()
