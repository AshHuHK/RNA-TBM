"""Wave 1B validation. No scalar oracle or frozen GPU DSO in production."""
from search3d_v2_tm1 import *
from common import *
import resource
rng=np.random.default_rng(409029)
def walk(n):
    return (3*rng.standard_normal((n,3))).cumsum(0).astype('f')
bounds=[3,7,8,9,31,32,33,127,128,129,255,256,257,511,512,513,767,768,769,975,1454,1535,1536,1537,4095,4096,4097]
def compare(tag,a,b):
    for key,x in a.items():
        y=b[key]
        if x.tobytes()!=y.tobytes():
            for field in x.dtype.names or [None]:
                left,right=(x,y)if field is None else(x[field],y[field])
                xx=left.flatten().view('u1');yy=right.flatten().view('u1')
                diff=np.flatnonzero(xx!=yy)
                if len(diff):raise ValueError(tag,key,field,'bytes',len(diff),'first byte',diff[0],xx[diff[0]],yy[diff[0]])
            raise ValueError('padding',tag,key)
def one(b,d,i):
    a,z=b.offsets[i:i+2]
    out={k:d[k][i:i+1]for k in ('coarse','scores','fine')if k in d and d[k]is not None}
    for k in ['winner','fine_winner']:
        if k in d:out[k]=d[k][a:z]
    out['history']=d['history'][:,a:z]
    if 'poses'in d:out['poses']=d['poses'][:,i:i+1]
    return out
def validate(b,d):
    err=0
    for i,v in enumerate(b.pairs):
        q0,t0,n,m,scale=v.tolist()
        u,z=b.offsets[i:i+2]
        q=b.points[q0:q0+n].astype('d');t=b.points[t0:t0+m].astype('d')
        for name,pm in [('coarse','winner'),('fine','fine_winner')]:
            f=d[name][i];s=int(f['best']);pose=f['pose']
            path=d[pm][u:z];match=path>=0
            require(path.min()>=-1 and path.max()<m and np.all(np.diff(path[match])>0)and match.sum()==f['matched'],'path')
            if name=='coarse':
                require(f['pose'].tobytes()==d['poses'][s,i].tobytes()and path.tobytes()==d['history'][s,u:z].tobytes(),'coarse pose')
                require(s==np.argmax(f['tm']),'ties')
                val=f['tm'][s]
            else:
                val=f['tm'];vals=np.r_[d['scores'][i],f['values']]
                require(np.argmax(vals)==s+1 and vals.max()==val,'incumbent')
                require(np.all((f['values'].reshape(12,4)<0)==(f['skip']!=0)[:,None]),'sentinels')
                if s==-1:
                    require(path.tobytes()==d['winner'][u:z].tobytes()and pose.tobytes()==d['coarse'][i]['pose'].tobytes(),'lost incumbent')
                ids=f['start_t'][8:11]-f['start_q'][8:11]
                ids=ids[f['start_q'][8:11]>=0]
                require(len(set(ids))==len(ids),'offsets')
                for j in range(1,12):
                    if f['skip'][j]:continue
                    x,y,l=[int(f[k][j])for k in ('start_q','start_t','length')]
                    if j==11:
                        a=d['winner'][u:z]
                        w=np.flatnonzero(a[x:]>=0)[:l]+x
                        require(len(w)==l and a[w[0]]==y,'segment')
                        xend,yend=w[-1],a[w[-1]]
                    else:xend,yend=x+l-1,y+l-1
                    for o,h,k in ((q0,x,xend),(t0,y,yend)):
                        require(b.original[o+k]-b.original[o+h]==k-h,'break',i,j)
            res=q[match]@pose[:3].T+pose[3]-t[path[match]]
            test=(1./(1.+np.sum(res**2,axis=1)*scale)).sum()/n
            err=max(err,abs(val-test))
            require(abs(val-test)<2e-12 and abs(np.linalg.det(pose[:3])-1)<1e-10,'pose',i,val,test)
    return float(err)
def rejected(e):
    out=[]
    for k in [0,1,2]:
        for axis in ['n','m']:
            b=pack([(walk(3),walk(3))])
            b.pairs[axis]=k
            stats=(U*len(STATS))();v=np.empty(1,'d')
            rc=e.lib.tm1_run(e.raw,6,ptr(b.points),ptr(b.original),1,ptr(b.pairs),0,0,1,ptr(v),*([None]*6),stats)
            require(rc!=0 and b'bad pair'in e.lib.tm1_error(),'rejection')
            try:pack([(walk(k if axis=='n'else 3),walk(k if axis=='m'else 3))])
            except ValueError:pass
            else:raise ValueError('python accepted',k)
            out.append(dict(length=k,axis=axis,error=e.lib.tm1_error().decode()))
    for a,why in [(pack([(walk(3),walk(3))]),'nonfinite'),(pack([(walk(3),walk(3))]),'unordered')]:
        if why=='nonfinite':a.points[0]=np.nan
        else:a.original[1]=0
        try:e.run(a)
        except RuntimeError as exc:require(why in str(exc),str(exc))
        else:raise ValueError(why)
    try:e.run([(walk(129),walk(769))],trace_limit=1,pose_group=4)
    except RuntimeError as exc:
        require('RESOURCE_EXHAUSTED'in str(exc),str(exc))
        out.append(dict(trace_limit=1,error=str(exc)))
    else:raise ValueError('no exhaustion')
    return out

def fixtures():
    cases={}
    for k in bounds:
        cases['q'+str(k)]=(walk(k),walk(39))
        cases['t'+str(k)]=(walk(43),walk(k))
    a=walk(550);g=np.concatenate([a[:232],walk(66)+1000,a[232:]])
    b=walk(300);missing=b.copy();missing[[8,16,150,180]]=np.nan
    c1,i,inv=compact(missing)
    require(np.array_equal(inv[i],np.arange(len(i)))and inv[150]==-1,'compaction')
    cases.update(horizontal=(a,g),vertical=(g,a),missing=(c1,b,i,np.arange(len(b))),
                 all_ties=(np.zeros((513,3)),np.zeros((769,3))),
                 mirror=(a,a*[-1,1,1]),line=(np.arange(903).reshape(-1,3),np.arange(2355).reshape(-1,3)),
                 duplicate=(np.repeat(b,2,0),np.repeat(b,3,0)),identical=(b,b),
                 both=(walk(730),walk(1454)),both_long=(walk(1537),walk(1536)),
                 q_over_old_cap=(walk(8193),walk(51)))
    return cases
def main():
    log=[];cases=fixtures();checks=[]
    def run(tag,b,**kw):
        d=e.run(b,history=True,fine=True,**kw)
        log.append(dict(tag=tag,seconds=d['wall_s'],stats=d['stats'],params=kw,pose_tm_error=validate(b,d)))
        print(tag,d['wall_s'],d['stats']['wide'],flush=True)
        return d
    def check(tag,b,**kw):
        start=perf_counter()
        ref=scalar(b)
        sec=perf_counter()-start
        print(tag,'cpu',sec,flush=True)
        d=run(tag,b,**kw);compare(tag,ref,d)
        checks.append(dict(tag=tag,count=len(b.pairs),scalar_wall_s=sec,
                           pairs_sha=digest(b.pairs),xyz_sha=digest(b.points),
                           reference_sha={k:digest(x)for k,x in ref.items()},mismatches=0))
        return d
    with Engine() as e:
        errors=rejected(e)
        short=[p for p in cases.values() if len(p[1])<=768 and len(p[0])<=8192]
        b=pack(short)
        s=check('short_warp_vs_scalar',b)
        new=run('short_tiled',b,force_tiled=True,pose_group=4)
        compare('short_tiled',scalar(b),new)
        for i in range(len(short)):compare('forced',one(b,s,i),one(b,new,i))
        b=pack(cases.values())
        d=check('production',b)
        meta=[]
        for i,(k,row)in enumerate(cases.items()):
            q,t=row[:2];a,z=b.offsets[i:i+2]
            m=d['winner'][a:z]
            if k=='horizontal':require(np.max(np.diff(m[m>=0]))>=66 and m[231]<256 and m[232]>=256,'horizontal')
            if k=='vertical':require(np.all(m[232:298]==-1),'vertical')
            if k=='missing':
                un=restore(m,row[2],row[3],len(t))
                require(np.all(un[[8,16,150,180]]==-1) and np.array_equal(un[row[2]],m),'restore')
                identity=restore(np.arange(len(m)),row[2],row[2],len(t))
                require(np.array_equal(np.flatnonzero(identity>=0),row[2])and np.array_equal(identity[row[2]],row[2]),'known map')
            meta.append(dict(label=k,n=len(q),m=len(t),route='fast_warp'if len(t)<=768 and len(q)<=8192 else 'wide_tiled',coarse_best=int(d['coarse'][i]['best']),fine_best=int(d['fine'][i]['best']),skip=d['fine'][i]['skip'],map_sha=digest(m)))
        for gp in [1,2,4]:
            perm=rng.permutation(len(cases))
            rows=list(cases.values());bp=pack(rows[i] for i in perm)
            u=run('perm'+str(gp),bp,pose_group=gp,force_tiled=(gp==2))
            for j,k in enumerate(perm):
                compare(('perm',gp,k),one(b,d,k),one(bp,u,j))
            log[-1]['permutation']=perm
        low=pack([(walk(513),walk(513)),cases['horizontal'],cases['vertical'],(walk(701),walk(769))])
        r=check('low_baseline',low)
        for prefix in [False,True]:
            z=run('prefix'if prefix else 'checkpoint',low,trace_limit=4*40704,force_tiled=True,pose_group=4,prefix_only=prefix)
            st=z['stats']
            require(st['shrunk']and st['serialized']and st['prefix_replays'if prefix else 'checkpoint_replays']and st['trace_bytes']<=4*40704,st)
            for i in range(len(low.pairs)):compare(('strip',prefix,i),one(low,r,i),one(low,z,i))
        for k in [4096,4097]:
            sq=pack([(walk(k),walk(k))])
            r=check('dual'+str(k),sq)
            require(r['stats']['trace_bytes']==((k+127)//128)*((k+255)//256)*40704,'size')
            z=run('dual_low'+str(k),sq,pose_group=4,trace_limit=8*((k+255)//256)*40704)
            compare('dual_low',one(sq,r,0),one(sq,z,0))
        tied=[]
        for n,m in [(3,7),(7,3),(129,258),(258,129),(513,769),(769,513)]:
            x=np.zeros((n,3),'f');y=np.zeros((m,3),'f')
            tied.append((x,y))
        t=pack(tied)
        for flag in [False,True]:
            z=check('end_tie_'+str(flag),t,force_tiled=flag,pose_group=6)
            for i,(x,y)in enumerate(tied):
                st,en=t.offsets[i:i+2]
                # A bottom tie dominates even an equally scoring earlier right endpoint.
                expect=np.full(len(x),-1,'i4')
                zlen=min(len(x),len(y))
                expect[-zlen:]=np.arange(zlen,dtype='i4')
                require(np.all(z['history'][:,st:en]==expect)and np.all(z['coarse']['dp'][i]==min(len(x),len(y))),'terminal tie',i)
        # Explicit unscored tails: semiglobal free start, right edge earlier than bottom,
        # and a right-edge endpoint prior to the last row band.
        frag=walk(33)
        tail=np.vstack([frag,walk(506)+5000.])
        p=pack([(tail,frag),(frag,tail),(tail[::-1],frag[::-1])])
        z=check('free_end_strip',p,force_tiled=True,trace_limit=3*40704)
        for i in range(3):
            st,en=p.offsets[i:i+2]
            refpath=np.full(en-st,-1,'i4')
            if i<2:refpath[:33]=np.arange(33)
            else:refpath[-33:]=np.arange(33)
            require(np.array_equal(z['history'][0,st:en],refpath),'free terminal',i)
    report=dict(status='PASS',tm_mode=1,terminal_tie_cases=6,free_tail_cases=3,seed=409029,library=sha('../libsearch3d_v2_tm1_gpu.so'),ptxas_report=sha('../ptxas_tm1_report.json'),
        baseline='tm1/scalar.cpp independently scans edges, shares rigid_math.h with GPU. Separate external oracle pending.',
        compared='all 18 refitted poses, FP32 DP, FP64 TM, status, rotation errors, complete paths, winner and tie order bytewise. Fine cross-route checks include all values, seed codes, maps, pose and winner.',
        n_cases=len(cases)+2,n_three_way=len(short),lengths=bounds,invalid=errors,cases=meta,runs=log,validation=checks,peak_used_gpu_bytes=max(x['stats']['device_used_bytes']for x in log),
        maxrss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_fallbacks=0,dropped=0,mismatches=0)
    export('../a0_tm1_parity_report.json',report)
if __name__=='__main__':main()
