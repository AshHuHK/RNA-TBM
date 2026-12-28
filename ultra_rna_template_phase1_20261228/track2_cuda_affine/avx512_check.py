"""Optional paired AVX-512 vs identical frozen CPU scalar wrapper. Mode 0 only."""
import resource
from bench import assert_lock,timestamp
from ultra_affine import *
from parity import digest,fixtures

class Avx(Runtime):
    def __init__(self,workers):
        super().__init__(f'cpu{workers}')
        args=self.fun.argtypes
        self.lib=ct.CDLL(str(HERE/'libavx512.so'))
        self.fun=self.lib.ua_avx
        self.fun.argtypes=args
        self.fun.restype=ct.c_int

def verify(b,scalar,avx):
    z={}
    for t in (False,True):
        (s,p,c),_=scalar.run(b,t)
        (u,v,d),_=avx.run(b,t)
        ds=int(np.count_nonzero(s.view('u4')!=u.view('u4')))
        dp=int(np.count_nonzero(p!=v)) if t else 0
        assert not (ds or dp) and np.array_equal(c,d)
        z[str(int(t))]=dict(score_diff=ds,path_diff=dp,score_sha256=digest(s),path_sha256=digest(p))
    return dict(**b.work(),results=z)

def main():
    assert_lock()
    start=timestamp()
    full=next(cases(0))
    reference={w:Runtime('cpu'+str(w)) for w in (1,4)}
    vector={w:Avx(w) for w in (1,4)}
    avxchecks=[verify(b,reference[4],vector[4]) for b in
               [next(fixtures()),list(cases(0))[-1],full]]
    ref=avxchecks[-1]['results']
    rows=[]
    with open(HERE/'avx512_times.jsonl','w') as fh:
        for w in (1,4):
            for trace in (False,True):
                for rep in range(-1,6):
                    steps=[('scalar',reference[w]),('avx512',vector[w])]
                    for name,fn in (steps[::-1] if rep%2 else steps):
                        begin=timestamp()
                        (s,p,off),r=fn.run(full,trace)
                        end=timestamp()
                        assert digest(s)==ref[str(int(trace))]['score_sha256']
                        assert digest(p)==ref[str(int(trace))]['path_sha256']
                        row=dict(backend=name,trace=trace,workers=w,rep=rep,
                                 start_utc=begin,end_utc=end,**r)
                        rows.append(row)
                        print(json.dumps(row),file=fh,flush=True)
                print(timestamp(),w,trace,flush=True)
    summary=[]
    for w in (1,4):
        for t in (False,True):
            def get(name):
                return np.array([r['wall_ms'] for r in rows if r['workers']==w and
                                 r['trace']==t and r['rep']>=0 and r['backend']==name])
            a,b=get('scalar'),get('avx512')
            assert a.shape==b.shape==(6,)
            summary.append(dict(workers=w,trace=t,scalar_ms=float(np.median(a)),
                                avx_ms=float(np.median(b)),paired=float(np.median(a/b))))
    out=dict(lock_start_utc=start,lock_end_utc=timestamp(),threads=len(os.listdir('/proc/self/task')),
             rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
             tests=avxchecks,full=summary)
    assert out['threads']==4 and out['rss_kib']<=64*1024**2
    (HERE/'avx512.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(summary)

if __name__=='__main__':
    main()
