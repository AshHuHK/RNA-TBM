from measurement import check_lock,stamp,session,now
from ultra_affine_v2 import *
from dp_parity import digest
import sys

def worker(rep,backend,mode):
    check_lock()
    subsets=list(cases(mode))
    full=subsets[0]
    t=time.perf_counter_ns()
    rt=Runtime(backend)
    init_ms=(time.perf_counter_ns()-t)/1e6
    t=time.perf_counter_ns()
    if backend=='pinned' and mode==1:rt.register(full)
    register_ms=(time.perf_counter_ns()-t)/1e6
    def measure(b,trace,phase,copy=False):
        begin=now()
        (score,path,idx),stats=rt.run(b,trace,copy)
        end=now()
        if backend!='cpu4':
            if phase in ('view','copy'): assert stats['grows']==0
            if mode==1:assert stats['transferred']>=b.bank.nbytes
        stamp(dict(rep=rep,backend=backend,trace=trace,phase=phase,begin=begin,end=end,
                   score_sha=digest(score),path_sha=digest(path),init_ms=init_ms,
                   register_ms=register_ms,**b.work(),**stats))
    measure(full,False,'first')
    measure(full,True,'growth')
    for trace in [False,True]:
        measure(full,trace,'view')
        if backend!='cpu4':measure(full,trace,'copy',True)
    for b in subsets[1:]:
        if mode==1 or b.name in ('batch1','one_pair'):
            for trace in [False,True]:measure(b,trace,'view')
    t=time.perf_counter_ns()
    rt.close()
    stamp(dict(rep=rep,backend=backend,phase='close',mode=mode,
               teardown_ms=(time.perf_counter_ns()-t)/1e6))

def jobs():
    for rep in range(6):
        for mode in [0,1,2]:
            names=['cpu4','page','pinned']
            # Alternate the order of both GPU cohorts relative to scalar.
            if rep%2:names.reverse()
            for backend in names: yield ['bench_dp.py','worker',str(rep),backend,str(mode)]

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3],int(sys.argv[4]))
    elif sys.argv[1]=='all':
        assert json.load(open('dp_parity.json'))['verdict']=='PASS'
        session('dp',jobs())
