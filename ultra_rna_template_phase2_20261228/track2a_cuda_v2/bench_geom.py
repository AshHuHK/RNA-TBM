"""Frozen P=4,I=3 search. One cold+warm pass then twelve real single-query launches."""
from measurement import check_lock,stamp,session,now
from rigid import *
from dp_parity import digest
import sys,json

def worker(rep,backend):
    check_lock()
    batches=list(panels())
    t=time.perf_counter_ns()
    rt=Geometry(backend)
    init_ms=(time.perf_counter_ns()-t)/1e6
    def measure(b,phase):
        begin=now()
        data,stats=rt.search(b)
        end=now()
        if backend=='gpu' and phase!='first':assert not stats['grows']
        assert np.isfinite(data['best_tm']).all()
        stamp(dict(rep=rep,backend=backend,phase=phase,begin=begin,end=end,
                   init_ms=init_ms,**b.work(),**stats,sha={k:digest(a)for k,a in data.items()}))
    measure(batches[0],'first')
    for b in batches:measure(b,'warm')
    t=time.perf_counter_ns()
    rt.close()
    stamp(dict(rep=rep,backend=backend,phase='close',teardown_ms=(time.perf_counter_ns()-t)/1e6))

def jobs():
    for rep in range(6):
        names=['cpu4','gpu']
        if rep%2:names.reverse()
        for backend in names:yield ['bench_geom.py','worker',str(rep),backend]

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3])
    elif sys.argv[1]=='all':
        assert json.load(open('geom_parity.json'))['verdict']=='PASS'
        session('geom',jobs())
