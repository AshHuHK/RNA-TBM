"""Check nested records for accidental sharing after public conversion."""
import numpy as np
from checks import GeometryEngine,verify_lock,PAIR,no_cuda
from locked import now
import sys

def main():
    verify_lock()
    x=np.arange(36,dtype="f4").reshape(12,3)%7
    p=np.array([(0,6,3,3,.5),(0,9,3,3,.5),(3,6,3,3,.4),(3,9,3,3,.4)],PAIR)
    b=dict(bank=x,pairs=p,nq=2)
    backend=sys.argv[1] if len(sys.argv)>1 else "cpu4"
    with GeometryEngine(backend)as g,g.search_borrowed(b)as v:
        raw=v._arrays['result']
        cand={'tolist':v.result.tolist()[0][0], 'record':v.result[0]['tm'],
              'slice':v.result[:1].tolist()[0][0], 'np_array':np.asarray(v.result)['tm'],
              'object':np.array(v.result,dtype=object)[0][0]}
        alias={k:bool(np.shares_memory(raw,a))for k,a in cand.items()}
        print(now(),backend,np.__version__,alias,flush=True)
        assert not any(alias.values()),"structured record escapes lease"
    if backend=="cpu4":no_cuda()
if __name__=='__main__':main()
