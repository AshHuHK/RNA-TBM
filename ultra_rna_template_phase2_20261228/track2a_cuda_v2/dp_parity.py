"""Exhaustive reusable buffer parity check. CPU1 and GPU share the exact same arrays."""
from ultra_affine_v2 import *
from itertools import product

def digest(a):
    return None if a is None else hashlib.sha256(memoryview(a).cast('B')).hexdigest()

def fixtures():
    # Repeated bases cause true affine tie alternatives, including gap placement.
    alphabet='ACN'
    words=[''.join(t) for n in range(1,4) for t in product(alphabet,repeat=n)]
    custom=[('A'*12,'A'*8),('A'*8,'A'*12),('ACACAC','CACACA'),('A','C'*45),
            ('N','N'),('A'*44,'U'),('N'*75,'G'*83),('U'*6,'UUUUU'),
            ('A'*88+'CG','CG'+'A'*88),('AAACCCAAAAA','CCCC'),('UANCG','UANCG')]
    lens=[1,2,3,5,7,15,16,23,31,32,33,47,63,64,65,99,127,128,129,200,255,256,
          257,337,338,339,495,496,511,512,513,692,704,738,767,768]
    rng=np.random.default_rng(219)
    def seq(n):
        return ''.join(rng.choice(list('ACGUN'),size=n))
    strings=list(product(words,repeat=2))+custom
    strings.extend((seq(lens[(i*7+j)%len(lens)]),seq(m))
                   for i,m in enumerate(lens) for j in range(3))
    strings.extend([('A'*512,'A'*512),('N'*512,'N'*512),('AC'*256,'CA'*256)])
    flat=[]
    pairs=[]
    off=0
    for s,t in strings:
        pairs.append((off,off+len(s),len(s),len(t),1.))
        off+=len(s)+len(t)
        flat.extend((s,t))
    yield Batch(0,np.frombuffer(''.join(flat).encode(),np.uint8),
                np.array(pairs,dtype=PAIR),len(pairs),'tie_N_gap_width').validate()
    # Actual sparse rows are included in the full compact panel. Add degenerate,
    # very large, signed-zero and fractional distances at every tile boundary.
    pairs=[]
    parts=[]
    off=0
    for i,m in enumerate(lens):
        for j in range(3):
            n=lens[(5*i+13*j)%len(lens)]
            arr=rng.normal(size=(n+m,3)).astype('f4')
            if j==0: arr.fill(-0.0)
            if j==1: arr*=1.e8
            parts.append(arr)
            pairs.append((off,off+n,n,m,[1.,0.125,2.7777777][j]))
            off+=n+m
    yield Batch(2,np.concatenate(parts),np.array(pairs,dtype=PAIR),len(pairs),
                'ties_fractional_sparse_width').validate()


def adversary1():
    rng=np.random.default_rng(223)
    X=[]
    for w in [1,2,3,31,32,33,63,64,65,127,128,129,255,256,257,511,512,513,767,768,769,1025]:
        for n in [1,5,32,71]:
            a=np.array([-0.,0.,-1.5,-8,.4,2.,1.,np.nextafter(np.float32(1),np.float32(2)),
                        np.nextafter(np.float32(-1),np.float32(-2))],dtype='f4')
            X.extend([np.full((n,w),-0.,'f4'),rng.choice(a,(n,w)),rng.normal(size=(n,w)).astype('f4')])
    X.extend([np.zeros((512,512),'f4'),np.zeros((513,511),'f4'),np.full((101,12),-8.,'f4')])
    b=matrices(X)
    return MatrixBatch(b.bank,b.offsets,b.ns,b.ms,b.nq,'matrix_width_ulp_ties')

def check(b,runtimes,cpu):
    results=[]
    gold0=None
    for trace in (False,True):
        (s,m,cuts),_=cpu.run(b,trace)
        if not trace:gold0=s
        assert np.array_equal(s.view('u4'),gold0.view('u4'))
        for name,r in runtimes.items():
            if b.mode==1 and name=='pinned':r.register(b)
            (a,p,idx),st=r.run(b,trace)
            bad=np.flatnonzero(s.view('u4')!=a.view('u4'))
            wrong=np.flatnonzero(m!=p) if trace else []
            if len(bad) or len(wrong) or not np.array_equal(cuts,idx):
                raise ValueError((b.mode,b.name,name,trace,'first differences',bad[:1],wrong[:1]))
            if b.mode==1:
                assert st['fallbacks']==int((b.ms>768).sum())
                assert st['transferred']>=4*sum(int(n)*int(t) for n,t in zip(b.ns,b.ms) if t<=768)
            results.append(dict(backend=name,trace=trace,uint32_diff=len(bad),int32_diff=len(wrong),
                                score_sha=digest(a),path_sha=digest(p),offset_sha=digest(idx),
                                chunks=st['chunks'],fallbacks=st['fallbacks']))
            if b.name=='full' and trace and name=='pinned':
                np.savez_compressed(HERE/f'dp{b.mode}_results.npz',scores=a,maps=p,offsets=idx)
            if b.mode==1 and name=='pinned':r.register(None)
    print(b.mode,b.name,b.work()['pairs'],'OK',flush=True)
    return dict(**b.work(),checks=results)

def main():
    tests=[]
    cpu=Runtime('cpu1')
    with Runtime('page') as page,Runtime('pinned')as pin:
        runtimes=dict(page=page,pinned=pin)
        for b in fixtures():tests.append(check(b,runtimes,cpu))
        tests.append(check(adversary1(),runtimes,cpu))
        for mode in [0,1,2]:
            for b in cases(mode):
                if b.name in ('full','L512'):
                    tests.append(check(b,runtimes,cpu))
        with Runtime('pinned',chunk_bytes=2<<20) as limited:
            m=adversary1()
            r=check(m,{'chunked':limited},cpu)
            assert all(x['chunks']>1 for x in r['checks'])
            tests.append(r)
        for x in (np.nan,np.inf,-np.inf):
            for m in [4,769]:
                b=matrices([np.full((3,m),x,dtype='f4')])
                try:pin.run(b)
                except ValueError as ex:assert 'nonfinite' in str(ex)
                else:raise AssertionError('accepted invalid matrix')
        b=matrices([np.ones((4,3),'f4')])
        b.offsets[-1]-=1
        try:pin.run(b)
        except ValueError:pass
        else:raise AssertionError('accepted bad offsets')
        b=matrices([np.ones((4,3),'f4')])
        (s,m,_),_=pin.run(b,copy=True)
        first=s.copy(),m.copy()
        b.bank.fill(-2.)
        changed,_=pin.run(b)
        assert not np.array_equal(first[0],changed[0]) and np.array_equal(m,first[1]) and np.array_equal(s,first[0])
    try:pin.run(b)
    except RuntimeError:pass
    else:raise AssertionError('use after close was accepted')
    doc=dict(tests=tests,nonfinite_rejected=6,malformed_offsets_rejected=True,closed_rejected=True,
             independent_copy=True,changed_input_recomputed=True,verdict='PASS')
    (HERE/'dp_parity.json').write_text(json.dumps(doc,indent=2,sort_keys=True)+'\n')
if __name__=='__main__':main()
