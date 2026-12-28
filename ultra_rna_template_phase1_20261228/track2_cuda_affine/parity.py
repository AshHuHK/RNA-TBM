"""Exhaustive pre-timing parity check. CPU1 and GPU share the exact same arrays."""
from ultra_affine import *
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

def check(b,cpu,gpu,save=True):
    (cs,_,_),_=cpu.run(b,False)
    (gs,_,_),_=gpu.run(b,False)
    (ct_s,ct_m,ct_i),_=cpu.run(b,True)
    (gt_s,gt_m,gt_i),_=gpu.run(b,True)
    assert np.array_equal(ct_i,gt_i)
    scores0=np.flatnonzero(cs.view('u4')!=gs.view('u4'))
    scores1=np.flatnonzero(ct_s.view('u4')!=gt_s.view('u4'))
    cross=np.flatnonzero(cs.view('u4')!=ct_s.view('u4'))
    paths=np.flatnonzero(ct_m!=gt_m)
    info={**b.work(), 'scores_uint32_diff':len(scores0),
          'trace_scores_uint32_diff':len(scores1),'cpu_score_vs_trace_diff':len(cross),
          'maps_int32_diff':len(paths),'maps_total':gt_m.size,
          'score_sha256':digest(gs),'trace_score_sha256':digest(gt_s),
          'path_sha256':digest(gt_m),'offset_sha256':digest(gt_i),
          'pair_sha256':digest(b.pairs),'bank_sha256':digest(b.bank)}
    ok=not any(map(len,[scores0,scores1,cross,paths]))
    if not ok:
        inds=[a[0] for a in (scores0,scores1,cross) if len(a)]
        if len(paths):
            x=paths[0]
            i=int(np.searchsorted(gt_i,x,side='right')-1)
            inds.append(i)
            info['first_path_difference']=[i,int(x-gt_i[i]),int(ct_m[x]),int(gt_m[x])]
        i=int(min(inds))
        info['first_bad_pair']=dict(index=i,pair=b.pairs[i].tolist(),
            score_bits=[int(a.view('u4')[i]) for a in (cs,gs,ct_s,gt_s)])
    info['verdict']='PASS' if ok else 'FAIL'
    if save and b.name=='full':
        np.savez_compressed(HERE/f'mode{b.mode}_outputs.npz',scores=gs,trace_scores=gt_s,
                            mapping=gt_m,offsets=gt_i,pairs=b.pairs)
    return info

def main():
    cpu,gpu=Runtime('cpu1'),Runtime('gpu')
    info=dict(reference_sha256=digest(np.fromfile(AUDIT/'affine_ref.so',dtype='u1')),
              lib_sha256=digest(np.fromfile(HERE/'libultra_affine.so',dtype='u1')),
              tests=[])
    def record(batch):
        r=check(batch,cpu,gpu)
        info['tests'].append(r)
        print(batch.mode,batch.name,r['verdict'],r['pairs'],r['maps_total'],flush=True)
    for b in fixtures():
        record(b)
    for mode in (0,2):
        for b in cases(mode):
            if b.name in ('full','L512','one_pair'):
                record(b)
    # The optional Python adapter returns normalized binary64 in Python division order.
    d=json.loads((FROZEN/'dev2171_uid_map.json').read_text())['uid_to_seq']
    qs=json.loads((FROZEN/'dev60_manifest.json').read_text())['queries']
    golden=np.load(HERE/'mode0_outputs.npz',allow_pickle=False)
    pos=0
    for q in qs:
        ts=[d[str(u)] for u in q['eligible_uids']]
        normalized,p=nw(q['seq'],ts,True,gpu)
        want=np.array([float(v)/(len(q['seq'])+len(t)) for v,t in
                       zip(golden['scores'][pos:pos+len(ts)],ts)])
        assert np.array_equal(normalized.view('u8'),want.view('u8'))
        a,b=golden['offsets'][[pos,pos+len(ts)]]
        assert np.array_equal(golden['mapping'][a:b],p.ravel())
        pos+=len(ts)
    golden.close()
    assert pos==19728
    info['adapter_uids_compared']=pos
    info['verdict']='PASS' if all(r['verdict']=='PASS' for r in info['tests']) else 'FAIL'
    (HERE/'parity_track2.json').write_text(json.dumps(info,sort_keys=True,indent=2)+'\n')
    print(info['verdict'],flush=True)
    if info['verdict']!='PASS':raise SystemExit(1)

if __name__=='__main__':
    main()
