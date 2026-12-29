"""Recheck all 54 US-align winning rows, including the six named diagnostics."""
from verify_fine import *
def independent_irls(x,y,m,n,scale):
    q=x[m>=0].astype('d');t=y[m[m>=0]].astype('d')
    if len(q)<3:return None
    w=np.ones(len(q));high=-1.
    for _ in range(4):
        w=w/w.sum()
        u=w@q;v=w@t
        U,S,V=np.linalg.svd(((q-u)*w[:,None]).T@(t-v))
        if S[1]<=max(1,S[0])*1e-10:return None
        if np.linalg.det(U@V)<0:
            if S[1]-S[2]<=max(1,S[0])*1e-10:return None
            U[:,-1]*=-1
        dist2=np.sum(((q-u)@(U@V)-(t-v))**2,axis=1)
        inv=1/(1+dist2*scale)
        high=max(high,inv.sum()/n)
        w=inv*inv
    return high
def main():
    sample={'6svs_1':(2126,.3833,.6146),'3f4h_2':(194,.0966,.3181),'2k96_1':(568,.2474,.4507),
            '5xwp_2':(1313,.1342,.3191),'4jrc_1':(1794,.2342,.4234),'4x4o_2':(890,.3235,.4820)}
    lib=c.CDLL(str(ROOT/'libverify_fine.so'))
    test=lib.verify_fine
    test.argtypes=[P,I,P,I,c.c_float]+[P]*6;test.restype=None
    a,m,_=read_inputs();bank=Bank(a)
    new=json.loads(Path('../dev54_tm1_results.json').read_bytes())['queries']
    old=json.loads(Path('../dev54_search3d_v2_results.json').read_bytes())['queries']
    pairs=[]
    for r in new:
        q,qi,_=bank.data[r['pool_row_id']]
        t,ti,_=bank.data[r['reference_compare']['usalign_top4'][0]]
        pairs.append((q,t,qi,ti))
    b=pack(pairs);ref=scalar(b)
    with Engine()as e:
        gpu=e.run(b,history=True,fine=True,pose_group=6)
        tile=e.run(b,history=True,fine=True,force_tiled=True,pose_group=3)
    for k in ref:require(gpu[k].tobytes()==ref[k].tobytes()==tile[k].tobytes(),'coarse',k)
    for k in ['fine','fine_winner']:require(gpu[k].tobytes()==tile[k].tobytes(),'fine',k)
    rows=[];special=[];errors=[]
    for i,(r,o,inputs)in enumerate(zip(new,old,pairs)):
        Q,T,iq,it=inputs
        start,end=b.offsets[i:i+2];scale=float(b.pairs[i]['scale'])
        base=ref['coarse'][i:i+1];win=ref['winner'][start:end]
        maps,why,loc=anchors(Q,T,iq,it,base['pose'][0],win)
        f=np.zeros(1,FINE);out=np.empty(len(Q),'i4')
        test(ptr(Q),len(Q),ptr(T),len(T),scale,ptr(base),ptr(win),ptr(maps),ptr(why),ptr(f),ptr(out))
        for h,k in enumerate(('start_q','start_t','length')):f[0][k]=loc[:,h]
        require(f.tobytes()==gpu['fine'][i].tobytes()and out.tobytes()==gpu['fine_winner'][start:end].tobytes(),'fine',i)
        for step,path in enumerate(ref['history'][:,start:end]):
            test_tm=independent_irls(Q,T,path,len(Q),scale)
            if test_tm is not None:errors.append(abs(base['tm'][0,step]-test_tm))
        z=r['reference_compare'];j=z['usalign_top4'][0]
        require(f['tm'][0]==z['usalign_row_tm1']and r['tid']==o['tid'],'alignment')
        v=dict(tid=r['tid'],row=j,tm0_same_row=z['usalign_row_tm0'],tm0_best_row=o['exhaustive']['top4_rows'][0],tm0_best=z['tm0_exhaustive_top1'],
               tm1_same_row=f['tm'][0],tm1_orig_L=z['usalign_row_tm1_orig_L'],tm1_step=f['best'][0],tm1_best_row=r['exhaustive']['top4_rows'][0],
               tm1_best=z['tm1_exhaustive_top1'],us_align=z['usalign_tm'],coarse_rank=z['usalign_row_rank'],in_shortlist=j in r['G1_tm1']['top128'])
        if r['tid'] in sample:
            row,t0,t1=sample[r['tid']]
            require(row==j,'diagnostic identity')
            v.update(spec_legacy=t0,spec_tm1=t1,legacy_reproduced_at_4dp=round(v['tm0_same_row'],4)==t0,tm1_reproduced_at_4dp=round(float(v['tm1_same_row']),4)==t1,
                tm1_all18=base['tm'][0],tm1_all48=f['values'][0],starts=loc,skip=f['skip'][0])
            special.append(v)
        rows.append(v)
    require(len(special)==6 and len(rows)==54 and len(errors)>900 and max(errors)<1.e-9,'IRLS',len(errors),max(errors))
    report=dict(n_us_top1_checked=len(rows),mismatches_scalar_warp_tile=0,irls_numpy_svd_checked=len(errors),irls_numpy_degenerate_skipped=54*18-len(errors),irls_max_abs_delta=max(errors),
        note='Full scalar/warp/tiled verification with common Jacobi primitives. Separate NumPy SVD refits all nondegenerate coarse paths four rounds. Same-pair means identical template ID, not per-query maximum.',
        reference_table_size=6,spec_legacy_same_row_matches=sum(v['legacy_reproduced_at_4dp']for v in special),spec_tm1_same_row_matches=sum(v['tm1_reproduced_at_4dp']for v in special))
    print(report)
    export('../tm1_pair_audit.json',dict(**report,rows=rows))
if __name__=='__main__':main()
