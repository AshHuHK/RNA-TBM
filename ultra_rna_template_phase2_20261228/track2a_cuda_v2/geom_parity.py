"""Independent NumPy reference, guard tests, and all twelve paths for every pair."""
import sys,json,hashlib,importlib.util,resource,os
from rigid import *
from dp_parity import digest

TMP=HERE/'tmp'
METRIC=HERE.parents[2]/'work_tbm_upperbound_20261225/scripts/tbm_metrics.py'
spec=importlib.util.spec_from_file_location('tm_numpy_ref',METRIC)
MET=importlib.util.module_from_spec(spec)
spec.loader.exec_module(MET)

def save(tag,value):
    (HERE/f'{tag}.json').write_text(json.dumps(value,indent=2,sort_keys=True)+'\n')

def probes(runner):
    rng=np.random.default_rng(223)
    ref=np.array([[-1,0,0],[0,1,0],[0,0,1]],'f4')
    p=rng.normal(size=(16,3)).astype('f4')
    line=np.stack([np.arange(6),np.zeros(6),np.zeros(6)],axis=1).astype('f4')
    near=line.copy()
    near[2,1]=1.e-7
    ball=np.r_[np.eye(3),-np.eye(3)].astype('f4')
    plane=ball[[0,1,3,4]]
    r=np.array([[0,-1.,0],[1.,0,0],[0,0,1]],'f4')
    ex=[(p[:2],p[:2]),(p[:1],p[:1]),(p[:0],p[:0]),(p,np.zeros_like(p)),
        (line,line),(near,near),(ball,ball@ref),(p,p@ref),
        (plane,plane@r+3),(p,p@r+1),(plane[:3],plane[:3]+4)]
    expected=[1,1,1,2,3,3,4,5,0,0,0]
    for i in range(160):
        x=rng.normal(size=(4+i%90,3)).astype('f4')
        y=rng.normal(size=x.shape).astype('f4')
        ex.append((x,y))
    prior=np.tile(np.vstack([r.T,[22.,-3.,1.]]),(len(ex),1,1))
    pos,flags=runner.fit(ex,prior)
    assert flags[:len(expected)].tolist()==expected,(flags[:len(expected)],expected)
    err=[]
    for i,(x,y) in enumerate(ex):
        if flags[i] in (1,2,3,4):
            assert np.array_equal(pos[i],prior[i]) and i<7
        else:
            R,t,rms=MET.kabsch_fit(x,y)
            rot=pos[i,:3].T
            v=np.sqrt(np.mean(np.square(x@rot+pos[i,3]-y).sum(1)))
            err.append([abs(v-rms),np.abs(rot-R).max(),np.abs(pos[i,3]-t).max(),
                        abs(np.linalg.det(rot)-1),np.max(np.abs(rot.T@rot-np.eye(3)))])
    dif=np.array(err).max(0)
    assert max(dif)<1.e-8,dif
    return dict(n=len(ex),cases=flags[:len(expected)].tolist(),retained=7,
                max_rms_rotation_translation_det_orth=dif.tolist(),
                pose_sha=digest(pos),status_sha=digest(flags))

def run_side(backend):
    tag='geom_'+backend
    batch=next(panels())
    with Geometry(backend)as g:
        probe=probes(g)
        print('Fit checks',backend,probe,flush=True)
        d,st=g.search(batch,audit=True)
        assert d['history'].shape==(12,14594220)
        hist=d.pop('history')
        assert np.isfinite(d['result']['tm']).all() and np.isfinite(d['result']['dp']).all()
        details=dict(probes=probe,backend=backend,per_step_path_sha=[digest(k)for k in hist],
                     output_sha={k:digest(v) for k,v in d.items()},panel_sha=digest(batch.bank))
        if backend=='cpu4':
            np.save(TMP/'all_12_cpu_paths.npy',hist,allow_pickle=False)
        else:
            cpu=np.load(TMP/'all_12_cpu_paths.npy',mmap_mode='r',allow_pickle=False)
            details['path_int32_diffs']=[int(np.count_nonzero(x!=y)) for x,y in zip(cpu,hist)]
            details['path_elements']=hist.size
        np.savez_compressed(HERE/f'{tag}.npz',**d)
        details.update(threads=len(os.listdir('/proc/self/task')),rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        assert details['threads']<=6 and details['rss_kib']<64*1024**2
        save(tag,details)
        print('Outputs',tag,details.get('path_int32_diffs'),flush=True)

def check_numerics(d):
    batch=next(panels())
    samples=np.linspace(0,len(batch.pairs)-1,1024,dtype=int)
    errors=[]
    skipped=0
    for i in samples:
        item=d['result'][i]
        if item['status'][4+item['best']] in (1,2,3,4):
            skipped+=1
            continue
        a,b,n,m,scale=batch.pairs[i].tolist()
        path=d['paths'][d['cuts'][i]:d['cuts'][i+1]]
        mask=path>=0
        assert np.all(np.diff(path[mask])>0)
        x=batch.bank[a:a+n][mask]
        y=batch.bank[b:b+m][path[mask]]
        R,t,rms=MET.kabsch_fit(x,y)
        got=item['pose']
        diff=x@R+t-y
        tm=np.sum(1./(1.+(diff*diff).sum(axis=1)*scale))/float(n)
        rms2=np.sqrt(np.mean(np.square(x@got[:3].T+got[3]-y).sum(1)))
        errors.append([abs(rms-rms2),np.abs(got[:3].T-R).max(),np.abs(got[3]-t).max(),
                      abs(tm-d['best_tm'][i])])
    e=np.array(errors).max(0)
    return dict(n=len(errors),excluded_by_guard=skipped,max_rms_rotation_translation_tm=e.tolist(),
                numpy_reference_sha=hashlib.sha256(METRIC.read_bytes()).hexdigest())

def compare():
    def load(side):
        with np.load(HERE/f'geom_{side}.npz',allow_pickle=False) as z:return dict(z)
    a,b=load('cpu4'),load('gpu')
    c=json.loads((HERE/'geom_cpu4.json').read_text())
    g=json.loads((HERE/'geom_gpu.json').read_text())
    x,y=a['result'],b['result']
    assert c['panel_sha']==g['panel_sha']
    assert np.array_equal(a['cuts'],b['cuts'])
    assert not (np.isnan(y['tm']).any() or np.isinf(y['tm']).any())
    valid=lambda z: (z==0)|(z==5)
    good=valid(x['status']).all(1)
    tm_error=np.abs(a['best_tm']-b['best_tm'])
    matrixdiff=lambda name:int(np.count_nonzero(a[name]!=b[name]))
    statuses=lambda st:np.bincount(st.ravel(),minlength=6).tolist()
    ix=np.arange(len(x))
    raw=dict(pairs=len(x),dp_calls=int(x['dp'].size),dp_cells=11515133280,
        step_path_elements=g['path_elements'],step_path_positions_different=g['path_int32_diffs'],
        dp_uint32_diffs=int(np.count_nonzero(x['dp'].view('u4')!=y['dp'].view('u4'))),
        max_non_degenerate_delta_tm=float(tm_error[good].max()),max_all_delta_tm=float(tm_error.max()),
        max_all_step_delta_tm=float(np.abs(x['tm']-y['tm']).max()),
        max_selected_transform_delta=float(np.abs(x['pose']-y['pose']).max()),
        seed_choices_different=int(np.count_nonzero(x['best']//3!=y['best']//3)),
        iteration_choices_different=int(np.count_nonzero(x['best']%3!=y['best']%3)),
        best_path_diffs=matrixdiff('paths'),best_pose_histogram=np.bincount(y['best'],minlength=12).tolist(),
        max_orthogonal_error=float(y['orthogonal_error'].max()),
        max_determinant_error=float(y['det_error'].max()),
        degenerate_pairs_cpu=int((~good).sum()),degenerate_pairs_gpu=int((~valid(y['status']).all(1)).sum()),
        statuses_cpu= statuses(x['status']),statuses_gpu=statuses(y['status']),
        seeds_statuses_gpu=statuses(y['status'][:,:4]),refit_statuses_gpu=statuses(y['status'][:,4:]),
        guard_state_diffs=int(np.count_nonzero(x['status']!=y['status'])),
        rank_positions_different=matrixdiff('order'),top1_different=int((a['order'][:,0]!=b['order'][:,0]).sum()),
        top8_different=int((a['order'][:,:8]!=b['order'][:,:8]).any(1).sum()),
        numpy=check_numerics(b),probe_status_equal=c['probes']['status_sha']==g['probes']['status_sha'],
        probe_pose_equal=c['probes']['pose_sha']==g['probes']['pose_sha'])
    assert np.array_equal(y['tm'][ix,y['best']],b['best_tm'])
    ok=(raw['max_non_degenerate_delta_tm']<=1e-5 and raw['guard_state_diffs']==0
        and raw['max_orthogonal_error']<1.e-8 and raw['max_determinant_error']<1.e-8
        and raw['probe_status_equal'] and raw['numpy']['max_rms_rotation_translation_tm'][-1]<=1.e-5)
    raw['verdict']='PASS' if ok else 'FAIL'
    save('geom_parity',raw)
    print(json.dumps(raw,indent=2))
    if not ok:raise SystemExit(1)
if __name__=='__main__':
    if sys.argv[1] in ('cpu4','gpu'):run_side(sys.argv[1])
    else:compare()
