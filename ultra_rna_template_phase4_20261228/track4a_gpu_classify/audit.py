from support import *
from ultra_rtbm import reference
from gpu_classify_adapter import GPUClassifyEngine,_threads

def main(tag):
    verify()
    allkeys=tag.startswith('audit_all')
    out=HERE/'runs'/tag
    out.mkdir(parents=True,exist_ok=False)
    sums=np.zeros((3,3),np.int64)
    stop=np.zeros(5,np.int64)
    stats=[]
    with make(out)as api:
        session=api._prepare('cpu-exact')
        e=session.e
        no_gpu()
        print('prepared',session.setup,flush=True)
        items=e.Q if allkeys else [e.Q[k]for k in (0,22,58)]
        with GPUClassifyEngine(session,audit=True)as engine:
            print('device',engine.init_s,engine.resources,flush=True)
            e.alignall=engine.classify_query
            for i,a in enumerate(items):
                try:
                    e.counts.fill(0)
                    t=reference.full(e,a,out,True)
                    r=dict(engine.last_stats,**_threads(),timing=t)
                    assert r['count']==a['n_eligible_chains']
                    for j,k in enumerate(('steps','wave_cells','positions')):sums[j]+=r[k]
                    stop+=r['stop']
                    print(i,a['key'],r['steps'],r['stop'],round(r['compute'],3),flush=True)
                    stats.append(r)
                    jsonl(tag+'.jsonl',r)
                except BaseException:
                    print('FAILED at',i,a['key'],flush=True)
                    raise
    check=compare(out,items)
    data=dict(steps=sums[0].tolist(),wave_cells=sums[1].tolist(),positions=sums[2].tolist(),stops=stop.tolist(),
        files=check,measures={k:sum(r[k] for r in stats)for k in ['sp','meta','returned','uid_pairs','h2d','compute','d2h']},
        high={k:max(r[k]for r in stats)for k in ['slot_used','assets','dev','hi','threads','rss_kib']},
        audit_differences=0,scope='cor + every active scoring matrix, affine FP32 score, int32 traceback, stop tags, final int16 map')
    if allkeys:
        assert data['steps']==[70773,69152,54017] and data['wave_cells']==[603032992,584487916,502256327]
        assert data['measures']['sp']==520771024 and data['measures']['returned']==11871902
        assert data['measures']['uid_pairs']==19728
    print(data,flush=True)
    save(tag+'.json',data)

if __name__=='__main__':main(sys.argv[1])
