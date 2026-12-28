"""Cross-check 12 independent submissions against all five full-batch arrays."""
import numpy as np, json
from checks import HERE,PANEL,digest,prepare_panel,no_cuda,resources,save,verify_lock
from locked import now
def main():
    verify_lock()
    b=prepare_panel(PANEL)
    raw=[json.loads(line)for line in (HERE/'extra.jsonl').read_text().splitlines()]
    keys=[r for r in raw if r['phase']=='single']
    assert len(keys)==84
    checked=[]
    with np.load(HERE/'geom_cpu4.npz',allow_pickle=False)as data:
        all5=dict(data)
    for i in range(b.nq):
        first,last=i*b.nt,(i+1)*b.nt
        off=all5['cuts'][first:last+1]
        sub=dict(result=all5['result'][first:last],best_tm=all5['best_tm'][first:last],
                 order=all5['order'][i:i+1],cuts=off-off[0],paths=all5['paths'][off[0]:off[-1]])
        expected={k:digest(a)for k,a in sub.items()}
        rows=[r for r in keys if r['key_index']==i]
        assert len(rows)==7 and all(r['sha']==expected and r['q_rows']==[b.q_rows[i]]for r in rows)
        assert np.array_equal(np.sort(sub['order'][0]),np.arange(b.nt))
        assert np.array_equal(np.diff(off),b.pairs['n'][first:last])
        assert np.all(sub['paths']>=-1)
        path=sub['paths'].reshape(b.nt,-1)
        lengths=b.pairs['m'][first:last,None]
        assert (path<lengths).all()
        # Linear, in-range compact template indices. -1 denotes unmatched positions.
        prefix=np.maximum.accumulate(path,axis=1)
        assert np.all((path[:,1:]==-1)|(path[:,1:]>prefix[:,:-1]))
        checked.append(dict(idx=i,q_row=b.q_rows[i],keys_checked=len(rows),
                            pairs=b.nt,n=path.shape[1],map_start=int(off[0]),map_end=int(off[-1]),
                            sha256=expected))
    no_cuda()
    save("single_validation.json",dict(verdict="PASS",keys=checked,validated=len(keys),
         pairs=sum(r["pairs"]for r in checked),positions=b.map_entries,**resources()))
    print(now(),len(keys),"all five match slices, indices checked",b.map_entries)
if __name__=='__main__':main()
