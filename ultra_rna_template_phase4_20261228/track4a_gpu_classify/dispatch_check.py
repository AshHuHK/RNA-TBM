"""Exercise the package facade and failure cleanup in one and three processes."""
from support import *
from integration import Engine4
def main(tag,n):
    verify()
    assert json.loads((HERE/'audit_all.json').read_text())['audit_differences']==0
    root=HERE/'runs'/tag
    root.mkdir(parents=True,exist_ok=False)
    data=[]
    with Engine4(manifest=MANIFEST,out_dir=root,workers=n)as eng:
        for iteration in range(2):
            keys=None if iteration==0 else ['6Z1P_Aa','4JRC_B','2LJJ_A','5FW3_A','6ND4_2','5XY3_4']
            a=time.perf_counter()
            res=eng.search_full(keys,backend='cuda-exact')
            elapsed=time.perf_counter()-a
            d=eng._dispatch
            items=[eng._session.e.Q[x['index']]for x in res.records]
            if keys:assert [a['key']for a in items]==keys
            verify_files=compare(res.directory,items)
            assert len({r['pid'] for r in d.work_stats})==d.n
            row=dict(iteration=iteration,wall_s=elapsed,check=verify_files,processes=d.n,
                     rss=adapter._threads(d.pids),run=res.directory.name,keys=len(items),
                     stats=d.work_stats)
            print(iteration,elapsed,verify_files,d.peaks,flush=True)
            data.append(row)
        # Inject a request that fails validation. The engine must be reusable.
        try:d.gpu.classify_query(dict(items[0]))
        except ValueError:pass
        else:raise AssertionError('unapproved query passed')
        closed=d.gpu
    assert closed.closed
    try:closed.classify_query(0)
    except RuntimeError:pass
    else:raise AssertionError('closed GPU engine')
    assert all(not Path(f'/proc/{pid}').is_dir()for pid in d.pids)
    save(tag+'.json',data)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
