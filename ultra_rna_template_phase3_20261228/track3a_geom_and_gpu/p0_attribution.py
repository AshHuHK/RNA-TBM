"""Read-only crosscheck of Track 3B's P0 counters. No classifier or GPU invoked."""
from pathlib import Path
import hashlib,json
ROOT=Path(__file__).resolve().parent
def main():
    rel=Path('../track3b_pkg_and_cpu/profile_classify_pack.json')
    raw=(ROOT/rel).read_bytes()
    data=json.loads(raw)
    modes={}
    for mode in ('fresh','reuse'):
        rec=data[mode]
        assert rec['files_matching_A']==180
        stages=rec['stages']
        waves=[]
        for i in range(3):
            label='affine_R'+str(i)
            a=stages['classify']
            cells=a['cells'][label]
            waves.append(dict(wave=i,classify_matrices=a['calls'][label],cells=cells,fp32_bytes=4*cells,
                              pack_path0=stages['pack']['calls'][label]))
        assert [w['classify_matrices']+w['pack_path0']for w in waves]==[71991,70341,54858]
        direct=stages['pack']['calls']['align']
        assert direct==3654 and rec['mode1']==sum(w['classify_matrices']+w['pack_path0']for w in waves)+direct==200844
        total={k:sum(w[k]for w in waves) for k in waves[0] if k!='wave'}
        modes[mode]=dict(waves=waves,totals=total,direct_pack_align=direct,mode1=rec["mode1"],
                         coverage={k:v['coverage']for k,v in stages.items()})
    assert modes['fresh']['waves']==modes['reuse']['waves']
    out=dict(source=str(rel),source_sha256=hashlib.sha256(raw).hexdigest(),modes=modes,
             scope="cross-check of 3B P0 1-worker counters, payload excludes metadata and paths",
             p1_execution="NOT_RUN",p1_disposition="EXPERIMENTAL_ONLY",default_change=False,
             reason="Joint P0 gates pending, no controlled 1w or 4w GPU experiment in this delivery")
    print(json.dumps(modes['fresh'],indent=2))
    (ROOT/'p0_peer_counts.json').write_text(json.dumps(out,sort_keys=True,indent=2)+'\n')
if __name__=='__main__':main()
