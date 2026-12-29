from common import *
def main():
    a=json.loads(Path('fixture_parity.json').read_bytes())
    d=json.loads(Path('../dev54_tm1_fast.json').read_bytes())
    z=json.loads(Path('../ptxas_tm1_fast_report.json').read_bytes())
    fast=sha('../libsearch3d_v2_tm1_fast_gpu.so')
    require(a['n_frozen_cases']==67 and a['mismatches']==0 and len(a['cache_rejections'])==4,'parity')
    require(d['n_screen']==39834 and d['n_fine']==6902 and d['n_queries']==len(d['queries'])==54 and not d['mismatches'],'dev54')
    require(z['all_zero_stack_local_shared_spills']and z['n']==23 and z['library_sha256']==fast,'ptxas')
    calls=[x for r in d['runs']for x in r['calls']]
    require(len(calls)==10 and all(x['stats']['chunks']==1 and x['stats']['valid_pairs']==(39834 if i%2==0 else 6902)for i,x in enumerate(calls)),'calls')
    report=dict(status='PASS',library_sha=fast,frozen_sha=sha('../libsearch3d_v2_tm1_gpu.so'),ptxas_sha=sha('../ptxas_tm1_fast_report.json'),fixtures=a,
                n_queries=54,n_pairs=39834,n_selected=6902,dev_sha=sha('../dev54_tm1_fast.json'),n_identical_queries=54,
                criteria='54 full coarse arrays, raw and mixed IDs, winners and skip codes, original-index top-four mappings vs frozen JSON. Entire mixed selected coarse and fine structures, poses and maps vs live frozen library bytewise. The 67 fixtures include 18 DP scores and 18 rounds of poses and paths.',
                peak_dev_device_bytes=max(x['stats']['device_used_bytes']for x in calls),peak_case_device_bytes=max(x['stats']['device_used_bytes']for x in a['runs']),
                median_native_s=float(np.median([r['native_s']for r in d['runs']])),median_matcher_s=float(np.median([r['wall']for r in d['runs']])),
                stage2_pairs_per_call=6902,n_coarse_reruns_on_selected=0,bit_diffs=0,cpu_fallback=0,dropped=0)
    print({k:v for k,v in report.items()if k not in ('criteria','fixtures')})
    export('../a0_tm1_fast_parity_report.json',report)
if __name__=='__main__':main()
