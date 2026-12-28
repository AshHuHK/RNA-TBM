"""Build the frozen receipt exclusively from completed, digest-bound measurements."""
from pathlib import Path
import hashlib,json,os
root=Path(__file__).resolve().parent
out=root/'checks'
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def get(key):
    return json.loads((out/(key+'.json')).read_bytes())
def evidence(key):
    p=out/(key+'.json')
    return dict(path=str(p.relative_to(root)),sha256=digest(p))
def require(test):
    if not test:
        raise ValueError('missing or inconsistent verification evidence')

cpu=get('A')
require(set(cpu)=={f'A{i:02d}'for i in range(1,11)} and all(x['passed']for x in cpu.values()))
require(sum(len(x['rejected'])for x in cpu.values())==63 and cpu['A09']['eligible']==24000)
gpu={}
seconds=get('gpu_time')
for idx in range(1,8):
    name=f'B{idx:02d}'
    ids=[k for k in seconds if k.startswith(name)]
    require(name in ids and all(get(k)['passed']for k in ids))
    gpu[name]=dict(passed=True,elapsed_s=sum(seconds[k]for k in ids),artifacts={k:evidence(k)for k in ids})
pins=get('B01')
manifest=get('B07')['manifest']
require(len(get('B02')['rows'])==12 and len(get('B02_full')['rows'])==12 and
    max(r['relative_l2']for r in get('B05')['comparisons'])==0 and len(get('B06')['rows'])==18)
for name in ['B02_full','B06','B07','bindings','runtime_reader','C_replay']:
    result=get(name)
    require(result.get('manifest',result.get('real_manifest'))==manifest)
require(all(x['reverse_resume_identical']for x in get('B07')['modes'].values()))
require(len(get('B07')['rejected'])==5 and len(get('B01_negatives')['rejected'])==5)
hashes=['pins','bindings','CIF','C_replay','C4','runtime_reader']
require(all(get(k)['passed']for k in hashes)and len(get('C4')['failures'])==9)
r=get('C_replay')
require(r['query_log_sha']==digest(out/'queries.jsonl')and len((out/'queries.jsonl').read_text().splitlines())==964)
require(r['totals']['hits']==8801 and get('runtime_reader')['hits']==8801 and get('CIF')['cif']==3633)
require(all(not x['shared_target_pdb'] for k,x in r['shared_pdb'].items() if 'Dev'in k and 'Train'in k))
require(get('medoid_numpy_1.26.4')['coordinates_sha']==get('medoid_numpy_2.4.3')['coordinates_sha'])
require(digest(root.parent/'step1_pool_and_t3/m2_manifest.json')==manifest)
require(digest(root.parent/'step1_pool_and_t3/SHA256SUMS')==get('pins')['pins']['SHA256SUMS'])
rules={
'A01':'external SHA, canonical path, non-pickle NPZ and JSON integrity',
'A02':'no fallback for missing or mismatched sample identity',
'A03':'integer tier boundary, sequence, mapping, counts and ranks',
'A04':'calendar cutoff inclusive and all dates validated before truncation',
'A05':'ordered token identity, C1 representative and index mapping',
'A06':'rigid invariance <=1e-5, orthogonal frame and exact boundary buckets',
'A07':'108 native columns plus 3 confidence terms, j before i',
'A08':'all native tensors unchanged, no repeated namespace',
'A09':'independent draw streams, 24000 eligible draws and common masks',
'A10':'eligibility precedes nominations and no late entries accepted',
'B01':'strict base, M1, shapes, freeze, disjoint parameters and RNG identity',
'B02':'finite dtype/shape/byte equality, same draws and untouched empty path',
'B03':'direct residual exactly zero outside valid RNA blocks, copy isolation',
'B04':'W0 first, nonzero gate and projection by second update, empty accumulation skipped',
'B05':'checkpoint relative L2 <=1e-5 FP32 and <=1e-2 BF16, identical output',
'B06':'18 configurations, K0/1/4, same inputs, both modes, all finite or bypass',
'B07':'end-to-end loss, taped inference, snapshot restore, immutable host, five negative controls'}
common=dict(spec=digest(root.parent/'M2_FROZEN_SPEC_v1.md'),manifest=manifest,base=pins['base_sha'],
     M1=pins['m1_sha'],step=pins['m1_step'],torch=pins['torch_version'],gpu=pins['dev'],gpu_visible='1',
     taskset='48-63,112-127',threads_per_library=1,TF32=False,deterministic=True,python='3.12',
     numerical_replay='NumPy 1.26.4, /opt/conda/bin/python3',source_pins=dict(path='logs/pins.log',sha256=digest(root/'logs/pins.log')),
     interface_fixture=evidence('A'),fixture_builder_sha=digest(root/'m2_fixtures.py'))
for name,case in (cpu|gpu).items():
    case.update(id=name,device='CPU'if name[0]=='A' else pins['dev'],criterion=rules[name],
                reproduce='bash verify_step2.sh '+name[0],inherits='common')
c=dict(passed=True,results={k:evidence(k)for k in hashes},full=r,coverage=get('runtime_reader'),reproduce='bash verify_step2.sh C')
result=dict(version='m2_v1',scope='4090 implementation checks and independent frozen-package replay',common=common,
            cpu=cpu,gpu=gpu,audit=c,observations=dict(determinism=get('determinism'),
            medoid_environments=[get('medoid_numpy_1.26.4'),get('medoid_numpy_2.4.3')]),
            A_PASS=10,B_PASS=7,C_PASS=True,H800_executed=False,M1b_weights_exercised=False,blind_labels_read=False)
(root/'M2_AB_RESULTS.json').write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2,sort_keys=True)+'\n')
print('verified A=10 B=7 C=PASS, 4090 only')

