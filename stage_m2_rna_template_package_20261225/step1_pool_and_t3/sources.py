"""Record fixed upstream inputs separately from preliminary historical review hashes."""
from mcommon import *
active()
def manifest(file):
 return {x[66:]:x[:64]for x in Path(file).read_text().splitlines()}
prior=manifest('meta/external_sha256')
review=list(manifest('R1_INPUTS.sha256').items())
prior.update(dict(review[:10]+review[-4:]))
F,W,T,M,B,RI,RB=[Path(os.environ[k])for k in ['F189','W15','T','M2','BASE','RI','RB']]
p=Path(load(F/'config189.json')['root'])
for name,h in prior.items():assert digest(name)==h
sources=[M/'M2_FROZEN_SPEC_v1.md',F/'config189.json',p/'common/obsolete_to_successor.json',W/'runs/sweetspot_B_temporal_14k/best_scratch.pt',W/'eval_wave15_scratch.py',W/'train_rfmcofold_omni_scratch.py',T/'scripts/tbm_geometry_ext.py',T/'scripts/tbm_metrics.py']
sources.extend((B/'RFMcoFold_K1234_training_unified_v4_20261203/src/rfmcofold').rglob('*.py'))
sources.extend((RI/'RiNALMo/rinalmo').rglob('*.py'))
sources.extend([RB/u for u in ['cmscan','cmalign','cmfetch','cmpress']])
for f in sources:prior[str(f)]=digest(f)
assert prior[str(M/'M2_FROZEN_SPEC_v1.md')]=='88e92019a010d9034312550358a30e1be194ade49c61cd65383311b1ea0a3133'
assert prior[str(W/'runs/sweetspot_B_temporal_14k/best_scratch.pt')]==load('prior/mono_target.json')['sha256']
Path('meta/SOURCE_INPUTS.sha256').write_text(''.join(h+'  '+p+'\n'for p,h in sorted(prior.items())))
pool=load('meta/input_pool.json')
cifs={}
for r in load('pool/registry.json'):
 a=pool[r['row']]
 assert cifs.setdefault(a['cif_path'],r['cif_sha256'])==r['cif_sha256']
assert len(cifs)==3633
Path('meta/CIF_INPUTS.sha256').write_text(''.join(h+'  '+p+'\n'for p,h in sorted(cifs.items())))
assemblies={}
for group in ['Train','Dev']:
 for r in load(F/('M1b_RNP_'+group+'.json'))['targets']:
  assemblies[r['bioassembly_path']]=r['bioassembly_sha256']
  assemblies[str(F/r['trace'])]=r['trace_sha256']
assert len(assemblies)==212
Path('meta/RNP_INPUTS.sha256').write_text(''.join(h+'  '+p+'\n'for p,h in sorted(assemblies.items())))
save('meta/sources.json',dict(sources=prior,assembly_and_trace=len(assemblies),cif=len(cifs),dev_training_source='pool/registry.json',priors={'RiNALMo':'native Giga embedding, pretraining time coverage unverified','TS14k':'temporal global 2021-09-30, pure_mono, step 10000','ViennaRNA':'single sequence ensemble','Rfam':'sequence-only snapshot, no historical availability guarantee'},schema='m2_v1',obsolete=str(p/'common/obsolete_to_successor.json'),date_sources={**load('extra_qc.json')['sources'],str(F/'release_dates_verified_189.json'):prior[str(F/'release_dates_verified_189.json')]},date_rule='template=max(present),query=min(present),cutoff=min(2021-09-30,query-60 days), inclusive. 36mq from W21 static metadata only.'))
print('source counts',len(prior),len(cifs),len(assemblies))
