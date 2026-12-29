"""Bare legacy versus post-crop revalidation on the same 128 training entities."""
from interfaces import *
def emit(name,result):
 (H/name).write_text(json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+'\n')
@torch.no_grad()
def main():
 torch.set_num_threads(1);torch.manual_seed(239)
 provider=verified_provider(H)
 host=SyntheticHost();native=N.NativeRNATemplateEmbedder(host).eval()
 bridge=B.V2RNATemplateBridge(host,use_mutual_consistency=False).eval()
 # A nonzero projection is essential for a meaningful crosstalk probe.
 nn.init.normal_(bridge.W0.weight,mean=0.,std=.01)
 rows=[];counts=Counter();worst=0.
 for q in provider.expected.values():
  K=q['K'];counts['entities']+=1;counts['nonempty' if K else 'empty']+=1;counts['slots']+=K
  lookup=provider.lookup(q['pdb'],q['sha'])
  need((lookup is None)==(K==0),'bare lookup')
  a,b,m=probe(provider,q,B.V2TemplatePolicy())
  need(a['rna_tpl_has']==b['rna_tpl_has']==bool(K),'gate activation')
  n=q['L']+3;z=torch.randn(n,n,128)
  record=dict(key=q['key'],L=q['L'],K=K,bare_active=a['rna_tpl_has'],safe_active=b['rna_tpl_has'],active_slots=len(m['kept']))
  for name,ifd in [('bare',a),('verified',b)]:
   mask=support(ifd)
   for method,out in [('native',native(ifd,z)),('bridge',bridge_delta(bridge,host,ifd,z))]:
    if not K:
     need(out is None and not mask.any(),'empty return')
     counts[name+'_'+method+'_empty']+=1
     continue
    need(out is not None and torch.isfinite(out).all() and out[mask].abs().max().item()>0,'nonempty')
    err=out[~mask].abs().max().item();worst=max(worst,err)
    need(err==0 and not out[-3:].any() and not out[:,-3:].any(),'cross-chain delta')
    counts[name+'_'+method+'_positive']+=1
   if K:
    for block in ifd['rna_tpl_blocks']:
     for k in block['slots']:
      cols,mini=N.build_native_rna_slot_features(ifd,k,block)
      feat,d,_,_=B.features111_v2(ifd,k,block)
      need(feat.shape[-1]==111 and len(cols)==int(d.diag().sum()) and len(cols)>=3,'reader support')
  if K:
   need(len(m['kept'])==K and not m['dropped'],'full readback')
   # A deterministic two-observation spatial crop makes the ABI mismatch observable.
   positions=np.flatnonzero(lookup[1]['align_conf'][0]>0)[:2]
   f,kw=example(q,positions)
   old,_=provider.attach_to_ifd(f,**kw)
   safe,info=attach_verified(provider,f,query_bindings={q['aid']:q},**kw)
   need(old['rna_tpl_has'] and not safe['rna_tpl_has'] and not safe['rna_tpl_blocks'] and not support(safe).any(),'two anchor')
   counts['bare_two_anchor_accept']+=1;counts['verified_two_anchor_reject']+=1
   pol=B.V2TemplatePolicy(training=True,drop=0.,occlusion=.15)
   u,v,t=probe(provider,q,pol)
   need(all(x['n']>=3 for x in t['kept']),'crop bound')
   counts['train_draws']+=1;counts['train_active']+=int(v['rna_tpl_has'])
   record.update(train_kept=t['kept'],train_dropped=t['dropped'])
   for drop,occ in [(1.,0.),(0.,1.)]:
    u,v,t=probe(provider,q,B.V2TemplatePolicy(training=True,drop=drop,occlusion=occ))
    need(not v['rna_tpl_has'] and not u['rna_tpl_has'] and native(v,z) is None and bridge_delta(bridge,host,v,z) is None,'empty skip')
    counts['empty_augmentation_checks']+=1
  rows.append(record)
 need(len(rows)==128 and counts['nonempty']>0 and counts['empty']>0,'control coverage')
 data=dict(pass_all=True,scope='Read-only train entities, synthetic untrained host/representative token arrays and three non-RNA padding tokens. No live model, no performance claim.',
  sample='one unique entity per PDB, first 8 before 2020 + first 120 from 2020 onward, manifest order, 10..96 nt',
  build_id=provider.h3id,policy=POLICY,reader_sha256=[B_SHA,N_SHA],counts=counts,max_abs_delta_outside_rna_support=worst,
  rejected_slots_exposed=0,high_id=0,structure_from_pass1=0,reader_errors=0,entities=rows)
 emit('h3_128_entity_compat_report.json',data)
 print(counts,worst)
if __name__=='__main__':main()
