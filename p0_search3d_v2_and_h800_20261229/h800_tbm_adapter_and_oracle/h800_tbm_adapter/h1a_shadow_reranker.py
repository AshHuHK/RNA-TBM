"""Pure shadow analysis. A proposal is never substituted into the production ranking."""
from pathlib import Path
import numpy as np
from hashlib import sha256
import json
from dataclasses import dataclass,replace
H=Path(__file__).resolve().parent
def need(t,why):
 if not t:raise ValueError(why)
def sha(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
@dataclass(frozen=True)
class Support:
 pdb:str
 cluster:str
 xyz:np.ndarray
 frames:np.ndarray
 mask:np.ndarray
 source:str='seqonly'
 gate_pass:bool=True
 conditioned_sample:int|None=None
 certified:bool=True
def eligible_set(refs,n,leave_out=None):
 a=set();b=set();out=[];common=np.ones(n,bool)
 for t in refs:
  if t.gate_pass is not True or t.certified is not True:continue
  if leave_out is None:
   if t.source!='seqonly' or t.conditioned_sample is not None:continue
  elif t.source!='shadow' or t.conditioned_sample not in (set(range(5))-{leave_out}):continue
  if not t.pdb.strip() or not t.cluster or t.pdb.lower().strip() in a or t.cluster in b:continue
  need(t.mask.shape==(n,) and t.mask.dtype==np.bool_ and t.xyz.shape==(n,3) and t.frames.shape==(n,3,3),'template interface')
  keep=t.mask & np.isfinite(t.xyz).all(1) & np.isfinite(t.frames).all((1,2))
  if 10*keep.sum()<7*n:continue
  a.add(t.pdb.lower().strip());b.add(t.cluster);common &= keep;out.append(t)
 return out,common
def distance_support(x,t,common):
 # One score per fixed, preselected support on the same directly observed sites.
 a=x[common];b=t.xyz[common]
 i,j=np.triu_indices(len(a),k=2)
 if len(i)==0:return 0.
 d=np.linalg.norm(a[i]-a[j],axis=1)-np.linalg.norm(b[i]-b[j],axis=1)
 return float(np.mean(1./(1.+(d/2.)**2)))
def loo(samples,shadow):
 out=[]
 for i,x in enumerate(samples):
  independent=[r for r in shadow if r.conditioned_sample!=i]
  # Only diagnostic, no path from these scores to selection.
  refs,mask=eligible_set(independent,len(x),leave_out=i)
  used=sorted({r.conditioned_sample for r in refs})
  need(i not in used,'self leakage')
  value=float(np.median([distance_support(x,t,mask) for t in refs])) if len(refs)>=2 and 10*mask.sum()>=7*len(x) else None
  out.append(dict(sample=i,others=used,support=value))
 return out
def choose(conf,order,score):
 # Fixture thresholds only. Ties follow the caller's stable ordering.
 original=int(order[0])
 for i in order[1:]:
  if abs(conf[original]-conf[i])<=.05 and score[i]-score[original]>=.1:
   return int(i)
 return original
def shadow(samples,confidence,order,refs,*,rna_chains,protein_chains,ligands,other_chains=0,
           ambiguous=False,shadow_refs=(),control=None):
 original=int(order[0])
 result=dict(published_index=original,proposed_index=original,production_changes=0,active=False,
  tape_sha=[sha(v) for v in (samples,confidence,order)],reason='domain_bypass')
 if rna_chains!=1 or protein_chains or ligands or other_chains or ambiguous:return result
 need(samples.ndim==3 and len(samples)==5 and samples.shape[2]==3 and sorted(order.tolist())==list(range(5)),'tape')
 need(confidence.shape==(5,),'confidence shape')
 if not (np.isfinite(samples).all() and np.isfinite(confidence).all() and np.all((confidence>=0)&(confidence<=1))):
  result['reason']='invalid_or_uncalibrated';return result
 n=samples.shape[1];accepted,common=eligible_set(refs,n)
 result.update(n_support=len(accepted),mask_digest=sha(common),n_direct=int(common.sum()))
 if len(accepted)<2 or common.sum()<3 or 10*common.sum()<7*n:
  result['reason']='insufficient_independent_support';return result
 score=np.array([np.median([distance_support(x,t,common) for t in accepted]) for x in samples])
 need(control in (None,'score_shuffle','zero_geom'),'invalid control')
 if control=='score_shuffle':score=score[[1,3,4,0,2]]
 if control=='zero_geom':score=np.zeros_like(score)
 result.update(active=True,reason='shadow_only',support=score.tolist(),proposed_index=choose(confidence,order,score),
               leave_one_out=loo(samples,shadow_refs) if shadow_refs else None)
 return result
def main():
 rng=np.random.default_rng(239)
 n=40
 # Synthetic shapes only, deliberately distinct pair-distance distributions.
 canonical=rng.normal(size=(n,3))*8
 wrong=np.zeros_like(canonical);wrong[:,0]=np.linspace(-42,42,n);wrong[:,1:]=rng.normal(size=(n,2))
 tape=np.stack([wrong,canonical,canonical*2,wrong*1.7,canonical[:: -1]])
 conf=np.array([.84,.82,.81,.75,.5]);order=np.arange(5,dtype='i4')
 mask=np.arange(n)%6!=0
 th=np.arange(n)*.2;c=np.cos(th);s=np.sin(th)
 frames=np.zeros((n,3,3));frames[:,0,0]=c;frames[:,0,1]=-s;frames[:,1,0]=s;frames[:,1,1]=c;frames[:,2,2]=1
 def bank(x):
  return [Support('pdb'+str(j),'family'+str(j),x+.1*rng.normal(size=x.shape),frames.copy(),mask.copy()) for j in range(2)]
 refs=bank(canonical)
 queue=[replace(refs[0],source='shadow',conditioned_sample=i,xyz=tape[i].copy(),pdb=f's{i}',cluster=f'c{i}') for i in range(5)]
 hashes=[sha(tape),sha(conf),sha(order)]
 domain=dict(rna_chains=1,protein_chains=0,ligands=0)
 def score(rs=refs,**kwargs):
  x=shadow(tape,conf,order,rs,**{**domain,**kwargs})
  need(x['published_index']==order[0] and x['tape_sha']==hashes==[sha(tape),sha(conf),sha(order)],'mutated production output')
  return x
 primary=score(shadow_refs=queue)
 need(primary['proposed_index']==1 and all(len(x['others'])==4 for x in primary['leave_one_out']),'positive fixture')
 bypass={}
 for name,t in [('RNP',{'protein_chains':1}),('multi_RNA',{'rna_chains':2}),('ligand',{'ligands':1}),
                ('hybrid',{'other_chains':1}),('ambiguous',{'ambiguous':True}),('no_RNA',{'rna_chains':0})]:
  # Invalid evidence would raise if inspection occurred before the domain guard.
  z=score([None],**t)
  need(z['reason']=='domain_bypass' and z['proposed_index']==0,'bypass')
  bypass[name]=z
 for rs in [[refs[0]],queue,[replace(r,gate_pass=False) for r in refs],[replace(r,certified=False) for r in refs],
            [replace(r,cluster='one') for r in refs],[replace(r,pdb='one') for r in refs],
            [replace(r,mask=np.arange(n)<25) for r in refs],[replace(r,conditioned_sample=0) for r in refs],
            [replace(refs[0],mask=np.arange(n)<28),replace(refs[1],mask=np.arange(n)>=12)]]:
  need(not score(rs)['active'],'independence, coverage or certification')
 perm=np.arange(n);ix=np.flatnonzero(mask);perm[ix]=rng.permutation(ix)
 shuffled=[replace(t,xyz=t.xyz[perm].copy(),frames=t.frames[perm].copy()) for t in refs]
 need(all(np.array_equal(t.mask,u.mask) and not np.array_equal(t.frames,u.frames) for t,u in zip(refs,shuffled)),'shuffle')
 controls=dict(score_shuffle=score(control='score_shuffle'),zero_geom_same_mask=score(control='zero_geom'),
               coordinate_frame_shuffle=score(shuffled))
 # A wrong but template-like sample can win even with two formally independent supports.
 adverse=tape[[1,0,2,3,4]].copy();bad_refs=bank(wrong)
 bad=shadow(adverse,conf,order,bad_refs,**domain)
 need(bad['proposed_index']==1 and bad['published_index']==0,'failed to expose false agreement')
 controls['template_like_wrong_decoy']=bad
 need(all(v['mask_digest']==primary['mask_digest'] for v in controls.values()),'mask mismatch')
 need(controls['zero_geom_same_mask']['proposed_index']==0,'zero geometry')
 need(all(controls[k]['proposed_index']!=1 for k in ['coordinate_frame_shuffle','score_shuffle']),'negative control insensitive')
 data=dict(scope='synthetic only, independent reference failure is an intentional falsification, no deployment certification',
  passed_contract=True,production_enabled=False,production_changes=0,independence_bypasses=9,
  confidence_tolerance=.05,minimum_gain=.10,fixture_uncalibrated=True,baseline=primary,bypasses=bypass,controls=controls,
  support='common mask pair distances, orientation unused; frames permuted with coordinates',
  adverse_decoy_wins_shadow=True,conclusion='Two distinct supports can still agree on the wrong shape. Never auto-promote.')
 (H/'h1a_shadow_falsification.json').write_text(json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+'\n')
 print('shadow proposals',primary['proposed_index'],{k:v['proposed_index'] for k,v in controls.items()})
if __name__=='__main__':main()
