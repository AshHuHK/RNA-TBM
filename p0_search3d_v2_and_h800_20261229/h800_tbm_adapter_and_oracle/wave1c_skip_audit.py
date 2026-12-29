"""Preserve generic reason-code comparison, decode seed 11 by independent continuity test."""
from wave1c_tm1_check import W,json,inputs,oracle1,compact,check,np
def run():
 path=W/'wave1c_tm1_independent_parity.json'
 j=json.loads(path.read_text())
 allrows={k:(x,y) for k,x,y in inputs()}
 evidence={};count=0
 for key,case in j['original']['cases'].items():
  if 'fine_skip' not in case['differences']:continue
  x,y=allrows[key];z=oracle1.run(x,y,den=len(compact(x)[0]))
  a=z['maps'][z['base']];i=np.flatnonzero(a>=0);t=a[i];w=max(3,len(i)//2)
  # Count original indices omitted inside each span, excluding DP gaps.
  gaps=[sum(int(ids[v[r+w-1]]-ids[v[r]]-(v[r+w-1]-v[r])) for ids,v in ((z['ix'],i),(z['iy'],t))) for r in range(len(i)-w+1)]
  reason=int(z['summary']['skip'][11])
  check(len(gaps)>0 and min(gaps)>0 and reason==2,(key,reason,gaps))
  for label in ('original','order_only'):
   e=j[label]['cases'][key]['differences']['fine_skip']
   check(e['count']==1 and e['example'][:3]==[11,7,6] and len(set(j[label]['cases'][key]['runs'].values()))==1,'nonuniform')
  count+=len(case['runs'])
  evidence[key]=dict(matched=len(i),window_width=w,windows=len(gaps),min_missing=min(gaps),scalar_internal_code=reason,naive_translation=7,abi_expected=6,gpu=6)
 for label in ('original','order_only'):check(count==j[label]['fields']['fine_skip']['different'],'unexplained skip')
 j['skip_audit']=dict(note='CPU generic reason 2 means no proposal. The first translation in both raw comparisons maps every such code to 7. ABI 7 means too few distinct offset windows and 6 means crossing a missing coordinate. For each differing seed 11 every possible span crosses a missing coordinate, so the correct ABI translation is 6. Raw records retained. No scalar or GPU library changed.',evidence=evidence,raw_translation_differences=count,abi_semantic_differences=0)
 j['covariance_control']='wave1c_control.sh changes only x*(y[k]*w) to (x*w)*y[k] in a temporary copy of the pinned scalar. All compared float fields then agree bitwise. The raw skip translation is independent.'
 j['full_pool_ledger']='wave1c_dev54_ledger.json'
 path.write_text(json.dumps(j,sort_keys=True,indent=1,allow_nan=False)+'\n')
 print('explained',len(evidence),count,'spans',sum(r['windows'] for r in evidence.values()))
if __name__=='__main__':run()
