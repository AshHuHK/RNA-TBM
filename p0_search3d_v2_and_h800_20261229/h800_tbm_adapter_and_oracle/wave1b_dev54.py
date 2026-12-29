"""Independent row and recall audit. No blind or test data. CPU and public results only."""
from wave1b_check import *
from collections import Counter
def ranked(rows,values,p):
 keys=sorted(rows,key=lambda j:(-values[j],j))
 keep=[];a=set();b=set()
 for j in keys:
  if p[j]['pdb_id'] not in a and p[j]['uid_idx'] not in b:
   a.add(p[j]['pdb_id']);b.add(p[j]['uid_idx']);keep.append(j)
  if len(keep)==4:break
 return keep
def shortlist(keys,p):
 keep=list(keys[:64]);a={p[j]['pdb_id'] for j in keep};b={p[j]['uid_idx'] for j in keep}
 for j in keys[64:]:
  if p[j]['pdb_id'] not in a and p[j]['uid_idx'] not in b:
   a.add(p[j]['pdb_id']);b.add(p[j]['uid_idx']);keep.append(j)
  if len(keep)==128:break
 seen=set(keep)
 return (keep+[j for j in keys if j not in seen])[:128]
def metrics(qs):
 out={'N':len(qs)}
 for mode in ['us0','us1','exhaustive']:
  for arm in ['G1','G1_raw128']:
   a=[q[mode] for q in qs];g=[q[arm] for q in qs]
   one=sum(y[0] in x['k'] for x,y in zip(g,a));four=sum(len(set(y)&set(x['k'])) for x,y in zip(g,a))
   find1=sum(y[0]==x['r'][0] for x,y in zip(g,a));find4=sum(len(set(y)&set(x['r'])) for x,y in zip(g,a))
   out[arm+'_vs_'+mode]=dict(hit1=one,hit4=four,recall1=one/len(qs),recall4=four/len(qs)/4,final1=find1,final4=find4)
 for key in ['G0','G1','G1_raw128','exhaustive','us0','us1']:
  out[key+'_mean']=math.fsum(x['s'][key] for x in qs)/len(qs)
 return out
def audit():
 d,p=dev.load();f=C1/'dev54_search3d_v2_results.json'
 check(dev.sha(f)=='4b16b825df5660b772c473869e9110292e8c5338bf3fb021d900c98a122256fa','result SHA')
 r=json.loads(f.read_text());check(r['library_sha']==HASH and r['manifest_sha']==dev.sha(dev.MAN),'source')
 refs={k:{q['tid']:q for q in json.loads((W/f'dev54_usalign_{name}.json').read_text())['queries']} for k,name in [('us0','structure_diagnostic'),('us1','reference')]}
 details=[];scores=[];checked=0;errors=Counter();examples=[];changes=Counter()
 for q in r['queries']:
  tid=q['tid'];legal=d['legal'][tid]['legal_rows'];ex=q['exhaustive']
  check(ex['rows']==legal and q['legal_rows_sha256']==d['legal'][tid]['legal_rows_sha256'],'legal')
  coarse=dict(zip(legal,ex['coarse_tm']));fine=dict(zip(legal,ex['fine_tm']))
  check(len(coarse)==len(fine)==len(legal) and all(0<=coarse[j]<=fine[j]<=1 for j in legal),'ordering')
  keys=sorted(legal,key=lambda j:(-coarse[j],j))
  check(ranked(legal,coarse,p)==q['G0']['top4_rows'] and ranked(legal,fine,p)==ex['top4_rows'],'final')
  row=dict(tid=tid,n=q['n'],orig=q['orig_len'],s={})
  row['exhaustive']=ex['top4_rows']
  for arm in ['G1','G1_raw128']:
   z=q[arm];expected=shortlist(keys,p) if arm=='G1' else keys[:128]
   check(z['top128']==expected,'top128',tid,arm,z['top128'][:5],expected[:5])
   ref=[a['row'] for a in z['refined']]
   check(set(ref)>=set(expected) and ranked(ref,fine,p)==z['top4_rows'],'rerank')
   row[arm]=dict(r=z['top4_rows'],k=expected)
  for arm,ref in refs.items():
   row[arm]=ref[tid]['top4_rows'];row['s'][arm]=ref[tid]['top1']['tm']
  for arm in ['G0','G1','G1_raw128','exhaustive']:row['s'][arm]=q[arm]['top4'][0]['score']
  scores.append(row)
  x=p[q['pool_row_id']]['coords_3bead'][:,2]
  for j in legal:
   y=p[j]['coords_3bead'][:,2];ans=oracle0.run(x,y,den=q['n'])
   c=float(ans['steps'][ans['base']]['tm']);g=float(ans['steps'][ans['best']]['tm'])
   checked+=1
   if c!=coarse[j] or g!=fine[j]:
    if c!=coarse[j]:errors['coarse_score']+=1
    if g!=fine[j]:errors['fine_score']+=1
    if len(examples)<30:examples.append(dict(tid=tid,row=j,c=c,gpu_c=coarse[j],f=g,gpu_f=fine[j],scalar_best=ans['best']))
   if j in q['G0']['top4_rows']:
    hit=next(t for t in q['G0']['top4'] if t['row']==j)
    paths=ans['maps'][ans['base']];ii=np.flatnonzero(paths>=0)
    mapping=list(map(list,zip(ans['ix'][ii].tolist(),ans['iy'][paths[ii]].tolist())))
    if mapping!=hit['mapping']:errors['g0_top4_mapping']+=1
  print(tid,checked,errors,flush=True)
 check(checked==39834,'count')
 groups={'all':scores,'complete':[x for x in scores if x['n']==x['orig']],'missing':[x for x in scores if x['n']<x['orig']],
  'n_le_50':[x for x in scores if x['n']<=50],'n_51_100':[x for x in scores if 50<x['n']<=100],'n_gt_100':[x for x in scores if x['n']>100]}
 out=dict(n=checked,source_sha256=dev.sha(f),note='GPU normalizes on finite length; USalign primary references use original length. Missing stratum not directly TM-comparable.',
  scores_mismatched=errors,first=examples,table={k:metrics(v) for k,v in groups.items() if v},queries=scores)
 (W/'wave1b_dev54_reaudit.json').write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')
 print('end',out['table']['all'])
if __name__=='__main__':audit()
