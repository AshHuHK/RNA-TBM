"""Perturb all high-id nominations simultaneously for each affected target and recompute the standard branch."""
from pack import *
def test(a):
 with np.load(a['evidence_relpath'],allow_pickle=False) as arc:
  hi=arc['tier']==2
  if not hi.any():return (0,0)
  z=dict(arc)
 z['eligible_rows']=z['retrieval_rows']
 z['retrieval'][hi]=1.e8+np.arange(hi.sum())
 z['n_usable'][hi]=0
 z['decision']=np.ones(len(hi),'u1')
 q=prep(a,False,params['alpha'])
 std=rank(q,z,1,set());kept=chosen(std,z)
 assert [v['j']for v in kept]==[h['pool_row']for h in a['hits']if h['tier']=='std_le95']
 x=z['nominated_tier']==1
 assert [v['j']for v in std]==z['nominated_rows'][x].tolist()
 assert np.array_equal(np.array([v['score']for v in std]),z['scores'][x])
 assert np.array_equal(np.stack([v['ms']for v in std]),z['four_maps'][x])
 return 1,int(hi.sum())
if __name__=='__main__':
 family()
 with mp.get_context('fork').Pool(4)as pool:
  cases=pool.map(test,load('m2_manifest.json')['entries'],2)
 num,hi=map(int,np.sum(cases,axis=0))
 assert hi==load('meta/classify.json')['high']
 save('TIER_QC.json',dict(keys_perturbed=num,high_candidates_perturbed=hi,unchanged='standard nominations, four mappings, scores, final selected rows',result='PASS'))
 print(num,hi)
