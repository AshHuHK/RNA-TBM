"""After primary analyses, check whether the two reported ranks depend on affine gap costs."""
from common import *
guard()
from geom_search import dp,cseq
from search import records,pool
assert active() and Path('UNLOCK.json').exists()
D=records();rows=[]
for k,tid in [('9yck_3','9d9o_2'),('9obm_1','5zal_3')]:
 q=next(x for x in queries() if x['id']==k)
 t=next(t for t in D if t['tid']==tid);s=cseq(t['seq']);a=q['seq']
 for scope in ['prior','cut2021']:
  sel=pool(q,D,scope)
  if tid not in (D[i]['tid']for i in sel):continue
  seqs=set(cseq(D[i]['seq'])for i in sel)
  for op,ext in [(4.,.5),(2.,2.),(6.,1.)]:
   vals={b:dp(0,len(a),len(b),a.encode(),b.encode(),None,None,0,op,ext,None)/(len(a)+len(b))for b in seqs}
   rows.append(dict(id=k,tid=tid,scope=scope,open=op,extend=ext,optimistic_rank=1+sum(v>vals[s]for v in vals.values()),pessimistic_rank=sum(v>=vals[s]for v in vals.values()),unique_sequences=len(vals)))
tsv('posthoc_sequence_ranks.tsv',rows)
