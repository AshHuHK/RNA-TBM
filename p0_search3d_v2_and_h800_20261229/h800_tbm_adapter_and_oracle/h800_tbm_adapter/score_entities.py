"""Internal scratch under W/tmp, consumed only by the current offline builder."""
from retrieval import *
import pickle
def main():
 rows=verify_pool();queries=make_queries();ns=backend(rows)
 acc=[];npass=0
 for i,q in enumerate(queries):
  info,hits=build_hits(q,rows,eligible_rows(q,rows),ns)
  acc.append((q,info,hits))
  n=sum(z['t3']>=.25 and z['has_ri'] and 10*z['n_direct']>=7*q['L'] and 2*z['n_aligned']>=rows[z['row_i']]['length'] and 5*z['n_match']>=3*z['n_aligned'] for z in hits)
  npass+=int(n>0)
  if i%8==7:print('completed',i+1,'positive queries',npass,flush=True)
 buf=pickle.dumps(acc,protocol=5)
 fp=W/'tmp/private_scoring.bin';fp.write_bytes(buf)
 (W/'tmp/private_scoring.sha').write_text(digest(buf))
if __name__=='__main__':main()
