"""Independent scalar full-pool ledger of dev54 under the new contract, without timing claims."""
from wave1b_dev54 import *
import scalar_tm1 as tm
def calculate():
 d,p=dev.load()
 refs={k:{q['tid']:q for q in json.loads((W/f'dev54_usalign_{name}.json').read_text())['queries']} for k,name in [('us0','structure_diagnostic'),('us1','reference')]}
 details=[];tot=0
 out=W/'oracle/dev54_scalar_tm1.tsv'
 with out.open('w') as f:
  f.write("tid\trow\tcoarse_tm_hex\tfine_tm_hex\tcoarse_step\tfine_or_incumbent\tcoarse_path_sha256\tfine_path_sha256\n")
  for q in d['queries']:
   k=q['tid'];rows=d['legal'][k]['legal_rows'];x=p[q['pool_row_id']]['coords_3bead'][:,2];n=int(q['n_c1_finite'])
   coarse={};fine={}
   for i in rows:
    y=p[i]['coords_3bead'][:,2]
    z=tm.run(x,y,den=n)
    a=z['base'];b=z['best'];u=float(z['steps'][a]['tm']);v=float(z['steps'][b]['tm'])
    check(v>=u and np.isfinite(v) and z['steps'][b]['active'],'incumbent')
    h0=hashlib.sha256(z['maps'][a].tobytes()).hexdigest()
    h=hashlib.sha256(z['maps'][b].tobytes()).hexdigest()
    f.write(f"{k}\t{i}\t{u.hex()}\t{v.hex()}\t{a}\t{b-18 if b>=18 else -1}\t{h0}\t{h}\n")
    coarse[i]=u;fine[i]=v;tot+=1
   order=sorted(rows,key=lambda i:(-coarse[i],i))
   det=dict(tid=k,n=n,orig=q['length'],exhaustive=ranked(rows,fine,p),coarse_rows=ranked(rows,coarse,p),s={'G0':max(coarse.values()),'exhaustive':max(fine.values())})
   for label,cands in [('G1',shortlist(order,p)),('G1_raw128',order[:128])]:
    top=ranked(cands,fine,p)
    check(len(top)==4,'continuation required')
    det[label]=dict(r=top,k=cands);det['s'][label]=fine[top[0]]
   for label,ref in refs.items():
    det[label]=ref[k]['top4_rows'];det['s'][label]=ref[k]['top1']['tm']
   details.append(det)
   print(k,tot,flush=True)
 check(tot==39834)
 data=dict(total=tot,scope='independent §3 C++ scalar, n finite, G0 key here means P6 coarse only. No GPU1C evidence.',
  all=metrics(details),source_sha=dev.sha(W/'oracle/libscalar_tm1.so'),tsv_sha=dev.sha(out),queries=details)
 (W/'oracle/dev54_scalar_tm1.json').write_text(json.dumps(data,sort_keys=True,indent=1)+'\n')
 print(data['all'])
if __name__=='__main__':calculate()
