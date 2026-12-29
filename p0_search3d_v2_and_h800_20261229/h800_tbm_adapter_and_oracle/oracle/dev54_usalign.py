"""US-align CLI audit. Chain 1 is query. Original residue numbering and full query denominator."""
import hashlib,json,math,re,subprocess,pickle,sys,time,os,concurrent.futures
import numpy as np
from pathlib import Path
BASE=Path(__file__).resolve().parents[1]
PROJ=BASE.parents[1]
AUD=BASE.parent/'audit'
BM=PROJ/'work_tbm_benchmark_20261228'
BIN=BM/'trackB_external_tbm/third_party/USalign/USalign'
MAN=AUD/'dev_pre2021_legal_manifest.json'
POOL=BM/'audit/frozen_inputs/templates_le2021_4966.pkl'
TMP=BASE/'tmp/dev54_pdb'
def check(cond,*args):
 if not cond:raise ValueError(args)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load():
 check(sha(BIN)=='4e8b88451473bb28d70f69577d2bbd64c4779b74cb31c8c714074542d155448e')
 check(sha(MAN)=='15e396e5e3cced244a8b171484becd51b4a73a48618f7e26612221e7bcfeec7b')
 check(sha(POOL)=='eaad3cf480241c62bebd35155ccffa8f00451a81861738707403ebee7b4e9e06')
 return json.loads(MAN.read_bytes()),pickle.loads(POOL.read_bytes())
def writepdb(r):
 path=TMP/f"{r['row_id']}.pdb"
 lines=[]
 for i,(b,xyz) in enumerate(zip(r["seq"],r['coords_3bead'][:,2]),start=1):
  if not np.all(np.isfinite(xyz)):continue
  x,y,z=xyz
  head=f"ATOM  {i:5d}  C1' {b:>3s} A{i:4d}    "
  check(len(head)==30)
  lines.append(head+f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C  \n")
 check(len(lines)==r['n_c1'])
 path.write_text("".join(lines)+"TER\nEND\n")

def run_query(inp):
 q,p,d,mode=inp
 tid=q['tid']; idx=q['pool_row_id'];L=q['length']
 rows=d['legal'][tid]['legal_rows']
 check(len(rows)==len(set(rows)) and len(rows)==d['legal'][tid]['n_legal'])
 check(p[idx]['tid']==tid and p[idx]['seq']==q['seq'])
 check(all(p[i]['pdb_id']!=q['pdb_id'] and p[i]['release_date']<=q['query_cutoff'] for i in rows))
 lst=TMP/f'list{idx}'
 lst.write_text(''.join(f'{i}.pdb\n' for i in rows))
 cmd=[str(BIN),f'{idx}.pdb','-dir2','./',lst.name,'-TMscore',str(mode),'-mol','RNA','-atom'," C1'",'-u',str(L),'-outfmt','-1']
 proc=subprocess.run(cmd,cwd=TMP,capture_output=True,text=True)
 check(proc.returncode==0,proc.returncode,tid,proc.stderr[:500])
 chunks=proc.stdout.split('Name of Structure_1: ')[1:]
 check(len(chunks)==len(rows),tid,len(chunks),len(rows),proc.stderr[:300])
 results=[]
 for rid,out in zip(rows,chunks):
  check(out.startswith(f'{idx}.pdb:') and f'Name of Structure_2: {rid}.pdb:' in out,tid,rid,out[:160])
  check(f"Length of Structure_1: {q['n_c1_finite']} residues" in out and f"Length of Structure_2: {p[rid]['n_c1']} residues" in out,tid,rid,out[:210])
  tm1=float(re.search(r'TM-score=\s*(\S+) \(normalized by length of Structure_1',out)[1])
  u=re.search(r'TM-score=\s*(\S+) \(normalized by user-specified L=\s*([\d.]+)',out)
  check(u is not None and float(u[2])==L,rid,tid,out[:500])
  score=float(u[1]);check(0<=score<=1,tid,rid,score)
  al=int(re.search(r'Aligned length=\s*(\d+)',out)[1])
  results.append((rid,score,tm1,al))
 raw=sorted(results,key=lambda z:(-z[1],z[0]))
 best=[];pdbs=set();uids=set()
 for i,score,tm1,al in raw:
  pr=p[i];s=pr['uid_idx'];a=pr['pdb_id']
  if s in uids or a in pdbs:continue
  uids.add(s);pdbs.add(a)
  best.append(dict(row_id=i,tid=pr['tid'],pdb=a,uid=int(s),tm=score,n_aligned=al))
  if len(best)==20:break
 lines=''.join(f'{tid}\t{i}\t{tm:.5f}\t{tm1:.5f}\t{al}\n' for i,tm,tm1,al in results)
 meta=dict(q_idx=q['q_idx'],tid=tid,pool_row_id=idx,length=L,n_finite=q['n_c1_finite'],n_legal=len(rows),legal_rows_sha256=d['legal'][tid]['legal_rows_sha256'],
  top1=best[0],top4=best[:4],top20=best,top1_row=best[0]['row_id'],top4_rows=[e['row_id'] for e in best[:4]],top20_rows=[e['row_id'] for e in best],raw_top20_rows=[x[0] for x in raw[:20]],scores_sha256=hashlib.sha256(lines.encode()).hexdigest(),warnings=proc.stderr[:1024])
 print(mode,tid,len(rows),meta['top1_row'],flush=True)
 return meta,lines
def main(modes):
 d,p=load()
 TMP.mkdir(exist_ok=True,parents=True)
 check(len(d['queries'])==54 and sum(len(x['legal_rows']) for x in d['legal'].values())==39834)
 ids=sorted({i for x in d['legal'].values() for i in x['legal_rows']}|{q['pool_row_id'] for q in d['queries']})
 for i in ids:writepdb(p[i])
 ver=subprocess.run([str(BIN),'-v'],capture_output=True,text=True)
 version=re.search(r'US-align \(Version (\d+)\)',ver.stdout+ver.stderr)[1]
 print(version,'prepared',len(ids),flush=True)
 for mode in modes:
  begin=time.monotonic()
  name='dev54_usalign_reference' if mode==1 else 'dev54_usalign_structure_diagnostic'
  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
   results=list(ex.map(run_query,[(q,p,d,mode) for q in d['queries']]))
  scores=BASE/(name+'.tsv')
  scores.write_text("query_tid\tlegal_row\ttm_full_query\ttm_finite_query\tn_aligned\n"+''.join(x[1] for x in results))
  qs=[x[0] for x in results]
  check(len(qs)==54 and sum(x['n_legal'] for x in qs)==39834)
  data=dict(manifest_sha256=sha(MAN),pool_sha256=sha(POOL),us_sha256=sha(BIN),version=version,
   args=['query.pdb','-dir2','./','per_query_legal_list','-TMscore',str(mode),'-mol','RNA','-atom'," C1'",'-u','original_query_length','-outfmt','-1'],
   scope='dev54 fixed original residue indices (specified byresi), NOT unconstrained alignment' if mode else 'dev54 independent structural alignment diagnostic; no role in tuning',
   format='C1 prime PDB xyz .3f, original 1-based residue numbers, finite only; user-specified L TM as printed to 5 decimals, ties by ascending original row; dual greedy unique PDB AND uid_idx',
   all_pairs_tsv=scores.name,all_pairs_sha256=sha(scores),n_queries=len(qs),n_pairs=sum(x['n_legal'] for x in qs),
   elapsed_s=time.monotonic()-begin,n_workers=2,n_short_top20=sum(len(x['top20'])<20 for x in qs),queries=qs)
  (BASE/(name+'.json')).write_text(json.dumps(data,indent=1,sort_keys=True,allow_nan=False)+'\n')
  print(name,data['elapsed_s'],data['n_pairs'],flush=True)
if __name__=='__main__': main([int(x) for x in sys.argv[1:]] or [1,0])
