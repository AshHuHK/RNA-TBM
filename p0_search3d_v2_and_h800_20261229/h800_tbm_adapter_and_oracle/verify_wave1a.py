"""Independent consistency audit of sealed inputs, full-pool scores and downstream reports."""
import csv,io,json,hashlib,sys
from pathlib import Path
from collections import defaultdict,Counter
W=Path(__file__).resolve().parent
sys.path[:0]=[str(W/'h800_tbm_adapter'),str(W/'oracle')]
import dev54_usalign as us
from adapter import *
sys.path.insert(0,str(TIME.parent))
import rules257
A=W.parent/'audit'
def read(f):return json.loads(Path(f).read_text())
def audit_reference(d,p,name,mode):
 path=W/f'dev54_usalign_{name}.tsv'
 result=read(path.with_suffix('.json'))
 need(hashfile(path)==result['all_pairs_sha256'] and result['n_pairs']==39834 and len(result['queries'])==54,'score digest')
 arg=result['args']
 need(arg[arg.index('-TMscore')+1]==str(mode) and arg[arg.index('-atom')+1]==" C1'" and '-u' in arg,'options')
 groups=defaultdict(list)
 for line in path.read_text().splitlines(keepends=True)[1:]:groups[line.split('\t')[0]].append(line)
 need(set(groups)==set(d['legal']),'query set')
 tops={};ties=0;alt={}
 for q in result['queries']:
  k=q['tid'];g=groups[k];legal=d['legal'][k]
  need(q['warnings']=='' and digest(''.join(g).encode())==q['scores_sha256'],'output provenance')
  rows=[x.split('\t') for x in g];ids=[int(x[1]) for x in rows]
  need(ids==legal['legal_rows'] and content(ids)==q['legal_rows_sha256'],'legal rows digest')
  need(all(0<=float(x[2])<=1. and 0<=float(x[3])<=1. and int(x[4])>0 for x in rows),'score domain')
  def rank(column):
   keys=sorted((-float(x[column]),int(x[1])) for x in rows)
   good=[];s=set();t=set()
   for score,i in keys:
    if p[i]['uid_idx'] in s or p[i]['pdb_id'] in t:continue
    s.add(p[i]['uid_idx']);t.add(p[i]['pdb_id']);good.append(i)
    if len(good)==20:break
   return good,int(keys[0][0]==keys[1][0])
  top,dup=rank(2);ties+=dup
  need(q['top1_row']==top[0] and q['top4_rows']==top[:4] and q['top20_rows']==top and len(top)==20,'dedup')
  tops[k]=top
  alt[k]=rank(3)[0]
 return dict(n_queries=len(tops),n_pairs=sum(len(v) for v in groups.values()),top1_ties=ties,
  compact_vs_original_top1_differences=sum(tops[k][0]!=alt[k][0] for k in tops),tm_mode=mode,sha256=result['all_pairs_sha256']),tops
def main():
 manifest=A/'P0_V2_FROZEN_INPUTS.sha256'
 need(hashfile(manifest)=='66d0ff069310843ae886ef2c566b181f73fc475a8fa3a6783ac454fc927f4fe8','manifest')
 v=manifest.read_text().splitlines();need(len(v)==30,'input count')
 for line in v:
  h,path=line.split('  ',1);need(hashfile(Path(path))==h,'input change')
 d,p=us.load()
 a,q1=audit_reference(d,p,'reference',1)
 b,q0=audit_reference(d,p,'structure_diagnostic',0)
 modes=dict(required=a,structural_diagnostic=b,common_top1=sum(q1[k][0]==q0[k][0] for k in q1),
            mean_top4_overlap=sum(len(set(q1[k][:4])&set(q0[k][:4])) for k in q1)/(4*len(q1)),
            full_success_95pct_one_sided_lower_bound=.05**(1/54))
 pool=verify_pool();bid=(H/'BUILD_ID').read_text().strip();validate_pack(H,bid,pool)
 led=H/'ledger';samples={q['key']:q for q in lines(led/'query_ledger.jsonl')}
 hard=Counter();checks=0
 for q in samples.values():
  selected=[]
  for i,r in enumerate(pool):
   if not (q['L']<=2*r['length'] and r['length']<=2*q['L']):continue
   if rules257.eligible(q,dict(pdb=r['pdb'],allowed=r['allowed'],date=r['release_date'],revision=r['last_local_revision'],snapshot_sha256=r['snapshot_sha256'])):selected.append(i)
  need(len(selected)==q['n_legal'] and content(selected)==q['legal_sha256'],'rules257 disagreement')
  checks+=len(selected)
 for h in lines(led/'hit_ledger.jsonl'):
  need(rules257.tier(h['n_match'],h['n_aligned'],h['equal_sequence'])=='std_le95','tier conflict')
  hard[h['gate_reason']]+=1
 need(sum(q['K'] for q in samples.values())==152,'slot count')
 h1=read(H/'h1a_shadow_falsification.json');h2=read(H/'h2_contract_report.json')
 h3=read(H/'h3_128_entity_compat_report.json');neg=read(H/'h3_negative_tests.json')
 need(h1['production_changes']==0 and h1['adverse_decoy_wins_shadow'] and len(h1['controls'])==4,'H1a checks')
 need(h2['passed'] and h2['ddp']['both_empty_no_step'] and h2['ddp']['identical_to_single_active_gradient'],'H2 checks')
 need(h3['pass_all'] and h3['build_id']==bid==neg['build_id'] and neg['n_passed']==neg['n']>=20,'H3 checks')
 s=read(W/'oracle/scalar_selftest.json')
 need(s['counts']['frozen_exact']>=80 and any(x['n']==x['m']==4097 for x in s['cases']),'scalar suite')
 summary=dict(pass_wave1a_contract=True,inputs_verified=len(v),dev54=modes,scalar=s['counts'],H3=dict(
   build_id=bid,checks_eligible=checks,rule_comparisons=len(samples)*len(pool),decisions=hard,counts=h3['counts'],
   negative_and_boundary=neg['n'],snapshot_verified=5348),H2_frame107=h2['frame_107'],H1a_production=False,
   caveats=['Specified TMscore 1 fixes residue IDs; TMscore 0 is separate','No cross-device wide GPU verdict until Wave 1B',
   'H800 sample is a fixture with no calibrated tau or Rfam lookup, synthetic host and no weights','Wrong-shape decoy won the shadow ranking. No live change.'])
 (W/'wave1a_checks.json').write_text(json.dumps(summary,indent=1,sort_keys=True)+'\n')
 print(canon(summary))
if __name__=='__main__':main()
