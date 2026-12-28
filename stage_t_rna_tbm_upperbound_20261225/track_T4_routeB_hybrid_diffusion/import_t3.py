"""Mapping adapter for a future T3 evaluation on exactly the 39 approved queries.
The importer has no inference path and cannot alter a locked selection.
"""
from common import *
guard()
from val_input import convert
from anchors import transfer,describe
import argparse
def build(qs,bank,train):
 assert set(bank)=={q['id']for q in qs}and len(qs)==39
 adapted={};checklist=[]
 for q in qs:
  k=q['id'];b=bank[k]
  if set(b)-{'tid','mapping'}:raise ValueError('Only tid and mapping permitted for '+k)
  t=train[b['tid']];pairs=b['mapping']
  assert pairs and all(len(p)==2 and all(type(i)is int for i in p)for p in pairs)
  assert t['release_date']<q['release']and t['pdb_id']!=q['pdb']
  # The common transfer also checks orientation, index ranges, finite coordinates and mask semantics.
  v=transfer(q,t,'t3',pairs)
  assert v['mask'].sum()>=3
  checklist.append(dict(id=k,**describe(v)))
  adapted[k]=dict(tid=b['tid'],mapping=pairs)
 src=[{k:v for k,v in q.items() if k!='templates'}for q in qs]
 return convert(src,['t3'],{'t3':adapted}),checklist
def main():
 p=argparse.ArgumentParser()
 a=p.add_mutually_exclusive_group(required=True)
 a.add_argument('--smoke',action='store_true')
 a.add_argument('--mapping-bank',type=Path)
 p.add_argument('--next-run',type=Path)
 args=p.parse_args()
 if args.smoke:
  assert active()and args.next_run is None
  verify('VAL_INPUT.sha256')
  qs=load('input/val.json')
  target=H/'t3_interface_test'
  bank={q['id']:q['templates']['nw']for q in qs}
  who='T2 NW adapter dry run only. No T3 data accessed.'
  source=sha('input/val.json')
 else:
  if args.next_run is None:raise SystemExit('Supply a fresh authorized --next-run directory')
  target=args.next_run.resolve()
  assert target.is_relative_to(tbm)and not target.exists()and not target.is_relative_to(H)
  assert args.mapping_bank.resolve().is_relative_to(tbm)and args.mapping_bank.suffix=='.json'
  qs=load('input/val.json');bank=load(args.mapping_bank);source=sha(args.mapping_bank)
  who='Prospective input only. The caller must verify blind source provenance before a new inference lock.'
 check(corpus/'train_templates.pkl',load('input/pilot_sources.json')[str(corpus/'train_templates.pkl')])
 D={r['tid']:r for r in load_corpus('train_templates')}
 assert not {q['pdb']for q in qs}&{t['pdb_id']for t in D.values()}
 rows,checks=build(qs,bank,D)
 target.mkdir(exist_ok=False)
 if not args.smoke:dump(target/'t3_val39.json',rows)
 tsv(target/'validation.tsv',checks)
 dump(target/'adapter_receipt.json',dict(mode=who,utc=now(),input_sha256=source,count=len(rows),mapping_axis='zero-based query_index,template_index',transfer='coords_from_alignment_compact'))
 log('validated',len(rows),who)
if __name__=='__main__':main()
