from probe import *
import re
up=Path(os.environ['UP'])
csvdate=next((up/'data/rebuilt_modified/protenix_prepared').glob('rna_train_pdb_list_train.date_filter_*.csv'))
extra={r['pdb_id'].lower():r['first_release_date']for r in csv.DictReader(csvdate.open())}
w21=base/'work_rfm_lw_ssadapter_20261221/wave21_real_cryoem_and_shape_20261224/preflight_wave21_cryoem.py'
em={u.lower():d for u,d in re.findall(r'\("([A-Z0-9]{4})", "EMD-[0-9]+", [\d.]+, "([\d-]+)"',w21.read_text())}
hpost={r['pdb']:r['release']for r in read(Path(os.environ['T5'])/'input/query.json')}
allq={p:r['release_date']for a in groups.values()for r in a if 'release_date'in r for p in [r['pdb'].lower()]}
D={};eff={}
for z in sorted(set.union(*G.values())):
 src={a:b[z]for a,b in [('corpus',allq),('v189',v),('pool',dates),('T5input',hpost),('rna_date_csv',extra),('W21',em),('aux',aux)]if z in b}
 if not src:print('MISSING',z);continue
 dt0=min(src.values());limit=min(cut,str(dt.date.fromisoformat(dt0)-dt.timedelta(days=60)))
 D[z]=dict(sources=src,conservative=dt0,limit=limit)
 eff[z]=limit
print('sealed',len(G['sealed71']&extra.keys()),G['sealed71']-extra.keys(),len(G['sealed71']&D.keys()),Counter(eff.get(z)for z in G['sealed71']),min(D[z]['conservative']for z in G['sealed71']if z in D))
print('pool-vs-csv',diff(extra,dates));print('query-vs-csv',diff(extra,allq))
print('conflicts',sum(len(set(d['sources'].values()))>1 for d in D.values()),'train first',min(eff.values()),'rnp flags',sum(eff[z]<str(dt.date.fromisoformat(allq[z])-dt.timedelta(days=60))for z in G['rnp76']|G['rnp30']))
print('denies',[(k,len(s&G['train577']),len(s&G['dev36']),len(s&G['rnp76']),len(s&G['rnp30']),len(s&G['sealed71']))for k,s in sets.items()])
timeadj={p:max(d,aux.get(p,''),extra.get(p,''),v.get(p,''))for p,d in dates.items()}
print('date updates',sum(d!=dates[p]for p,d in timeadj.items()),sum(d>cut for d in timeadj.values()))
Z=read(t1/'rinalmo_train_per_nt/index.json')
dev=read(tb/'train_dev.json');old=set(dev['excluded']+dev['kept']);oldp={k.split('_')[0]for k in old}
oldseq={k for k,z in Z.items() if set(z['tids'])&old}
sha1=lambda s:hashlib.sha1(s.encode()).hexdigest()
new={sha1(s)for s in rawset}
rmap={sha1(s):s for s in rawset}
out2=dict(n_old_tid=len(old),n_old_pdb=len(oldp),old_pdb_not_in_new=len(oldp-dates.keys()),old_pdb_examples=sorted(oldp-dates.keys())[:10],n_old_seq=len(oldseq),old_seq_not_in_new=len(oldseq-new),new_seq_not_in_old=len(new-oldseq),full_T1_missing=len(new-Z.keys()),full_T1_missing_nt=sum(len(rmap[k])for k in new-Z.keys()),raw_nt=sum(map(len,rawset)),le738=sum(len(k)<=738 for k in rawset),le738_nt=sum(len(k)for k in rawset if len(k)<=738),le738_raw_T1_missing=sum(len(rmap[k])<=738 for k in new-Z.keys()),le738_missing_nt=sum(len(rmap[k])for k in new-Z.keys()if len(rmap[k])<=738))
print(out2)
development=set(z['pdb_id']for z in dev['dev']);gridp=set(t.split('_')[0]for ss in read(tb/'grid_candidates.json').values()for r in ss for t in r)
fitp=set(t.split('_')[0] for path in (tb/'devwork').glob('*_features.json')for t in read(path)['tids'])
ov={k:[len(g&x)for x in [development,gridp,fitp,development|gridp|fitp]]for k,g in G.items()}
print('T5b selector sees target PDBs',ov)
eligids={r['pdb'].lower()for r in tab if int(r['length'])<=738 and timeadj[r['pdb'].lower()]<=cut}
print('le738 PDB',len(eligids))
valid=eligids-sets['template_deny_both']-obs
times=sorted((timeadj[z],z)for z in valid)
def window(gate):
 rr=[(z,timeadj[z],int(r['length']))for r in tab if (z:=r['pdb'].lower())in gate]
 return [sum(not any(d<=eff.get(p,'')and z!=p and n<=2*m<=4*n for z,d,m in rr)for p,x,n in kk)for kk in keys.values()]
print('no length compatible',window(valid),window(eligids-G['dev36']-G['rnp30']-G['sealed71']))
print('non ACGU',Counter(b for s in rawset for b in s if b not in 'ACGU'))
print('t5b fitting PDB',len(fitp))
Path('query_dates_metadata.json').write_text(json.dumps(D,indent=1)+'\n')
result=dict(template_overlap=out2,eligible_le738=len(eligids),frozen_t5b_overlap=ov,sets=list(groups),n_no_length_match_deny_both=window(valid),n_no_length_match_deny_holdout=window(eligids-G['dev36']-G['rnp30']-G['sealed71']),date_csv_template=diff(extra,dates),date_csv_query=diff(extra,allq),sources={str(path):sha(path.read_bytes())for path in [w21,csvdate,Path(os.environ['T5'])/'input/query.json',root/'common/release_date_cache.json']})
Path('extra_qc.json').write_text(json.dumps(result,indent=1)+'\n')
