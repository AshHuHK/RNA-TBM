from probe import *
from pathlib import Path
def save(path,x):Path(path).write_text(json.dumps(x,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':'))+'\n')
assert sha((Path(os.environ['M2'])/'M2_FROZEN_SPEC_v1.md').read_bytes())=='88e92019a010d9034312550358a30e1be194ade49c61cd65383311b1ea0a3133'
assert len(G)==5
datepath,=[Path(x)for x in read(Path('extra_qc.json'))['sources'] if x.endswith('.csv')]
ed={r['pdb_id'].lower():r['first_release_date']for r in csv.DictReader(datepath.open())}
deny_src=sets|{k:G[k] for k in ['dev36','rnp30','sealed71']}|dict(obsolete=obs)
deny=set.union(*deny_src.values())
assert set.union(*G.values())<=deny and all(x.lower()==x for x in deny)
save('meta/deny.json',dict(components={k:sorted(v)for k,v in deny_src.items()},GLOBAL_RNA_DENY=sorted(deny),targets={k:sorted(v)for k,v in G.items()}))
by_date={}
for z in sorted(dates):
 src=dict(pool_meta=dates[z],verified_189=v.get(z),cache=aux.get(z),rna_date_csv=ed.get(z))
 d=max(dt.date.fromisoformat(d0)for d0 in src.values() if d0)
 by_date[z]=dict(release_date=d.isoformat(),tpl_date_sources=src,status={k:('present'if val else 'absent')for k,val in src.items()})
save('meta/tpl_dates.json',by_date)
pool=[];cols=Counter()
for i,r in enumerate(tab):
 z=r['pdb'].lower();k=r['template_id'];s=fa[k]
 reasons=[]
 if z in deny:reasons.append('GLOBAL_RNA_DENY')
 if by_date[z]['release_date']>cut:reasons.append('global_date')
 if len(s)>738:reasons.append('length_gt738')
 if set(s.upper())-set('ACGUTXN'):reasons.append('alphabet')
 a=canonical(s)
 if not reasons:cols[a]+=1
 pool.append(dict(row=i,pdb=z,template_id=k,chain_id=r['chain_id'],cif_path=r['cif_path'],raw_seq=s,raw_seq_sha256=h(s),seq=a,seq_sha256=h(a),length=len(s),release_date=by_date[z]['release_date'],excluded=reasons,method=r['method'],resolution=r['resolution']))
assert len({r['template_id']for r in pool})==len(pool)
save('meta/input_pool.json',pool)
rnp=read(Path('meta/rnp_copies.json'))['chains']
D=read(Path('query_dates_metadata.json'))
samples=[];queries={};rep=0
names=['Stage1C_Train','Stage1C_Dev36','M1b_RNP_Train','M1b_RNP_Dev','Sealed71_Inputs']
for name,(short,rows)in zip(names,groups.items()):
 for r in rows:
  pdb=r['pdb'].lower();tag=r.get('tag',pdb);day=D[pdb]
  assert day['conservative']==min(day['sources'].values())and day['limit']==min(cut,str(dt.date.fromisoformat(day['conservative'])-dt.timedelta(days=60)))
  if short.startswith('rnp'):
   assert r['template_cutoff']==day['limit'],(pdb,r['template_cutoff'],day['limit'])
   copies=[dict(q,copy_id=int(q['aid']),entity_id=q['entity'],index_sha256=q['index_sha256'])for q in rnp if q['pdb']==pdb and name.endswith(q['split'])]
   assert len(copies)==r['n_rna_chains']
   for cp in copies:
    assert cp.pop('seq_sha256')==h(cp['raw_seq']); cp.pop('split')
    assert min(cp['representative_token_cols'])>=0
  else:
   copies=[dict(copy_id=j,chain_index=j,raw_seq=s)for j,s in enumerate(r['seqs'])]
  for j,cp in enumerate(copies):
   s=cp['raw_seq'];assert s.isascii() and not set(s.upper())-set('ACGUTXN')
   cs=canonical(s);k=pdb+'_'+h(s)
   cp.update(key=k,raw_seq_sha256=h(s),seq_sha256=h(cs),length=len(s),copy_ordinal=j)
   q=dict(target_pdb=pdb,raw_seq=s,raw_seq_sha256=h(s),seq=cs,seq_sha256=h(cs),L=len(s),query_date=day['conservative'],query_cutoff=day['limit'],query_date_sources=day['sources'],key=k)
   assert queries.setdefault(k,q)==q
   rep+=1
  samples.append(dict(split=name,target_pdb=pdb,tag_or_pdb=tag,copies=copies))
assert (len(samples),rep,len(queries),len({(s['split'],s['tag_or_pdb'])for s in samples}))==(790,1237,964,790)
save('meta/samples.json',samples);save('meta/queries.json',queries)
qs={q['seq']for q in queries.values()}
universe=sorted(set(cols)|qs,key=lambda s:(len(s),s))
save('meta/sequences.json',universe)
Path('rfam/target.fa').write_text(''.join(f'>s{i}\n{s}\n'for i,s in enumerate(universe)if s in qs))
print(len(qs),len(cols),len(universe),Counter(x for r in pool for x in r['excluded']),len(deny))
print([(r['template_id'],set(r['raw_seq'])-set('ACGUXNT'))for r in pool if 'alphabet'in r['excluded']and len(r['excluded'])==1][:50])
