from probe import *
import time,sys
by_seq=defaultdict(set);catalog=read(t1/'rinalmo_train_per_nt/index.json')
prep=Path(os.environ['UP'])/'data/rebuilt_modified/protenix_prepared'
ed={r['pdb_id'].lower():r['first_release_date']for r in csv.DictReader(next(prep.glob('*date_filter_*.csv')).open())}
d3={z:max([dates[z],aux.get(z,''),v.get(z,''),ed.get(z,'')])for z in dates}
diff_dates={z:[dates[z],v.get(z),ed.get(z),aux.get(z),d3[z]]for z in dates if d3[z]!=dates[z]}
tdeny=sets['template_deny_both']|sets['template_deny_train_extra']|G['sealed71']|obs
info={}
for key,day in read(Path('query_dates_metadata.json')).items():assert day['limit']<=cut
def stats(rows):
 raw={fa[r['template_id']]for r in rows};s=set(map(canonical,raw))
 missing={k for k in s if hashlib.sha1(k.replace('N','X').encode()).hexdigest()not in catalog}
 return dict(chains=len(rows),pdb=len(set(r['pdb']for r in rows)),raw=len(raw),canon=len(s),nt=sum(map(len,s)),missing=len(missing),nt_missing=sum(map(len,missing)))
for k,deny in [('none',set()),('dev',G['dev36']|G['rnp30']|G['sealed71']),('full',tdeny)]:
 rows=[r for r in tab if r['pdb'].lower()not in deny and d3[r['pdb'].lower()]<=cut]
 info[k]=stats(rows)
 info[k+'_738']=stats([r for r in rows if int(r['length'])<=738])
print(info,diff_dates,flush=True)
denied=tdeny
df={z:day['limit']for z,day in read(Path('query_dates_metadata.json')).items()}
lmax=max(z for a,b,z in set.union(*keys.values()))
eligible=[(r['pdb'].lower(),int(r['length']))for r in tab if r['pdb'].lower()not in denied and int(r['length'])<=2*lmax]
bins={}
for k,kk in keys.items():
 counts=[len({z for z,m in eligible if d3[z]<=df.get(a,'')and m*2>=n and m<=2*n and z!=a})for a,b,n in kk]
 bins[k]=dict(min_pdb=min(counts),n_lt8=sum(x<8 for x in counts),n0=counts.count(0))
print(bins,flush=True)
old=set(read(tb/'train_dev.json')['kept']+read(tb/'train_dev.json')['excluded'])
oldcanon={k for k,z in catalog.items()if set(z['tids'])&old}
newcanon={hashlib.sha1(canonical(k).replace('N','X').encode()).hexdigest()for k in rawset}
incomp={a:catalog[a]['tids'][:4]for a in oldcanon-newcanon}
print('canonical unresolved',len(incomp),list(incomp.values())[:6])
probed=[]
import gemmi
rows=[r for r in tab if r['pdb'].lower()not in denied and 10<=int(r['length'])<=738]
byid={r['pdb']:r for r in rows}
for i,r in enumerate(sorted(byid.values(),key=lambda r:r['pdb'])):
 if i%349!=13:continue
 t=time.perf_counter()
 b=gemmi.cif.read_file(r['cif_path']).sole_block()
 c=b.find_values('_atom_site.label_asym_id');author=b.find_values('_atom_site.auth_asym_id')
 probed.append([r['pdb'],len(c),round(time.perf_counter()-t,4),r['chain_id'] in set(c),r['chain_id'] in set(author)])
print(probed)
Path('sizes.json').write_text(json.dumps(dict(pool=info,deltas=diff_dates,eligibility=bins,old_missing=incomp,parse_seconds=probed),indent=1)+'\n')
