from pathlib import Path
import csv,os,json,hashlib,itertools,datetime as dt
from collections import Counter,defaultdict
c,f,p,t1,base,tb=[Path(os.environ[k])for k in ('C','F189','POOL','T1','BASE','TB')]
read=lambda x:json.loads(x.read_bytes())
sha=lambda x:hashlib.sha256(x).hexdigest()
h=lambda s:sha(s.encode())
def canonical(s):return ''.join(b if b in 'ACGU'else 'N'for b in s.upper().replace('T','U'))
s1=read(c/'STAGE1C_XRAY_CORPUS.json')
groups={'train577':s1['train'],'dev36':s1['dev'],'rnp76':read(f/'M1b_RNP_Train.json')['targets'],'rnp30':read(f/'M1b_RNP_Dev.json')['targets'],'sealed71':read(c/'SEALED_BLIND_INPUTS_71.json')['targets']}
view=read(f/'release_dates_verified_189.json')
v={k.lower():z['release_date']for k,z in view.items()}
root=Path(read(f/'config189.json')['root'])
aux={k.lower():z['release_date']for k,z in read(root/'common/release_date_cache.json').items()}
obs={k.lower()for k in read(root/'common/obsolete_to_successor.json')}
G={k:set(a['pdb'].lower()for a in rows)for k,rows in groups.items()}
sets={k:set(read(f/'partition189.json')[k])for k in ('template_deny_both','template_deny_train_extra')}
tab=list(csv.DictReader(next(p.glob('*meta.tsv')).open(),delimiter='\t'))
fa={row.splitlines()[0]:''.join(row.splitlines()[1:]) for row in next(p.glob('*.fasta')).read_text().split('>')if row}
dates={};keys={};rawset=set();cut='2021-09-30'
for r in tab:
 pid=r['pdb'].lower()
 assert dates.setdefault(pid,r['first_release_date'])==r['first_release_date']
 s=fa[r['template_id']];assert len(s)==int(r['length'])and h(s)==r['seq_sha256']
 rawset.add(s)
def diff(d,k):
 ps=set(k)&set(d)
 return dict(matches=len(ps),missing=len(set(k)-ps),equal=sum(k[z]==d[z]for z in ps),later=sum(k[z]<d[z]for z in ps),earlier=sum(k[z]>d[z]for z in ps),cross_after=sorted(z for z in ps if d[z]>cut>=k[z]))
def keys0(r):
 if 'seqs'in r:return [(r['pdb'].lower(),h(s),len(s))for s in r['seqs']]
 return [(r['pdb'].lower(),z['identity'],int(z['length']))for z in r['chains']if z['kind']=='rna']
out=dict(date_records=len(v),meta_vs_verified=diff(v,dates),meta_vs_common=diff(aux,dates),n_chains_verified=sum(r['pdb'].lower()in v for r in tab),changed_chains=sum(r['pdb'].lower()in v and r['first_release_date']!=v[r['pdb'].lower()]for r in tab),pdb_pool=len(dates),n_chains=len(tab),raw_seq=len(rawset),canonical_seq=len(set(map(canonical,rawset))),noncanonical=sum(bool(set(k)-set('ACGU'))for k in rawset),noncanonical_chains=sum(bool(set(s)-set('ACGU'))for s in fa.values()),max_l=max(map(len,fa.values())),min_l=min(map(len,fa.values())),obs=sorted(set(dates)&obs),intersections={k:len(set(dates)&ps)for k,ps in (G|sets).items()},queries={},duplicates={a+'+'+b:len(G[a]&G[b])for a,b in itertools.combinations(G,2)})
for r in tab:
 z=r['pdb'].lower();r['date2']=max(dates[z],v.get(z,''));r['date3']=max(r['date2'],aux.get(z,''))
out['admissible_counts']={}
for field in ['date2','date3']:
 keep=[r for r in tab if r[field]<=cut and r['pdb'].lower()not in G['sealed71']|obs]
 out['admissible_counts'][field]=[len({r['pdb']for r in keep}),len(keep),len({r['seq_sha256']for r in keep})]
def merge(ps):return len(set().union(*ps))
for name,records in groups.items():
 q={r['pdb'].lower():r['release_date']for r in records if 'release_date'in r}
 rr=G[name]
 arr=[key for r in records for key in keys0(r)]
 keys[name]=set(arr)
 out['queries'][name]=dict(n=len(records),pdb=len(rr),copies=len(arr),keys=len(keys[name]),seq=len({b for a,b,z in arr}),alphabet=sorted({ch for r in records for seq in r.get('seqs',[])for ch in seq}),length=[min(z for a,b,z in arr),max(z for a,b,z in arr)],n_dates=len(q),dates=[min(q.values()),max(q.values())]if q else [],v_hits=len(rr&v.keys()),aux_hits=len(rr&aux.keys()),aux_after=sum(aux[z]>cut for z in rr&aux.keys()),earliest_aux=min([aux[z]for z in rr&aux.keys()]or ['-']),meta_hits=len(set(dates)&rr),vs_verified=diff(v,q),vs_aux=diff(aux,q),vs_meta=diff(dates,q),missing_all=sorted(rr-(v.keys()|aux.keys()|dates.keys()|q.keys())))
out['keys']=merge(keys.values());out['pdb']=merge(G.values());out['queries_unique_seq_hashes']=len({b for a,b,z in set.union(*keys.values())})
out['key_overlap']={a+'+'+b:len(keys[a]&keys[b])for a,b in itertools.combinations(G,2)}
out['pdb_key_length']=sum(z for a,b,z in set.union(*keys.values()))
out['sealed_pdb_pool']=sorted(G['sealed71']&set(dates))
out['sealed_repeat_different_seq']={pdb:len(vals)for pdb in G['sealed71']if len(vals:={tuple(r['seqs'])for r in groups['sealed71']if r['pdb'].lower()==pdb})>1}
out['train_blocked']={name:len(G[name]&sets['template_deny_train_extra'])for name in G}
if __name__=='__main__':
 Path('date_diffs.tsv').write_text('pdb\tpool\tverified\tcommon\n'+''.join('\t'.join([z,dates[z],v.get(z,'-'),aux.get(z,'-')])+'\n'for z in sorted(dates) if (v.get(z,dates[z])!=dates[z]or aux.get(z,dates[z])!=dates[z])))
 Path('date_qc.json').write_text(json.dumps(out,indent=1)+'\n')
 print({k:x for k,x in out.items()if k!='queries'})
 for k,z in out['queries'].items():print(k,z)
