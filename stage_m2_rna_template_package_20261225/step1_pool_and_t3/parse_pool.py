"""First model, unambiguous author chain and entity registration, observed coordinates only."""
from mcommon import *
import gemmi,multiprocessing as mp,math
base_names={"N9","N1","C2","C4","C5","C6","N3","C8","N7","O6","N6","O4","N4","O2","N2"}
keep=base_names|{"P","C4'","C1'","O5'","C3'"}
Str=gemmi.cif.as_string
def cww(seq,x,bc):
 # Vectorized equivalent of the Stage T WC/wobble geometric rule.
 ii=np.flatnonzero(np.isfinite(x).all(1)&np.isfinite(bc).all(1))
 if np.isfinite(x).all(1).sum()<6 or len(ii)<4:return []
 d=bc[ii][None]-bc[ii][:,None];d2=(d*d).sum(-1)
 a,b=np.where((ii[None]-ii[:,None]>=3)&(d2>=4)&(d2<=8.5**2))
 z=np.sqrt(d2[a,b]);u=d[a,b]/z[:,None];i=ii[a];j=ii[b]
 vec=bc-x;vec=vec/np.maximum(np.linalg.norm(vec,axis=1,keepdims=True),1e-4)
 dc=np.linalg.norm(x[i]-x[j],axis=1)
 good=(dc>=8.5)&(dc<=12.5)&(z<=7.2)&((vec[i]*u).sum(1)>.35)&((vec[j]*-u).sum(1)>.35)
 return [[int(a),int(b)]for a,b in zip(i[good],j[good])if seq[a]+seq[b]in {'AU','UA','GC','CG','UG','GU'}]
def one(pdb):
 rows=by[pdb]
 path=Path(rows[0]['cif_path'])
 assert path.stem==pdb and path.parent.name=='mmcif'and all(r['cif_path']==str(path)for r in rows)
 buf=path.read_bytes();sh=hashlib.sha256(buf).hexdigest()
 b=gemmi.cif.read_string(buf).sole_block();del buf
 assert b.name.lower()==pdb and Str(b.find_value('_entry.id')).lower()==pdb
 entities=defaultdict(list)
 for r in b.find('_entity_poly.',['entity_id','type','pdbx_seq_one_letter_code_can','pdbx_strand_id']):
  e,ty,s,chains=map(Str,r)
  if ty.lower()!='polyribonucleotide':continue
  for auth in chains.split(','):entities[auth.strip()].append((e,''.join(s.split()).upper().replace('T','U')))
 asym={Str(k):Str(e)for k,e in b.find('_struct_asym.',['id','entity_id'])}
 keys={}
 for r in rows:
  c=r['chain_id']
  (e,s),=entities[c];assert s==r['raw_seq'],(r,pdb,s)
  keys[c]=e
 tags='auth_asym_id label_entity_id label_asym_id label_seq_id label_atom_id label_alt_id occupancy Cartn_x Cartn_y Cartn_z pdbx_PDB_model_num label_comp_id'.split()
 at=b.find('_atom_site.',tags)
 assert len(at)
 labels=defaultdict(set);seen=defaultdict(lambda:defaultdict(list))
 model=at[0][10]
 # Iterate the author column only to skip unrelated macromolecules.
 for k,a in enumerate(at.column(0)):
  if a not in keys:
   if not a.startswith(("'",'"')):continue
   a=Str(a)
   if a not in keys:continue
  row=at[k]
  if row[1]!=keys[a]or row[10]!=model:continue
  lab=Str(row[2]);assert asym[lab]==row[1]
  labels[a].add(lab)
  name=Str(row[4])
  if name not in keep:continue
  pos=int(row[3])-1
  occ=gemmi.cif.as_number(row[6])
  if not math.isfinite(occ) or occ<=0: continue
  pt=tuple(float(row[l])for l in (7,8,9))
  assert all(map(math.isfinite,pt))
  seen[a][pos].append((Str(row[11]),Str(row[5]),name,occ,pt))
 output=[]
 for r in rows:
  a=r['chain_id'];n=r['length'];s=r['seq'];meta=dict(row=r['row'],pdb=pdb,cif_sha256=sh,auth_chain=a,entity_id=keys[a],model=model)
  if len(labels[a])!=1:
   output.append((meta|dict(reject='ambiguous_or_absent_label',label_options=sorted(labels[a])),None));continue
  meta['label_chain'],=labels[a]
  xyz=np.full((n,6,3),np.nan,'f');bc=np.full((n,3),np.nan,'f')
  altloc={};unknown=0
  for i,atoms in seen[a].items():
   assert 0<=i<n,(pdb,a,i,n)
   if s[i]=='N':unknown+=1;continue
   options=defaultdict(list)
   for res,alt,name,occ,pt in atoms:options[(res,alt)].append(occ)
   alts=[k for k in options if k[1]]or list(options)
   res,alt=min(alts,key=lambda k:(-sum(options[k])/len(options[k]),k[1],k[0]))
   if alt or len(options)>1:altloc[str(i)]=[res,alt]
   chosen={}
   for mon,cf,name,occ,pt in atoms:
    if mon!=res or cf and cf!=alt:continue
    if name not in chosen or occ>chosen[name][0]:chosen[name]=(occ,pt)
   for j,name in enumerate(['P',"C4'","C1'",'N9'if s[i]in 'AG'else'N1',"O5'","C3'"]):
    if name in chosen:xyz[i,j]=chosen[name][1]
   pts=[p[1]for m,p in chosen.items()if m in base_names]
   if pts:bc[i]=np.mean(np.array(pts,dtype='f'),axis=0,dtype='d')
  count=int(np.isfinite(xyz[:,2]).all(1).sum())
  meta.update(n_direct=count,altloc=altloc,unknown_positions_masked=unknown,bp_cww=cww(s,xyz[:,2],bc),reject=None if count>=2 else 'fewer_than_two_direct_C1')
  output.append((meta,xyz if not meta['reject']else None))
 return output
if __name__=='__main__':
 active()
 deny=set(load('meta/deny.json')['GLOBAL_RNA_DENY']);tab=load('meta/input_pool.json')
 by=defaultdict(list)
 for r in tab:
  if r['excluded']:continue
  assert r['release_date']<='2021-09-30' and r['pdb']not in deny and 10<=r['length']<=738 and set(r['seq'])<=set('ACGUN')
  by[r['pdb']].append(r)
 print(now(),len(by),sum(map(len,by.values())),gemmi.__version__)
 data=[];xyz=[];offset=0;reject=Counter()
 with mp.get_context('fork').Pool(int(sys.argv[1]))as pool:
  for i,out in enumerate(pool.imap(one,sorted(by))):
   if i%100==0:active();print(now(),i,len(data),offset,reject)
   for meta,x in out:
    r=tab[meta['row']]
    if x is not None:
     meta.update(offset=offset,seq_index=uid[r['seq']]);xyz.append(x);offset+=len(x)
    else:reject[meta['reject']]+=1
    data.append(meta)
 data.sort(key=lambda r:r['row'])
 np.save('pool/observed.npy',np.concatenate(xyz),allow_pickle=False)
 save('pool/registry.json',data)
 print(now(),len(data),offset,reject)
