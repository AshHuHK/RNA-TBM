"""Re-extract six observed sites per registered residue directly from verified mmCIF.
No producer imports, no coordinate estimation. Refuse forbidden or unregistered targets before I/O.
"""
from collections import defaultdict,Counter
import io, json, hashlib, os, time
from pathlib import Path
import gemmi
import numpy as np

def require(ok,msg):
    if not ok:
        raise ValueError(msg)

def filepin(path,pin):
    buf=Path(path).read_bytes()
    require(hashlib.sha256(buf).hexdigest()==pin,'source digest '+str(path))
    return buf

def scan(buf,pdb,chains,observations):
    blk=gemmi.cif.read_string(buf).sole_block()
    decode=gemmi.cif.as_string
    require(decode(blk.find_value('_entry.id')).lower()==pdb==blk.name.lower(),'entry')
    registered={}
    for row in blk.find('_entity_poly.',['type','entity_id','pdbx_strand_id','pdbx_seq_one_letter_code_can']):
        kind,eid,auth,seq=map(decode,row)
        if kind.lower()=='polyribonucleotide':
            for ch in auth.split(','):
                require(ch.strip() not in registered,'duplicate chain')
                registered[ch.strip()]=(eid,''.join(seq.split()).upper().replace('T','U'))
    labels={decode(i):decode(j)for i,j in blk.find('_struct_asym.',['id','entity_id'])}
    lookup={}
    for r,c in chains:
        name=r['chain_id']
        require(name==c['auth_chain'] and registered[name]==(c['entity_id'],r['raw_seq']),'chain identity')
        lookup[name]=c['entity_id']
    atoms=blk.find('_atom_site.',('pdbx_PDB_model_num auth_asym_id label_asym_id label_entity_id '
            'label_seq_id label_atom_id label_comp_id label_alt_id occupancy Cartn_x Cartn_y Cartn_z').split())
    first=atoms[0][0]
    possible=defaultdict(set)
    obs=defaultdict(lambda:defaultdict(list))
    include=set('P N1 N9 N2 N3 N4 N6 N7 C2 C4 C5 C6 C8 O2 O4 O6'.split())|{"C1'","C4'","O5'","C3'"}
    for j,raw in enumerate(atoms.column(1)):
        if raw not in lookup and not raw.startswith(("'",'"')):
            continue
        ch=decode(raw)
        a=atoms[j]
        if ch not in lookup or a[0]!=first or a[3]!=lookup[ch]:
            continue
        lab=decode(a[2])
        require(labels[lab]==a[3],'label entity')
        possible[ch].add(lab)
        name=decode(a[5])
        if name in include:
            weight=gemmi.cif.as_number(a[8])
            if np.isfinite(weight) and weight>0:
                xyz=[float(a[m])for m in (9,10,11)]
                require(np.isfinite(xyz).all(),'nonfinite xyz')
                obs[ch][int(a[4])-1].append((name,decode(a[6]),decode(a[7]),weight,xyz))
    stats=Counter()
    for r,c in chains:
        ch=r['chain_id']
        require(c['model']==first,'wrong model')
        if len(possible[ch])!=1:
            require(c['reject']=='ambiguous_or_absent_label','ambiguous mapping')
            stats['ambiguous']+=1
            continue
        require(possible[ch]=={c['label_chain']},'chain mismatch')
        seq=r['seq']
        x=np.full((len(seq),6,3),np.nan,np.float32)
        for idx,points in obs[ch].items():
            require(0<=idx<len(seq),'bad residue number')
            if seq[idx]=='N':
                stats['unknown']+=1
                continue
            groups=defaultdict(list)
            for name,mon,alt,w,pos in points:
                groups[mon,alt].append(w)
            chosen=min(groups,key=lambda v:(not bool(v[1]),-sum(groups[v])/len(groups[v]),v[1],v[0]))
            if chosen[1]:
                stats['altloc']+=1
            names=['P',"C4'","C1'",'N9' if seq[idx] in 'AG' else 'N1',"O5'","C3'"]
            selected={}
            for name,mon,alt,w,pos in points:
                if mon==chosen[0] and alt in ('',chosen[1]) and name in names and w>selected.get(name,0):
                    x[idx,names.index(name)]=pos
                    selected[name]=w
        count=int(np.isfinite(x[:,2,0]).sum())
        require(count==c['n_direct'] and (count<2)==bool(c['reject']),'chain coverage')
        if count>=2:
            start=c['offset']
            require(np.array_equal(observations[start:start+len(x)],x,equal_nan=True),f'coordinate mismatch {pdb}/{ch}')
            stats.update(chains=1,positions=len(x),direct=count,observed=int(np.isfinite(x[...,0]).sum()))
        else:
            stats['insufficient']+=1
    return stats

def audit(root,out):
    start=time.monotonic()
    rows=json.loads(filepin(root/'meta/input_pool.json','f79860afbd9ae7550d8ba1f7d4796ee9ecec3d00e920411a5922e8d2e0eb6bf7'))
    registry=json.loads(filepin(root/'pool/registry.json','2709e448bd70be1169fa1833bc208df6f82974a59a59d6787628b0e341df2c0c'))
    observed=np.load(io.BytesIO(filepin(root/'pool/observed.npy','095794a09d824fd4e4fd1b3cc6cd75d9e943be8bdcfc358e90935cd6056e358e')),allow_pickle=False)
    deny=set(json.loads(filepin(root/'meta/deny.json','e5df74355c14abf7275c4dcec8f923de8f33cac6bf851135e6049cea49eb6568'))['GLOBAL_RNA_DENY'])
    bypdb=defaultdict(list)
    for c in registry:
        r=rows[c['row']]
        require(c['pdb']==r['pdb'] and c['pdb'] not in deny and not r['excluded'],'disallowed chain')
        bypdb[c['pdb']].append((r,c))
    pins=filepin(root/'meta/CIF_INPUTS.sha256','0321ec35820ce2b361ee8267f53978bd75dce719853606fd3f3829e9a8dac76a')
    hashes={path:d for d,path in (line.split('  ') for line in pins.decode().splitlines())}
    require(len(bypdb)==len(hashes)==3633,'missing source PDB')
    stats=Counter()
    with (out/'CIF.jsonl').open('w')as log:
        for i,(pdb,chains) in enumerate(sorted(bypdb.items()),1):
            path=chains[0][0]['cif_path']
            require(Path(path).name==pdb+'.cif' and Path(path).parent.name=='mmcif' and
                    all(r['cif_path']==path and c['cif_sha256']==hashes[path]for r,c in chains),'CIF path')
            local=scan(filepin(path,hashes[path]),pdb,chains,observed)
            stats.update(local)
            print(json.dumps(dict(pdb=pdb,sha=hashes[path],**local)),file=log)
            if i%150==0:
                print(i,round(time.monotonic()-start,1),stats,flush=True)
    summary=dict(passed=True,cif=len(bypdb),registry=len(registry),elapsed_s=time.monotonic()-start,**stats)
    (out/'CIF.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(summary)
if __name__=='__main__':
    audit(Path(os.environ['STEP1']),Path('checks'))

