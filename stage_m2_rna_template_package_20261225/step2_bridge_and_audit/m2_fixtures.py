"""Deterministic toy coordinates for interface validation. Never substitute them for Step 1 evidence."""
from pathlib import Path
import json
import datetime as dt
import numpy as np
import torch
from rna_template_bridge import (VERSION,SPECS,ALPHABET,LOCAL6,sha,canonical,key_of,cutoff,
                                 frame_from_points,index_digest,RNATemplateIndex)

def write_json(p,obj):
    data=(json.dumps(obj,sort_keys=True,allow_nan=False)+'\n').encode()
    p.write_bytes(data)
    return sha(data)

def blank(k,L):
    return {key:np.zeros((k,)+tuple(L if d=='L' else int(d) for d in dims),dtype=kind)
            for key,(kind,dims) in SPECS.items()}

def synthetic(raw,k=6,high=False):
    seq=canonical(raw)
    n=len(seq)
    a=blank(k,n)
    hits=[]
    for i in range(k):
        typ=np.array([ALPHABET.index(c)for c in seq],dtype='u1')
        j=i%n
        is_high=high and i==k-1
        if not is_high:
            # Test-only residue classes are independent of geometry. No biological sequence is designed.
            neq=np.arange(n)%4==i%4
            typ[neq]=5
            typ[j]=5
            if all(t==5 for t in typ):
                typ[0]=1
        a['template_index'][i]=np.arange(n)
        a['mapped_mask'][i]=True
        a['template_aatype'][i]=typ
        X=a['coords'][i]
        mask=a['atom_mask'][i]
        grid=np.column_stack([np.arange(n)*5,np.sin(np.arange(n)*.4+i),np.cos(np.arange(n)*.7)])
        X[:,1]=grid
        X[:,0]=grid+[1.,2.,0.]
        X[:,2]=grid+[-1.,.4,1.]
        X[:,3]=grid+[0.,.6,1.4]
        mask[:]=True
        mask[typ==5,3]=False
        X[~mask]=0.
        a['frame_origin'][i]=X[:,1]
        a['frame_axes'][i],a['frame_mask'][i]=frame_from_points(X[:,1],X[:,0],X[:,2],np.ones(n,bool))
        a['frame_source'][i]=1
        a['cos_conf'][i]=.9
        a['map_support'][i]=.75
        known=(typ!=5)&(np.array(list(seq))!='N')
        a['align_conf'][i]=a['cos_conf'][i]*a['map_support'][i]*known
        nm=int(sum(ALPHABET[t]==c and c!='N' for t,c in zip(typ,seq)))
        a['seq_id'][i]=nm/n
        a['coverage'][i]=a['align_coverage'][i]=1.
        a['t3_score'][i]=.99 if is_high else .9-.075*i
        tpl=''.join(ALPHABET[t]for t in typ)
        th=sha(tpl.encode())
        if any(h['tpl_seq_sha256']==th for h in hits):
            th=sha(tpl.encode()+b'N')
        hits.append(dict(row=i,rank=i+1,tier='high_id' if is_high else 'std_le95',
                         tier_rank=1 if is_high else i+1,pdb=f'z{i:03d}',auth_chain='R',label_chain='B',entity_id='1',
                         tpl_seq_sha256=th,tpl_len=n+(th!=sha(tpl.encode())),release_date='1970-01-01',
                         tpl_date_sources={'pool_meta':'1970-01-01','verified_189':None},pool_row=i,
                         source_digest=sha(f'toy{i}'.encode()),mapping_digest=sha(a['template_index'][i].tobytes()),
                         n_match=nm,n_direct=n,n_aligned=n,seq_id=nm/n,coverage=1.,align_coverage=1.,
                         t3_score=float(a['t3_score'][i])))
    return a,hits

def one_spec(seq,aid=3,copy=0,offset=0):
    return dict(raw_seq=seq,aid=aid,copy_id=copy,token_cols=list(range(offset,offset+len(seq))),res_idx=list(range(len(seq))))

def fake_ifd(specs,N=None):
    N=N or max(t for s in specs for t in s['token_cols'])+1
    aids=torch.full((N,),1000,dtype=torch.long)
    ids=torch.zeros(N,dtype=torch.long)
    isrna=torch.zeros(N,dtype=torch.bool)
    aa=torch.full((N,),20,dtype=torch.long)
    for spec in specs:
        col=spec['token_cols']
        ix=spec['res_idx']
        aids[col]=spec['aid']
        ids[col]=torch.tensor(ix)+1
        isrna[col]=True
        s=canonical(spec['raw_seq'])
        aa[col]=torch.tensor([LOCAL6[ALPHABET.index(s[i])]for i in ix])
    return dict(asym_id=aids,residue_index=ids,is_rna=isrna,atom_to_token_idx=torch.arange(N),
                distogram_rep_atom_mask=torch.ones(N,dtype=torch.bool),msa=aa[None],template_aatype=aa[None],
                restype=torch.nn.functional.one_hot(aa,num_classes=32).float())

def fixture(root,specs,*,k=5,high=False,split='Stage1C_Train',pdb='2abc',day='2018-04-10',mutate=None):
    root=Path(root)
    (root/'meta').mkdir(parents=True,exist_ok=True)
    deny=write_json(root/'meta/deny.json',{'GLOBAL_RNA_DENY':['9bad']})
    rows={}
    copies=[]
    for position,s in enumerate(specs):
        raw=s['raw_seq']
        key=key_of(pdb,raw)
        seq=canonical(raw)
        cp=dict(copy_id=s['copy_id'],copy_ordinal=position,raw_seq=raw,key=key,raw_seq_sha256=key[5:],
                length=len(seq),chain_index=position,seq_sha256=sha(seq.encode()))
        if 'index_sha256' in s:
            cp.update(s)
            cp['representative_token_cols']=[]
            for j in range(len(raw)):
                z=[t for t,i,name in zip(s['token_cols'],s['res_idx'],s['center_atom_names']) if i==j and name=="C1'"]
                cp['representative_token_cols'].append(z[0]if len(z)==1 else -1)
        copies.append(cp)
        if key in rows:
            continue
        a,hits=synthetic(raw,k,high)
        q=dict(target_pdb=pdb,raw_seq=raw,seq=seq,query_seq=seq,key=key,seq_sha256=cp['seq_sha256'],
               raw_seq_sha256=key[5:],L=len(raw),query_date=day,query_cutoff=cutoff(day),
               query_date_sources=dict(corpus=day),schema_version='m2_v1',K=k,hits=hits,
               eligibility_ledger=key+'.json',status='mapped' if k else 'explicit_unmapped',
               reason='interface_fixture',npz_relpath=key+'.npz')
        if mutate:
            mutate(q,a)
        p=root/q['npz_relpath']
        np.savez(p,**a)
        q.update(npz_sha256=sha(p.read_bytes()),size=p.stat().st_size,
                 ledger_sha256=write_json(root/q['eligibility_ledger'],dict(key=key)))
        rows[key]=q
    sample=dict(split=split,tag_or_pdb=pdb,target_pdb=pdb,copies=copies)
    doc=dict(**VERSION,entries=list(rows.values()),samples=[sample],fixture_only=True)
    pin=write_json(root/'m2_manifest.json',doc)
    return RNATemplateIndex(root,pin,deny_sha256=deny)

