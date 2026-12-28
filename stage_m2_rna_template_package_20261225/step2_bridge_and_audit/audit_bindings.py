"""Independent M2 input identities, source dates, deny sets, training isolation, ridge coefficients."""
from __future__ import annotations
import csv, json, gzip, pickle, re, os, hashlib, time
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from audit_step1_pack import must,digest,limit
from audit_pins import PINS

def read(path):
    return json.loads(Path(path).read_bytes())

def array_hash(a):
    return digest(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes('C'))

def canonical(s):
    return ''.join(c if c in 'ACGU' else 'N'for c in s.upper().replace('T','U'))

def identity(s):
    return digest(s.encode('ascii'))

def rnp(row,cm,folder):
    def pin(path,k):
        buf=Path(path).read_bytes()
        must(digest(buf)==row[k],k)
        return buf
    tr=json.loads(pin(folder/row['trace'],'trace_sha256'))['summary']
    full=pickle.loads(gzip.decompress(pin(row['bioassembly_path'],'bioassembly_sha256')))
    it=np.array(full['token_array'].get_annotation('centre_atom_index'))
    at=full['atom_array'][it]
    must(row['pdb']==full['pdb_id'].lower() and len(it)==row['total_tokens'] and
         array_hash(it)==tr['center_idx_sha'] and array_hash(at.asym_id_int)==tr['asym_sha'],'RNP centers')
    copies=[]
    aids=list(dict.fromkeys(at.asym_id_int.tolist()))
    for aid in aids:
        cols=np.flatnonzero(at.asym_id_int==aid)
        a=at[cols]
        if not np.any(a.is_rna):
            continue
        eid,=set(a.label_entity_id.tolist())
        rec,=[r for r in row['chains']if r['aid']==aid and r['kind']=='rna']
        s=full['sequences'][eid]
        ri=a.res_id.astype('int64')-1
        must(set(ri)==set(range(len(s))) and np.all(np.diff(ri)>=0) and np.all(a.is_rna==1) and
             eid==rec['entity_id'] and identity(s)==rec['identity'] and len(cols)==rec['n_tokens'] and
             array_hash(np.stack([cols,ri],axis=1))==rec['index_sha256'],'RNP raw indices')
        by=defaultdict(list)
        for i,c in enumerate(cols):
            if a.atom_name[i]=="C1'":
                by[ri[i]].append(int(c))
        reps=[by[j][0]if len(by[j])==1 else -1 for j in range(len(s))]
        expected=dict(raw_seq=s,copy_id=aid,aid=aid,entity_id=eid,index_sha256=rec['index_sha256'],
              token_cols=cols.tolist(),res_idx=ri.tolist(),center_atom_names=a.atom_name.tolist(),
              representative_token_cols=reps,trace_sha256=row['trace_sha256'],bioassembly_sha256=row['bioassembly_sha256'],
              center_idx_sha=tr['center_idx_sha'],asym_sha=tr['asym_sha'])
        cm.update(copies=1,residues=len(s),tokens=len(cols),expanded=int(len(cols)!=len(s)),
                  x=int('X'in s),unrepresented=reps.count(-1))
        copies.append(expected)
    must(len(copies)==row['n_rna_chains'],'RNA copy count')
    return copies

def check_binding(samples,expected,entries,qdays):
    actual={(s['split'],s['tag_or_pdb']):s for s in samples}
    must(len(samples)==len(actual) and set(actual)==set(expected),'split/key collision')
    keys=set()
    for k,(pdb,cps) in expected.items():
        sample=actual[k]
        must(pdb==sample['target_pdb'] and len(cps)==len(sample['copies']),'wrong target')
        for i,(cp,ref)in enumerate(zip(sample['copies'],cps)):
            s=ref['raw_seq']
            key=pdb+'_'+identity(s)
            cs=canonical(s)
            must(all(cp[x]==v for x,v in dict(ref,key=key,length=len(s),copy_ordinal=i,
                 raw_seq_sha256=identity(s),seq_sha256=identity(cs)).items()),'copy/position mismatch')
            day=qdays[pdb]
            q=entries[key]
            want=dict(key=key,target_pdb=pdb,raw_seq=s,seq=cs,query_seq=cs,L=len(s),raw_seq_sha256=identity(s),
                      seq_sha256=identity(cs),query_date_sources=day,query_date=min(day.values()),query_cutoff=limit(min(day.values())))
            must(all(q[x]==v for x,v in want.items()),'query mismatch '+key)
            keys.add(key)
    must(keys==set(entries),'orphan keys')
    return {k:dict(pdb=v[0],copies=v[1])for k,v in expected.items()}

def sources(root):
    data=(root/'meta/SOURCE_INPUTS.sha256').read_bytes()
    must(digest(data)==PINS['meta/SOURCE_INPUTS.sha256'],'source index mismatch')
    paths={Path(name).name:Path(name)for _,name in [s.split('  ')for s in data.decode().splitlines()]}
    return paths

def check_refit(root,pool,deny,groups):
    r=root/'reranker_refit'
    dev=read(r/'dev_queries.json')
    devmap={q['template_id']:q for q in dev}
    allowed=set.union(*groups.values())|deny
    result={}
    records=read(r/'fit_data.json')
    for group in ['dev_queries','grid_candidates','fit_candidates']:
        data=read(r/(group+'.json'))
        if group=='dev_queries':
            rows=data
        else:
            rows=[]
            must(set(q['query']for q in data)==set(devmap),'query coverage')
            for i,d in enumerate(data):
                q=devmap[d['query']]
                if group=='fit_candidates':
                    must(records[i]['key']==d['query'] and records[i]['candidates']==d['candidates'],'fit binding')
                for c in d.get('lists',[d.get('candidates')]):
                    for a in c:
                        must(a['release_date']<=limit(q['release_date']) and a['pdb']!=q['pdb'],'refit time/self')
                        rows.append(a)
        pids=set()
        for a in rows:
            u=pool[a['row']]
            must(not u['excluded'] and all(u[k]==a[k]for k in ['pdb','release_date','template_id']) and
                 u['release_date']<='2021-09-30','refit membership')
            pids.add(a['pdb'])
        must(not pids&allowed,'refit leakage')
        result[group]=dict(n=len(rows),pdb=len(pids),overlap={k:len(pids&v)for k,v in groups.items()},denied=len(pids&deny))
    model=read(r/'pairridge.json')
    features=['nw_norm','seq_id','coverage','rinalmo_aligned_mean_cos','rfam_soft_pp_support','pair_geom_sat',
              'pair_bp_exact','pair_severe_viol','stem_skeleton_cov','pair_support_frac','length_ratio','max_unmapped',
              'step_viol','template_cov','medoid_tm']
    must(model['keys']==features and len(devmap)==len(dev)==len(records)==60,'feature whitelist / refit count')
    vals=np.array([[[f[k]for k in features]for f in row['features']] for row in records])
    y=-np.log1p(np.asarray([row['rmsd']for row in records])[...,-1])
    x=(vals-vals.mean(1,keepdims=True)).reshape(-1,len(features))
    target=(y-y.mean(axis=1,keepdims=True)).ravel()
    sd=np.maximum(.025,x.std(axis=0))
    x=x/sd
    beta=np.linalg.solve(x.T@x+np.eye(len(features))*len(x)*model['rho'],x.T@target)
    err=float(np.max(np.abs(beta-model['coef'])))
    must(np.allclose(sd,model['std'],rtol=0,atol=1e-10) and err<1e-10,'refit failed')
    result['coefficient_max_error']=err
    return result

def run(root,doc,out):
    paths=sources(root)
    st=time.monotonic()
    folder=paths['partition189.json'].parent
    pure=read(paths['STAGE1C_XRAY_CORPUS.json'])
    rows=[pure['train'],pure['dev'],read(paths['M1b_RNP_Train.json'])['targets'],
          read(paths['M1b_RNP_Dev.json'])['targets'],read(paths['SEALED_BLIND_INPUTS_71.json'])['targets']]
    splits=['Stage1C_Train','Stage1C_Dev36','M1b_RNP_Train','M1b_RNP_Dev','Sealed71_Inputs']
    must(list(map(len,rows))==[577,36,76,30,71],'target counts')
    groups={k:{r['pdb'].lower()for r in group} for k,group in zip(['train577','dev36','rnp76','rnp30','sealed71'],rows)}
    partition=read(paths['partition189.json'])
    parts={k:set(partition[k])for k in ('template_deny_both','template_deny_train_extra')}
    parts.update({k:groups[k]for k in ('dev36','rnp30','sealed71')})
    parts['obsolete']={k.lower()for k in read(paths['obsolete_to_successor.json'])}
    deny=set.union(*parts.values())
    must(read(root/'meta/deny.json')==dict(components={k:sorted(v)for k,v in parts.items()},GLOBAL_RNA_DENY=sorted(deny),
         targets={k:sorted(v)for k,v in groups.items()}),'deny mismatch')
    must(set.union(*groups.values())<=deny,'unprotected target')
    dates=lambda path:{p.lower():v['release_date']for p,v in read(path).items()}
    verified=dates(paths['release_dates_verified_189.json'])
    aux=dates(paths['release_date_cache.json'])
    with next(p for p in paths.values()if p.suffix=='.csv').open()as f:
        datecsv={r['pdb_id'].lower():r['first_release_date'] for r in csv.DictReader(f)}
    w21=paths['preflight_wave21_cryoem.py'].read_text()
    wdates={i.lower():d for i,d in re.findall(r'\("([0-9A-Za-z]{4})",\s*"EMD-[^"]+",\s*[^,]+,\s*"(\d{4}-\d{2}-\d{2})"',w21)}
    prior={r['pdb'].lower():r['release']for r in read(paths['query.json'])}
    pool=read(root/'meta/input_pool.json')
    td=read(root/'meta/tpl_dates.json')
    pooldays={}
    raw={}
    for line in paths['rna_templates_le20210930.fasta'].read_text().splitlines():
        if line.startswith('>'):
            k=line[1:]
            must(k not in raw,'duplicate FASTA')
            raw[k]=''
        else:
            raw[k]+=line.strip()
    with paths['rna_templates_le20210930_meta.tsv'].open()as f:
        lut=list(csv.DictReader(f,delimiter='\t'))
    must(len(lut)==len(raw)==len(pool)==12840,'pool size')
    for i,(a,b)in enumerate(zip(lut,pool)):
        p=a['pdb'].lower()
        day=a['first_release_date']
        must(pooldays.setdefault(p,day)==day,'primary dates')
        d=dict(pool_meta=day,verified_189=verified.get(p),cache=aux.get(p),rna_date_csv=datecsv.get(p))
        mx=max(v for v in d.values()if v)
        must(td[p]==dict(tpl_date_sources=d,release_date=mx,status={k:'present'if v else'absent' for k,v in d.items()}),'date '+p)
        s=raw[a['template_id']]
        must(len(s)==int(a['length']) and identity(s)==a['seq_sha256'],'pool FASTA identity')
        reject=[k for k,bad in [('GLOBAL_RNA_DENY',p in deny),('global_date',mx>'2021-09-30'),
                    ('length_gt738',len(s)>738),('alphabet',set(s.upper())-set('ACGUTXN'))]if bad]
        must(b==dict(row=i,pdb=p,chain_id=a['chain_id'],template_id=a['template_id'],release_date=mx,
                length=len(s),raw_seq=s,seq=canonical(s),raw_seq_sha256=identity(s),seq_sha256=identity(canonical(s)),
                excluded=reject,cif_path=a['cif_path'],method=a['method'],resolution=a['resolution']),'pool row')
    must(set(td)==set(pooldays) and len(td)==4638,'invalid date coverage')
    print('pool verified',flush=True)
    refit=check_refit(root,pool,deny,groups)
    expected={}
    cm=Counter()
    qdates={}
    corpus={r['pdb'].lower():r['release_date']for group in rows[:4]for r in group}
    origin=dict(corpus=corpus,v189=verified,aux=aux,rna_date_csv=datecsv,pool=pooldays,W21=wdates,T5input=prior)
    for name,group in zip(splits,rows):
        for row in group:
            p=row['pdb'].lower()
            key=(name,row.get('tag',p))
            must(key not in expected,'duplicate tag')
            days={k:v[p]for k,v in origin.items()if p in v}
            must(days and qdates.setdefault(p,days)==days,'query dates')
            if name=='Sealed71_Inputs':
                must(limit(min(days.values()))=='2021-09-30','sealed cutoff')
            if name.startswith('M1b'):
                cps=rnp(row,cm,folder)
            else:
                cps=[dict(chain_index=i,copy_id=i,raw_seq=s)for i,s in enumerate(row['seqs'])]
            expected[key]=(p,cps)
    entries={r['key']:r for r in doc['entries']}
    must(len(entries)==len(doc['entries'])==964,'key counts')
    check_binding(doc['samples'],expected,entries,qdates)
    must(qdates['36mq']=={'W21':'2026-12-16'} and cm['copies']==152 and cm['expanded']==36,'special cases')
    meta=read(root/'query_dates_metadata.json')
    must(meta=={k:dict(conservative=min(v.values()),sources=v,limit=limit(min(v.values())))for k,v in qdates.items()},'query sources')
    info=dict(passed=True,manifest=digest((root/'m2_manifest.json').read_bytes()),pool=len(pool),dates=len(td),
         absent189=len(set(td)-set(verified)),denied=len(deny),pdb=len(qdates),samples=len(expected),keys=len(entries),
         copies=sum(len(v[1])for v in expected.values()),rnp=dict(cm),refit=refit,elapsed_s=time.monotonic()-st)
    (out/'bindings.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info)
if __name__=='__main__':
    root=Path(os.environ['STEP1'])
    run(root,read(root/'m2_manifest.json'),Path('checks'))

