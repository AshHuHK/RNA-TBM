"""M2 v1 RNA templates. Persistent data is compact and never enters the protein namespace."""
from __future__ import annotations

import datetime as dt
import hashlib
import io
import json
import math
import re
import zipfile
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VERSION = dict(schema_version="m2_v1", residue_vocab="local6", distance_anchor="C1'",
               base_kind="N9_N1", frame_convention="ref_then_c1", axes_layout="rows")
LOCAL6 = [31,21,23,22,24,25]
MAX_DATE=dt.date(2021,9,30)
ALPHABET='-ACGUN'
SPECS={
    'template_index': ('<i4','L'), 'mapped_mask': ('?','L'), 'template_aatype': ('u1','L'),
    'coords': ('<f4','L43'), 'atom_mask': ('?','L4'),
    'frame_origin': ('<f4','L3'), 'frame_axes': ('<f4','L33'),
    'frame_mask': ('?','L'), 'frame_source': ('u1','L'),
    **{k:('<f4','L') for k in ('cos_conf','map_support','align_conf')},
    **{k:('<f4','') for k in ('seq_id','coverage','align_coverage','t3_score')},
}

def check(ok,msg):
    if not ok:
        raise ValueError(msg)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def key_of(pdb,raw):
    return pdb.lower()+'_'+sha(raw.encode('ascii'))

def canonical(seq):
    check(isinstance(seq,str) and re.fullmatch('[ACGUTNX]+',seq.upper()),'bad RNA key')
    return seq.upper().replace('T','U').replace('X','N')

def obj_pairs(rows):
    out={}
    for k,v in rows:
        check(k not in out,'duplicate JSON field '+k)
        out[k]=v
    return out

def parse(data):
    return json.loads(data,object_pairs_hook=obj_pairs,parse_constant=lambda _:check(False,'nonfinite JSON'))

def pinned(root,name,pin,max_bytes=134217728):
    check(isinstance(name,str) and name and not Path(name).is_absolute() and
          '..' not in Path(name).parts and '\\' not in name,'invalid relative path')
    p=root/name
    check(p.resolve()==p and p.is_relative_to(root),'path escape/symlink')
    check(isinstance(pin,str) and re.fullmatch('[0-9a-f]{64}',pin),'missing or invalid SHA')
    if not p.is_file():
        raise FileNotFoundError(f'unexpected_missing {name}')
    check(p.stat().st_size<=max_bytes,'oversize file')
    data=p.read_bytes()
    check(sha(data)==pin,'SHA mismatch '+name)
    return data

def cutoff(day):
    return min(MAX_DATE,dt.date.fromisoformat(day)-dt.timedelta(days=60)).isoformat()

def index_digest(cols,idx):
    a=np.asarray([cols,idx],dtype=np.int64).T.copy()
    return sha(str(a.dtype).encode()+str(a.shape).encode()+a.tobytes())

def compact_npz(data,k,length):
    """Check header, shape and bounded payload before numpy allocates."""
    check(type(k)is int and 0<=k<=12 and type(length)is int and 0<length<=4096,'bad K or L')
    result={}
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        names=z.namelist()
        check(len(names)==len(SPECS) and set(names)=={n+'.npy' for n in SPECS},'bad archive fields')
        for key,(kind,dims) in SPECS.items():
            shape=(k,)+tuple(length if d=='L' else int(d) for d in dims)
            dtype=np.dtype(kind)
            size=math.prod(shape)*dtype.itemsize
            info=z.getinfo(key+'.npy')
            check(size<info.file_size<=size+4096,'invalid NPZ payload size '+key)
            data=io.BytesIO(z.read(info))
            ver=np.lib.format.read_magic(data)
            check(ver in ((1,0),(2,0)),'NPY version')
            read=(np.lib.format.read_array_header_1_0 if ver==(1,0) else np.lib.format.read_array_header_2_0)
            real_shape,fortran,actual=read(data)
            check(real_shape==shape and actual==dtype and not fortran and
                  data.tell()+size==info.file_size,'shape/dtype/layout '+key)
            a=np.frombuffer(data.read(),dtype=dtype).reshape(shape)
            if dtype.kind=='b':
                check(np.all(a.view('u1')<=1),'noncanonical boolean '+key)
            check(np.isfinite(a).all(),'nonfinite '+key)
            result[key]=a
    return result

def frame_from_points(origin,ref,c1,valid):
    """Rows follow ref then C1-prime. Never multiply a nonfinite coordinate by zero."""
    ok=np.asarray(valid,dtype=bool).copy()
    for t in (origin,ref,c1):
        ok &= np.isfinite(t).all(-1)
    o,x,y=[np.where(ok[...,None],t,0.).astype(np.float64) for t in (origin,ref,c1)]
    def norm(x):
        d=np.linalg.norm(x,axis=-1)
        return x/np.maximum(d[...,None],1e-6),d>1e-6
    e1,b=norm(x-o)
    v=y-o
    e2,c=norm(v-(v*e1).sum(-1,keepdims=True)*e1)
    e3,d=norm(np.cross(e1,e2))
    ok &= b&c&d
    axes=np.stack([e1,e2,e3],-2)
    return np.where(ok[...,None,None],axes,0.).astype('f4'),ok


def _date_sources(s,latest):
    check(isinstance(s,dict) and s,'missing date sources')
    days=[dt.date.fromisoformat(d) for d in s.values() if d is not None]
    check(days,'no verified date')
    return (max(days) if latest else min(days)).isoformat()

def validate_hits(q,a,deny):
    """Check every row, including hidden tiers and rows outside the draw."""
    L=q['L']
    valid=a['mapped_mask']
    am=a['atom_mask']
    xyz=a['coords']
    ix=a['template_index']
    aa=a['template_aatype']
    frame=a['frame_mask']
    src=a['frame_source']
    check((ix>=-1).all() and np.array_equal(ix>=0,valid),'mapped mask/index')
    check((aa<=5).all() and np.array_equal(aa!=0,valid),'gap or local6')
    check(not am[~valid].any() and not xyz[~am].any(),'imputed coordinates')
    check(not am[...,3][aa==5].any(),'unknown glycosidic anchor')
    for k in ('cos_conf','map_support','align_conf'):
        check(np.all((a[k]>=0)&(a[k]<=1)),'confidence bounds '+k)
    check(not a['cos_conf'][~valid].any(),'cos_conf gap')
    active=valid & am[...,2] & (aa!=5) & (np.array(list(q['seq']))!='N')[None]
    expected=np.where(active,a['cos_conf']*a['map_support'],0.)
    check(np.allclose(expected,a['align_conf'],rtol=1e-6,atol=1e-7) and
          not np.any(a['align_conf'][~active]),'alignment confidence')
    O=a['frame_origin']
    E=a['frame_axes']
    check((src<=3).all() and np.array_equal(src>0,frame),'frame source')
    check(not np.any(frame&~(am[...,1]&am[...,2])) and
          np.array_equal(src==1,frame&am[...,0]),'missing frame atoms')
    check(not E[~frame].any() and not O[~frame].any() and
          np.allclose(O[frame],xyz[...,1,:][frame],atol=1e-5,rtol=0),'frame origin')
    ef=E[frame]
    check(np.allclose(ef@ef.transpose(0,2,1),np.eye(3),atol=2e-4,rtol=0) and
          np.all(np.linalg.det(ef)>0.999),'non-orthogonal/left-handed frame')
    axes,ok=frame_from_points(xyz[...,1,:],xyz[...,0,:],xyz[...,2,:],am[...,:3].all(-1))
    check(np.array_equal(ok,src==1) and np.allclose(E[ok],axes[ok],atol=2e-4,rtol=0),'wrong P frame convention')
    seen=set()
    tier_counts={'std_le95':0,'high_id':0}
    seq_hashes=set()
    for i,h in enumerate(q['hits']):
        p=h['pdb']
        check(re.fullmatch('[0-9a-z]{4}',p) and p not in deny and p!=q['target_pdb'] and p not in seen,'forbidden/self/duplicate PDB')
        seen.add(p)
        check(all(str(h[k]).strip() for k in ('auth_chain','label_chain','entity_id')),'chain id')
        check(h['row']==i and h['rank']==i+1 and h['tier_rank']==tier_counts[h['tier']]+1,'row/rank')
        check(sha(ix[i].tobytes())==h['mapping_digest'],'mapping digest')
        check(re.fullmatch('[0-9a-f]{64}',h['source_digest']),'missing template digest')
        check(_date_sources(h['tpl_date_sources'],True)==h['release_date']<=q['query_cutoff'],'inadmissible date')
        check(h['tpl_date_sources'].get('pool_meta') is not None,'no primary date')
        j=ix[i,valid[i]]
        check(len(j)>0 and np.all(j[1:]>j[:-1]) and int(j[-1])<h['tpl_len'] and
              L<=2*h['tpl_len'] and h['tpl_len']<=2*L,'template index/length')
        chars=np.array([ALPHABET.index(c) for c in q['seq']])
        nm=int(((aa[i]==chars)&(aa[i]!=5)&valid[i]).sum())
        nd=int(am[i,:,2].sum())
        check((h['n_aligned'],h['n_match'],h['n_direct'])==(len(j),nm,nd),'hit counts')
        for name,val in [('seq_id',nm/len(j)),('align_coverage',len(j)/L),('coverage',nd/L),('t3_score',h['t3_score'])]:
            check(math.isfinite(val) and math.isclose(h[name],val,abs_tol=1e-6) and
                  np.isclose(a[name][i],val,rtol=1e-6,atol=1e-6),'hit '+name)
        tsh=h['tpl_seq_sha256']
        check(re.fullmatch('[0-9a-f]{64}',tsh),'bad template sequence digest')
        std=20*nm<=19*len(j) and tsh!=q['seq_sha256']
        tier='std_le95' if std else 'high_id'
        check(h['tier']==tier,'tier leakage')
        check((tier,tsh) not in seq_hashes,'duplicate sequence')
        seq_hashes.add((tier,tsh))
        tier_counts[tier]+=1
    check([r['tier']for r in q['hits']]==['std_le95']*tier_counts['std_le95']+['high_id']*tier_counts['high_id'],'wrong tier order')
    for tag,limit in [('std_le95',8),('high_id',4)]:
        scores=[h['t3_score'] for h in q['hits'] if h['tier']==tag]
        check(scores==sorted(scores,reverse=True),'nonmonotone rank score')
        ranks=[h['rank'] for h in q['hits'] if h['tier']==tag]
        check(tier_counts[tag]<=limit and sorted(set(ranks))==ranks,'tier rank/count')

class RNATemplateIndex:
    """Externally pinned manifest, on-demand per-key validation. No blind default hits."""
    def __init__(self,root,manifest_sha256,*,deny_sha256="e5df74355c14abf7275c4dcec8f923de8f33cac6bf851135e6049cea49eb6568"):
        self.root=Path(root).resolve()
        self.sha256=manifest_sha256
        doc=parse(pinned(self.root,'m2_manifest.json',manifest_sha256))
        check(all(doc.get(k)==v for k,v in VERSION.items()),'M2 version mismatch')
        self.doc=doc
        check(isinstance(doc['entries'],list),'entry list')
        self.entries=obj_pairs([(e['key'],e) for e in doc['entries']])
        self.deny=set(parse(pinned(self.root,'meta/deny.json',deny_sha256))['GLOBAL_RNA_DENY'])
        self.samples={}
        for b in doc['samples']:
            key=(b['split'],b['tag_or_pdb'])
            check(key not in self.samples and len(b['copies'])>0,'duplicate/empty sample')
            check(len({c['copy_id']for c in b['copies']})==len(b['copies']),'duplicate copy')
            self.samples[key]=b
        self._checked={}

    def sample(self,split,tag,pdb):
        row=self.samples[split,tag]
        check(row['target_pdb']==pdb,'split/PDB mismatch')
        return row

    def load(self,pdb,raw,query_date):
        k=key_of(pdb,raw)
        if k not in self.entries:
            raise KeyError('unexpected_missing '+k)
        q=self.entries[k]
        seq=canonical(raw)
        check(q['target_pdb']==pdb and q['raw_seq']==raw and q['raw_seq_sha256']==k[5:] and
              q['seq_sha256']==sha(seq.encode('ascii')) and q['seq']==seq and q['L']==len(raw),'sequence binding')
        check(q['query_date']==_date_sources(q['query_date_sources'],False) and
              dt.date.fromisoformat(q['query_date'])<=dt.date.fromisoformat(query_date) and cutoff(q['query_date'])==q['query_cutoff'],'cutoff mismatch')
        if k in self._checked:
            return q,self._checked[k]
        n=q['K']
        check(type(n)is int and n==len(q['hits']) and 0<=n<=12,'candidate count')
        check(q['schema_version']==VERSION['schema_version'] and q['query_seq']==seq,'bad record version/query')
        check(q['status']==('mapped' if n else 'explicit_unmapped'),'candidate status')
        check(re.fullmatch('[0-9a-f]{64}',q['ledger_sha256']) and q['eligibility_ledger'],'ledger reference')
        if not self.doc.get('fixture_only'):
            ledger=parse(pinned(self.root,q['eligibility_ledger'],q['ledger_sha256'],16777216))
            check(ledger['key']==k and ledger['query_cutoff']==q['query_cutoff'] and
                  ledger['top']==[h['pool_row'] for h in q['hits']] and
                  ledger['lock_sha256']==self.doc['refit_lock_sha256'] and
                  ledger['evidence_sha256']==q['evidence_sha256'] and ledger['evidence_relpath']==q['evidence_relpath'],
                  'eligibility ledger binding')
            pinned(self.root,q['evidence_relpath'],q['evidence_sha256'],16777216)
        data=pinned(self.root,q['npz_relpath'],q['npz_sha256'],16777216)
        if 'size' in q:
            check(q['size']==len(data),'NPZ size mismatch')
        a=compact_npz(data,n,len(raw))
        if n:
            validate_hits(q,a,self.deny)
            for v in a.values():
                v.setflags(write=False)
        else:
            a=None
        self._checked[k]=a
        return q,a


@dataclass(frozen=True)
class TemplatePolicy:
    training: bool=False
    include_high: bool=False
    keep: int=4
    drop: float=.45
    occlusion: float=.15
    def __post_init__(self):
        check(not(self.training and self.include_high),'high_id forbidden in training')
        check(1<=self.keep<=4 and 0<=self.drop<=1 and 0<=self.occlusion<=1,'bad policy')

def _rng(seed,*scope):
    check(seed is not None,'missing draw key')
    data=json.dumps([seed,*scope],separators=(',',':')).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(data).digest()[:16],'little'))

def dropout_modes(seed,deep=True,*,p_msa=.35,p_template=.45):
    return ('A1' if _rng(seed,'msa').random()<(p_msa if deep else .5) else 'M',
            bool(_rng(seed,'tpl').random()<p_template))

def choose_rows(q,policy,seed):
    hits=[h for h in q['hits'] if policy.include_high or h['tier']=='std_le95']
    if not hits:
        return [],np.zeros(q['L'],bool)
    if policy.training:
        gen=_rng(seed,q['key'],'slots')
        n=gen.integers(1,min(policy.keep,len(hits))+1)
        ids=sorted(gen.choice(len(hits),size=n,replace=False).tolist())
        mask=_rng(seed,q['key'],'occlude').random(q['L'])<policy.occlusion
    else:
        # Deterministic sensitivity arm includes high-id rows even when there are >=4 standard hits.
        if policy.include_high:
            hits=sorted(hits,key=lambda h:(-h['t3_score'],h['tier'],h['rank'],h['row']))
        ids=range(min(policy.keep,len(hits)))
        mask=np.zeros(q['L'],bool)
    return [hits[i]['row']for i in ids],mask

def validate_positions(ifd,chains,registered):
    from omniv21_modules import extract_rna_token_mask
    N=len(ifd['asym_id'])
    mask=extract_rna_token_mask(ifd,N)
    check(mask.device.type=='cpu' and ifd['asym_id'].shape==ifd['residue_index'].shape==(N,),'CPU token layout')
    rt=ifd['restype']
    check(rt.shape==(N,32) and torch.isfinite(rt).all(),'restype layout')
    idx={r['copy_id']:r for r in registered}
    check(len(idx)==len(registered)==len(chains),'copy count')
    covered=torch.zeros(N,dtype=torch.bool)
    seen=set()
    records=[]
    for pos,s in enumerate(chains):
        raw=s['raw_seq']
        seq=canonical(raw)
        c=idx.pop(s['copy_id'])
        cols=s['token_cols']
        res=s['res_idx']
        aid=s['aid']
        check(c['raw_seq']==raw and c['length']==len(seq) and c['raw_seq_sha256']==sha(raw.encode('ascii')) and
              c['seq_sha256']==sha(seq.encode('ascii')) and c.get('copy_ordinal',pos)==pos,'copy identity/order')
        check(aid not in seen and len(cols)==len(res)>0 and len(set(cols))==len(cols) and
              all(type(i)is int and 0<=i<N for i in cols) and
              all(type(i)is int for i in res) and set(res)==set(range(len(seq))),'non-bijective token registration')
        seen.add(aid)
        check(mask[cols].all() and not covered[cols].any() and
              (ifd['asym_id'][cols]==aid).all(),'chain overlap/asym')
        covered[cols]=True
        delta=ifd['residue_index'][cols].long()-torch.tensor(res)
        check(bool((delta==0).all() or (delta==1).all()),'residue offset')
        if 'index_sha256' in c:
            for field in ('index_sha256','aid','entity_id','token_cols','res_idx','center_atom_names'):
                check(s[field]==c[field],'RNP '+field)
            check(index_digest(cols,res)==c['index_sha256'] and len(s['center_atom_names'])==len(cols),'index SHA')
            by_res=[[]for _ in seq]
            for t,i,name in zip(cols,res,s['center_atom_names']):
                if name=="C1'":
                    by_res[i].append(t)
            reps=[a[0] if len(a)==1 else -1 for a in by_res]
            check(reps==c['representative_token_cols'],'C1 representative')
        else:
            check((not records or cols[0]>records[-1][0]['token_cols'][-1]) and cols==sorted(cols) and res==list(range(len(seq))) and c['chain_index']==pos and
                  cols==torch.where(ifd['asym_id']==aid)[0].tolist(),'pure registration')
            reps=list(cols)
        for i,t in enumerate(reps):
            if t>=0 and seq[i]!='N' and res.count(i)==1:
                check(rt[t].sum()==1 and rt[t,LOCAL6[ALPHABET.index(seq[i])]]==1,'query restype mismatch')
        records.append((s,c,reps))
    check(torch.equal(covered,mask) and not idx,'missing RNA columns')
    return records,mask

def assemble_rna_template_for_ifd(base_ifd,chain_specs,index,*,target_pdb,split,query_date,
                                  policy=TemplatePolicy(),draw=None,tag=None):
    """Return a fresh CPU dict and telemetry. Old keys are retained by reference."""
    check(not any(k.startswith('rna_tpl_') for k in base_ifd),'stale template namespace')
    check(not policy.training or split.endswith('_Train'),'training split required')
    sample=index.sample(split,tag or target_pdb,target_pdb)
    records,rna=validate_positions(base_ifd,chain_specs,sample['copies'])
    selected=[]
    for spec,cp,reps in records:
        raw=spec['raw_seq']
        check(cp['key']==key_of(target_pdb,raw),'copy foreign key')
        q,arr=index.load(target_pdb,raw,query_date)
        check(q['key']==cp['key'],'wrong retrieval key')
        rows,occ=choose_rows(q,policy,draw)
        selected.append((q,arr,rows,occ,reps,spec))
    drop=policy.training and dropout_modes(draw,p_template=policy.drop)[1]
    K=0 if drop else max((len(t[2]) for t in selected),default=0)
    N=len(rna)
    data={}
    for k,tail,dtype,fill in [
            ('aatype',(),torch.long,31),('anchor',(3,),torch.float32,0),
            ('origin',(3,),torch.float32,0),('axes',(3,3),torch.float32,0),
            ('anchor_mask',(),torch.bool,False),('frame_mask',(),torch.bool,False),
            ('align_conf',(),torch.float32,0),('seq_id',(),torch.float32,0),
            ('coverage',(),torch.float32,0),('chain_slot',(),torch.long,-1)]:
        data[k]=torch.full((K,N)+tail,fill,dtype=dtype)
    telemetry=[]
    blocks=[]
    for ci,(q,a,rows,occ,reps,spec) in enumerate(selected):
        status=('explicit_unmapped' if a is None else 'filtered_empty' if not rows else
                'dropped' if drop else 'masked_empty')
        info=dict(key=q['key'],aid=spec['aid'],status=status,eligible_rows=rows,used_rows=[],
                  mask_sha=sha(occ.tobytes()),effective_counts=[],n_hidden=int(occ.sum()))
        telemetry.append(info)
        if not rows or drop:
            continue
        slots=[]
        for slot,j in enumerate(rows):
            valid=(a['align_conf'][j]>0)&(~occ)&(np.asarray(reps)>=0)
            pos=np.flatnonzero(valid)
            if len(pos)<2:
                continue
            col=np.asarray(reps)[pos].tolist()
            slots.append(slot)
            info['status']='mapped'
            info['used_rows'].append(j)
            info['effective_counts'].append(len(col))
            data['chain_slot'][slot,col]=ci
            data['aatype'][slot,col]=torch.tensor(LOCAL6)[a['template_aatype'][j,pos].astype('i8')]
            data['anchor_mask'][slot,col]=True
            data['anchor'][slot,col]=torch.tensor(a['coords'][j,pos,2])
            for key,src in [('origin','frame_origin'),('axes','frame_axes'),('frame_mask','frame_mask'),('align_conf','align_conf')]:
                data[key][slot,col]=torch.tensor(a[src][j,pos])
            for key in ('seq_id','coverage'):
                data[key][slot,col]=float(a[key][j])
        if slots:
            blocks.append(dict(chain=ci,aid=spec['aid'],cols=torch.tensor(reps),slots=slots))
    out=dict(base_ifd)
    out.update({'rna_tpl_'+k:(v if blocks else v[:0]) for k,v in data.items()})
    out.update(rna_tpl_blocks=blocks,rna_tpl_has=bool(blocks),rna_tpl_token_mask=rna)
    return out,dict(manifest=index.sha256,target=target_pdb,split=split,has=bool(blocks),
                    dropped=bool(drop),draw=draw,chains=telemetry)


def features111(ifd,slot,block):
    """Return the original chain grid, never connecting two biological copies."""
    cols=block['cols']
    take=cols.clamp_min(0)
    def get(k):
        return ifd['rna_tpl_'+k][slot,take]
    with torch.autocast(device_type=cols.device.type,enabled=False):
        conf=get('align_conf').float()
        c=get('anchor').float()
        o=get('origin').float()
        e=get('axes').float()
        sid=get('seq_id').float()
        cov=get('coverage').float()
        ok=((cols>=0)&get('anchor_mask')&(get('chain_slot')==block['chain'])&
            (ifd['asym_id'][take]==block['aid'])&ifd['rna_tpl_token_mask'][take]&
            (conf>0)&torch.isfinite(conf)&torch.isfinite(c).all(-1)&
            torch.isfinite(sid)&torch.isfinite(cov))
        good=ok & get('frame_mask') & torch.isfinite(o).all(-1) & torch.isfinite(e).all((-1,-2))
        c=torch.where(ok[:,None],c,0.)
        o=torch.where(good[:,None],o,0.)
        e=torch.where(good[:,None,None],e,0.)
        conf=torch.where(ok,conf,0.)
        d=ok[:,None]&ok[None,:]
        sq=(c[:,None]-c[None,:]).square().sum(-1)
        breaks=torch.linspace(3.25,50.75,39,device=c.device,dtype=torch.float32).square()
        upper=torch.cat([breaks[1:],breaks.new_tensor([1e16])])
        bins=(sq[...,None]>breaks)&(sq[...,None]<=upper)
        rel=c[None]-o[:,None]
        uv=torch.einsum('iab,ijb->ija',e,rel)
        length=torch.linalg.vector_norm(uv,dim=-1)
        u=d&good[:,None]&(length>1e-6)&torch.isfinite(length)
        uv=torch.where(u[...,None],uv/length.clamp_min(1e-6)[...,None],0.)
        aa=F.one_hot(torch.where(ok,get('aatype'),31),num_classes=32).float()
        m=len(take)
        id2=sid[:,None].expand(m,m)
        cov2=cov[:,None].expand(m,m)
        feat=torch.cat([bins.float(),d.unsqueeze(-1).float(),
                        aa[None].expand(m,-1,-1),aa[:,None].expand(-1,m,-1),uv,
                        u.float()[...,None],(conf[:,None]*conf[None,:])[...,None],
                        id2[...,None],cov2[...,None]],dim=-1)
        return torch.where(d[...,None],feat,0.),d

class _ConvPair(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm=nn.LayerNorm(64)
        self.depth=nn.Conv2d(64,64,3,padding=1,groups=64,bias=False)
        self.point=nn.Conv2d(64,64,1,bias=False)

    def forward(self,value,mask):
        x=torch.where(mask[...,None],self.norm(value),0.)
        y=self.point(F.silu(self.depth(x.permute(2,0,1).unsqueeze(0))))
        return torch.where(mask[...,None],value+y[0].permute(1,2,0),0.)

class RNATemplateBridge(nn.Module):
    """Do not store a reference to the host, including in a nested module."""
    def __init__(self,template_embedder,mode='tri_wrapper',seed=20261225):
        super().__init__()
        check(mode in ('tri_wrapper','pair_conv'),'invalid mode')
        self.mode=mode
        self.calls=0
        t=template_embedder
        check(t.n_blocks==len(t.pairformer_stack.blocks)==2 and
              t.linear_no_bias_a.weight.shape==(64,108) and t.linear_no_bias_z.weight.shape==(64,256),'base shape')
        check(not t.training and not any(p.requires_grad for p in t.parameters()),'template base must be frozen')
        # Preserve the host's random state even for the convolution control.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            self.linear_a_rna=nn.Linear(111,64,bias=False)
            self.gate=nn.Linear(3,1,bias=True)
            self.W0=nn.Linear(64,256,bias=False)
            self.convs=nn.ModuleList([_ConvPair(),_ConvPair()] if mode=='pair_conv' else [])
        with torch.no_grad():
            self.linear_a_rna.weight.zero_()
            self.linear_a_rna.weight[:,:108].copy_(t.linear_no_bias_a.weight)
            self.W0.weight.zero_()
            self.gate.weight.zero_()
            self.gate.bias.zero_()

    def _encode(self,t,condition,features,d):
        if self.mode=='pair_conv':
            v=torch.where(d[...,None],condition+self.linear_a_rna(features),0.)
            for layer in self.convs:
                v=layer(v,d)
            return torch.where(d[...,None],t.layernorm_v(v),0.)
        idx=torch.where(d.diagonal())[0]
        ij=idx[:,None],idx[None,:]
        v=condition[ij]+self.linear_a_rna(features[ij])
        _,v=t.pairformer_stack(s=None,z=v,pair_mask=d[ij].to(v.dtype),
                                triangle_multiplicative='torch',triangle_attention='torch',
                                inplace_safe=False,chunk_size=None)
        return v.new_zeros((*d.shape,64)).index_put(ij,t.layernorm_v(v))

    def forward(self,t,ifd,z_pre,z_post,*,n_cycle,depth_feat,telemetry=None):
        if not ifd.get('rna_tpl_has',False):
            return z_post
        self.calls+=1
        check(not t.training and not t.pairformer_stack.training,'template stack dropout enabled')
        check(n_cycle>0 and math.isfinite(depth_feat),'bridge gate inputs')
        out=z_post
        for block in ifd['rna_tpl_blocks']:
            cols=block['cols']
            take=cols.clamp_min(0)
            ix=take[:,None],take[None,:]
            condition=t.linear_no_bias_z(t.layernorm_z(z_pre[ix]))
            num=den=count=0.
            quality=[]
            for k in block['slots']:
                f,d=features111(ifd,k,block)
                if not bool(d.diagonal().sum()>=2):
                    continue
                v=self._encode(t,condition,f,d)
                with torch.autocast(device_type=z_post.device.type,enabled=False):
                    weight=f[...,108:109]
                    num=num+weight*v.float()
                    den=den+weight
                    count=count+d[...,None].float()
                    quality.append((f[...,109]*f[...,110])[d].mean())
            if not quality:
                continue
            with torch.autocast(device_type=z_post.device.type,enabled=False):
                gate_in=torch.stack([den.new_tensor(n_cycle/10.),torch.stack(quality).mean(),
                                     den.new_tensor(float(depth_feat))])
                g=2*torch.sigmoid(self.gate(gate_in))
                u=num/den.clamp_min(1e-6)
                residual=(den/count.clamp_min(1))*g*self.W0(F.silu(u))
                check(bool(torch.isfinite(residual).all()),'nonfinite RNA residual')
                rows,columns=torch.where(den[...,0]>0)
                dest=cols[rows],cols[columns]
                delta=residual[rows,columns].to(z_post.dtype)
                prev=z_post[dest]
                new=torch.where(den[rows,columns]>0,prev+delta,prev)
                out=out.index_put(dest,new)
                if telemetry is not None:
                    telemetry.append(dict(chain=block['chain'],k=len(quality),rms=float(delta.detach().float().square().mean().sqrt()),
                                          gate=float(g.detach()),pairs=len(rows),activity=float(u.detach().norm())))
        return out


def tensor_hash(t):
    v=t.detach().cpu().contiguous()
    return sha(str((v.dtype,tuple(v.shape))).encode()+v.reshape(-1).view(torch.uint8).numpy().tobytes())

def omniv2_msa_tpl_pairformer_forward(v2,ifd,adapter,ctx,*,bridge,n_cycle,train_grad=False,
                                     use_bf16_trunk=False,lora=None,rna_tok_mask=None,
                                     depth_feat=0.,msa_tape=None,telemetry=None,checkpoint=True):
    """Common M1a/M1b path. Caller owns lora.active from before forward through backward."""
    from protenix.model.utils import checkpoint_blocks
    check(n_cycle>=1 and not v2.training,'frozen host and positive cycles required')
    if lora is not None:
        check(lora._mask is not None and torch.equal(lora._mask,rna_tok_mask),'LoRA context missing/mismatched')
    if ifd.get('rna_tpl_has',False):
        check(bridge is not None and torch.equal(rna_tok_mask,ifd['rna_tpl_token_mask']),'bridge or RNA mask missing')
    if msa_tape is not None:
        check(msa_tape.n_cycle==n_cycle and msa_tape.S==len(ifd['msa']),'MSA tape mismatch')
    kw=dict(triangle_multiplicative='torch',triangle_attention='torch',inplace_safe=False,chunk_size=None)
    def amp():
        return torch.autocast(device_type=ifd['asym_id'].device.type,dtype=torch.bfloat16,enabled=use_bf16_trunk)
    with torch.no_grad(),amp():
        inputs=v2.input_embedder(ifd,inplace_safe=False,chunk_size=None)
        si=v2.linear_no_bias_sinit(inputs)
        zi=v2.linear_no_bias_zinit1(si)[...,None,:]+v2.linear_no_bias_zinit2(si)[...,None,:,:]
        zi=zi+v2.relative_position_encoding(ifd['relp'])
        zi=zi+v2.linear_no_bias_token_bond(ifd['token_bonds'].unsqueeze(-1))
    s,z=torch.zeros_like(si),torch.zeros_like(zi)
    trace=telemetry
    if trace is not None:
        trace.update(s_inputs=tensor_hash(inputs),cycles=[],sampled_msa=[])
    for c in range(n_cycle):
        grad=bool(train_grad and c==n_cycle-1)
        with torch.set_grad_enabled(grad),amp():
            pre=zi+v2.linear_no_bias_z_cycle(v2.layernorm_z_cycle(z))
            if v2.template_embedder.n_blocks>0:
                pre=pre+v2.template_embedder(ifd,pre,**kw)
            draws=trace['sampled_msa'] if trace is not None else None
            with (msa_tape.intercept_cycle(c,sampled_hashes_out=draws) if msa_tape is not None else nullcontext()):
                post=v2.msa_module(ifd,pre,inputs,pair_mask=None,**kw)
            z=post
            log=[] if trace is not None else None
            if ifd.get('rna_tpl_has',False):
                z=bridge(v2.template_embedder,ifd,pre,post,n_cycle=n_cycle,depth_feat=depth_feat,telemetry=log)
            if trace is not None:
                m=rna_tok_mask[:,None]&rna_tok_mask[None,:]
                m=m&(ifd['asym_id'][:,None]==ifd['asym_id'][None,:])
                if 'rna_tpl_anchor_mask' in ifd:
                    a=ifd['rna_tpl_anchor_mask']
                    m=m&(a[:,:,None]&a[:,None,:]).any(0)
                else:
                    m=torch.zeros_like(m)
                check(tensor_hash(z[~m])==tensor_hash(post[~m]),'direct spill outside RNA mask')
                trace['cycles'].append(dict(pre=tensor_hash(pre),post=tensor_hash(post),after=tensor_hash(z),
                                            grad=bool(z.requires_grad),outside_exact=True,bridge=log))
            s=si+v2.linear_no_bias_s(v2.layernorm_s(s))
            delta={}
            if ctx.get('h_rfm') is not None:
                scale=adapter.cycle_scales(c,n_cycle,float(ctx.get('has_inter',0.)),z.device,depth_feat=depth_feat)
                delta=adapter.precompute_block_deltas(ctx)
            blocks=v2.pairformer_stack._prep_blocks(pair_mask=None,**kw)
            check(len(blocks)==48,'unexpected backbone depth')
            for g in range(12):
                first=g*4
                if first in delta:
                    z=z+scale[g].to(z.dtype)*delta[first].to(z.dtype)
                s,z=checkpoint_blocks(blocks[first:first+4],args=(s,z),
                                      blocks_per_ckpt=2 if grad and checkpoint else None)
    return inputs.float(),s.float(),z.float()

