"""Input bindings for Stage1C and the frozen M1b assembly. No changes to shared source."""
from __future__ import annotations
import gzip, hashlib, json, os, pickle, tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT=Path(os.environ.get("M2_PROJECT","/inspire/ssd/project/sais-bio/public/xiangwenkai_zh"))
WORK=ROOT/'work_protenix_v2_rna_20261224'
FROZEN=Path(os.getenv("F189",ROOT/'group_sync_20261218/work_codex2/m1b_frozen_manifest_189'))
CORPUS=WORK/'stage1a_cache/STAGE1C_XRAY_CORPUS.json'
CORPUS_SHA='63d07309b625def2ee6c3168a1a76b706db520ee4974ddb63ebf0fbfbb9fe618'
FROZEN_SHA='34b1dc517187c6c8838fd25a2c52cb7047b0d2544626d09f9e24d9103cd4ae3d'

def require(ok,why):
    if not ok:
        raise ValueError(why)

def digest(data):
    return hashlib.sha256(data).hexdigest()

def verified_bytes(path,pin):
    data=Path(path).read_bytes()
    require(pin and digest(data)==pin,f"input SHA mismatch: {path}")
    return data

def pure_record(pdb,split):
    require(split in ('Stage1C_Train','Stage1C_Dev36'),'not a Stage1C split')
    part='train' if split.endswith('Train') else 'dev'
    rec,=[r for r in json.loads(verified_bytes(CORPUS,CORPUS_SHA))[part] if r['pdb']==pdb]
    from stage1a_train_refiner import load_bundles
    b,=load_bundles([rec['pdb']])
    for k in ('pdb','seqs','chain_lengths','L'):
        require(b[k]==rec[k],f'corpus mismatch {k}')
    return dict(b,split=split,release_date=rec['release_date'])

def pure_chains(ifd,seqs):
    runs=torch.unique_consecutive(ifd['asym_id']).tolist()
    require(len(set(runs))==len(runs)==len(seqs),'asym runs')
    pos=0
    out=[]
    for i,(s,aid) in enumerate(zip(seqs,runs)):
        col=list(range(pos,pos+len(s)))
        out.append(dict(aid=aid,copy_id=i,raw_seq=s,token_cols=col,res_idx=list(range(len(s)))))
        pos+=len(s)
    require(pos==ifd['asym_id'].numel(),'sequence length mismatch')
    return out

def frozen_record(pdb,split,scratch,*,labels=False):
    """Full, uncropped, registered RNP only. Keep ground truth separate from model inputs."""
    require(split in ('M1b_RNP_Dev','M1b_RNP_Train'),'not an M1b split')
    import frozen189
    require(Path(frozen189.__file__).resolve()==(FROZEN/'frozen189.py').resolve(),'wrong frozen loader')
    verified_bytes(frozen189.__file__,FROZEN_SHA)
    from protenix.data.core.featurizer import Featurizer
    from protenix.data.utils import data_type_transform,make_dummy_feature
    from protenix.utils.torch_utils import dict_to_tensor
    f=frozen189.FrozenRNP(split.split('_')[-1],directory=FROZEN)
    row=f.metadata(pdb)
    a=pickle.loads(gzip.decompress(frozen189.verified(row['bioassembly_path'],row['bioassembly_sha256'])))
    a.pop('msa_features',None)
    a.pop('template_features',None)
    tok=a['token_array']
    atoms=a['atom_array']
    centers=np.asarray(tok.get_annotation('centre_atom_index'))
    c=atoms[centers]
    require(len(c)==row['total_tokens'],'RNP token count')
    byentity=defaultdict(list)
    specs=[]
    for aid in dict.fromkeys(c.asym_id_int.tolist()):
        col=np.flatnonzero(c.asym_id_int==aid)
        seg=c[col]
        eid,=set(seg.label_entity_id.tolist())
        byentity[eid].append(aid)
        if a['entity_poly_type'].get(eid)!='polyribonucleotide':
            continue
        rec,=[v for v in row['chains'] if v['kind']=='rna' and v['aid']==aid]
        seq=a['sequences'][eid]
        ix=seg.res_id.astype(int)-1
        require(rec['identity']==digest(seq.encode('ascii')) and eid==rec['entity_id'],'RNA entity')
        require(frozen189.feature_digest(np.column_stack([col,ix]))==rec['index_sha256'],'RNA position digest')
        require(len(seq)==rec['length'] and np.all(seg.is_rna==1),'RNA identity')
        specs.append(dict(raw_seq=seq,aid=aid,entity_id=eid,copy_id=aid,token_cols=col.tolist(),
                          res_idx=ix.tolist(),index_sha256=rec['index_sha256'],center_atom_names=seg.atom_name.tolist()))
    require(len(specs)==row['n_rna_chains'],'RNP chains')
    with tempfile.TemporaryDirectory(dir=scratch,prefix='rnp_') as td:
        joint=f.inputs(pdb,a,byentity,td)
    ft=Featurizer(tok,atoms,ref_pos_augment=False)
    ifd=ft.get_all_input_features()
    require(not set(joint).intersection(ifd),'joint inputs collide')
    ifd.update(dict_to_tensor(joint))
    ifd=data_type_transform(make_dummy_feature(features_dict=ifd,dummy_feats=[]))
    require(torch.equal(ifd['asym_id'],torch.as_tensor(c.asym_id_int.astype(np.int64))),'asym changed')
    require({'template_aatype','template_distogram','msa'}<=ifd.keys(),'incomplete joint features')
    out=dict(pdb=pdb,split=split,L=len(c),chains=specs,ifd=ifd,release_date=row['release_date'],
             rna_depth=max([v['actual_nonquery'] for v in row['chains'] if v['kind']=='rna'],default=0),
             assembly_sha=row['bioassembly_sha256'],trace_sha=row['trace_sha256'])
    if labels:
        out.update(gt_coords=torch.as_tensor(atoms.coord.copy()).float(),
                   gt_atom_mask=torch.as_tensor(atoms.is_resolved.copy()).float(),
                   c1_mask=torch.tensor((atoms.atom_name=="C1'") & (atoms.is_rna==1)))
    return out

def ready_rnp_ifd(v2,record,device):
    from stage1a_train_refiner import move_dict_to_device
    from protenix.model.protenix import update_input_feature_dict
    with torch.no_grad():
        x=move_dict_to_device(record['ifd'],device)
        return update_input_feature_dict(v2.relative_position_encoding.generate_relp(x))

if __name__=='__main__':
    import sys
    torch.set_num_threads(1)
    for q in sys.argv[1:]:
        r=frozen_record(q,'M1b_RNP_Dev',os.environ['TMPDIR'],labels=False)
        print(q,r['L'],[(k,tuple(v.shape),str(v.dtype))for k,v in r['ifd'].items() if torch.is_tensor(v)])
        print(r['chains'][0]['raw_seq'],r['chains'][0]['aid'],r['ifd']['template_pseudo_beta_mask'].sum())


def isolated_rnp(pdb,split,scratch,*,labels=False):
    """Use the required M1b dataset root in a fresh interpreter, before importing v3."""
    import subprocess,sys
    env=dict(os.environ)
    env["PROTENIX_ROOT_DIR"]=json.loads((FROZEN/'config189.json').read_bytes())['root']
    with tempfile.TemporaryDirectory(dir=scratch,prefix='m2_joint_') as td:
        dest=Path(td)/'record.pt'
        env['TMPDIR']=td
        code="""import sys,torch
from m2_inputs import frozen_record
torch.set_num_threads(1)
p,s,tmp,dest,l=sys.argv[1:]
torch.save(frozen_record(p,s,tmp,labels=l=='1'),dest)"""
        subprocess.run([sys.executable,'-B','-c',code,pdb,split,td,str(dest),str(int(labels))],
                       check=True,env=env)
        return torch.load(dest,map_location='cpu',weights_only=False)

