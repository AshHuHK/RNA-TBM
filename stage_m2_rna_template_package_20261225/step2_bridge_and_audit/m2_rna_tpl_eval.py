"""M2 paired inference entry. All arm selection uses native confidence only, before scoring."""
from __future__ import annotations
import json, time, argparse, math, os, hashlib
from pathlib import Path
from collections import defaultdict
import torch
import numpy as np
import m2_host as mh
import m2_inputs as mi
from rna_template_bridge import (tensor_hash,omniv2_msa_tpl_pairformer_forward,TemplatePolicy,check)
from m0_rna_msa_eval import (MSADrawTape,DiffusionTape,sample_diffusion_taped,
        compute_geom_rerank_scores_v21,DEV30_EXCLUDE,trunk_forward_with_telemetry)
from rna_metrics_exact import best_perm_exact,kabsch_rmsd
from protenix.model import sample_confidence

def fingerprints(x,prefix=None):
    return {k:tensor_hash(v)for k,v in x.items()if torch.is_tensor(v) and
            (k.startswith(prefix) if prefix else not k.startswith('rna_tpl_'))}

@torch.no_grad()
def infer(h,b,prep,*,n_cycle=10,n_sample=5,n_step=200,base_seed=20261224,bf16=False,reference=False):
    v2,cfg,device=h.v2,h.cfg,h.device
    ifd=prep.x
    pdb,mode=b['pdb'],prep.base_mode
    n_atom=ifd['atom_to_token_idx'].numel()
    msa_tape=MSADrawTape(len(ifd['msa']),n_cycle,f"{pdb}|{mode}|s={base_seed}")
    diff_tape=DiffusionTape(n_sample,n_atom,n_step,f"{pdb}|s={base_seed}")
    old=fingerprints(ifd)
    tel={}
    begin=h.bridge.calls
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    if reference:
        check(not bf16 and not prep.trace,'original FP32 reference only')
        s_in,s_star,z_star,m=trunk_forward_with_telemetry(v2,ifd,msa_tape,n_cycle,
            adapter=h.adapter,adapter_ctx=prep.ctx,lora=h.lora,rna_tok_mask=prep.mask,depth_feat=prep.depth)
        tel['sampled_msa']=[c['sampled_msa_sha256'] for c in m['cycles']]
    else:
        with h.lora.active(prep.mask):
            s_in,s_star,z_star=omniv2_msa_tpl_pairformer_forward(v2,ifd,h.adapter,prep.ctx,
                bridge=h.bridge,n_cycle=n_cycle,train_grad=False,use_bf16_trunk=bf16,
                lora=h.lora,rna_tok_mask=prep.mask,depth_feat=prep.depth,msa_tape=msa_tape,telemetry=tel)
    expected=n_cycle if prep.trace.get('has',False) else 0
    check(h.bridge.calls-begin==expected,'template path call count')
    check(len(tel['sampled_msa'])==n_cycle,'missing MSA draw')
    with torch.autocast(device_type='cuda',enabled=False):
        disto_logits=v2.distogram_head(z_star)
        # Same cache, native taped sampling and confidence calls as M0, lines 1156-1183.
        pair_z = v2.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_star, False)
        p_lm, c_l = v2.diffusion_module.atom_attention_encoder.prepare_cache(
            ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
            ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
            atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
            pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
        )
        noise_schedule = v2.inference_noise_scheduler(N_step=n_step, device=device, dtype=torch.float32)
        coords_t = sample_diffusion_taped(
            v2, ifd, s_in, s_star, pair_z, p_lm, c_l, noise_schedule, diff_tape
        )
        contact_probs = sample_confidence.compute_contact_prob(
            distogram_logits=disto_logits, **sample_confidence.get_bin_params(cfg.loss.distogram)
        )
        plddt_l, pae_l, pde_l, res_l = v2.run_confidence_head(
            input_feature_dict=ifd, s_inputs=s_in, s_trunk=s_star, z_trunk=z_star,
            pair_mask=None, x_pred_coords=coords_t,
            triangle_multiplicative="torch", triangle_attention="torch",
            inplace_safe=False, chunk_size=None,
        )
        sc_list, _ = sample_confidence.compute_full_data_and_summary(
            configs=cfg, pae_logits=pae_l, plddt_logits=plddt_l, pde_logits=pde_l,
            contact_probs=contact_probs, token_asym_id=ifd["asym_id"],
            token_has_frame=ifd["has_frame"], atom_coordinate=coords_t,
            atom_to_token_idx=ifd["atom_to_token_idx"], atom_is_polymer=1 - ifd["is_ligand"],
            N_recycle=n_cycle, interested_atom_mask=None, return_full_data=False,
            mol_id=None, elements_one_hot=None,
        )

    outs=dict(s_inputs=s_in,s=s_star,z=z_star,distogram=disto_logits,coords=coords_t,plddt=plddt_l,
              pae=pae_l,pde=pde_l,resolved=res_l)
    check(all(bool(t.isfinite().all()) for t in outs.values()),'nonfinite output')
    check(fingerprints(ifd)==old,'legacy input changed')
    scores=[float(sc['ranking_score'])for sc in sc_list]
    check(len(scores)==n_sample and np.isfinite(scores).all(),'bad ranking')
    winner=max(range(n_sample),key=lambda i:(scores[i],-i))
    coords=coords_t.cpu().numpy()
    rec=dict(pdb=pdb,split=b['split'],length=b['L'],mode=mode,base_seed=base_seed,bf16=bf16,
             depth=len(ifd['msa']),cycles=n_cycle,ranking=scores,rank1=winner,trace=prep.trace,
             hashes={k:tensor_hash(t) for k,t in outs.items()},native_inputs=old,
             tpl_inputs=fingerprints(ifd,'rna_tpl_'),calls=expected,msa_tape=msa_tape.tape_sha256,
             diffusion=diff_tape.summary(),trunk=tel,peak_alloc_MiB=torch.cuda.max_memory_allocated()/2**20,
             peak_reserved_MiB=torch.cuda.max_memory_reserved()/2**20,elapsed_s=time.perf_counter()-start)
    if b['split'].startswith('Stage1C_'):
        geom=compute_geom_rerank_scores_v21(coords,disto_logits,ifd['distogram_rep_atom_mask'].bool().cpu().numpy(),
                 {k:v.numpy() for k,v in b['atom_indices'].items()},b['chain_lengths'],
                 ifd['atom_to_token_idx'].long().cpu().numpy(),aux_out=h.aux(z_star))
        rec['geometry']=[{k:int(item[k])for k in ('breaks','heavy_lt2','heavy_lt15')}for item in geom]
    return rec,coords

def paired(rows,zero=False,rnp=False):
    arms=['M']if rnp else ['A1','M']
    check(set(rows)==set(arms+[a+'+T'for a in arms]),'arm missing')
    for base in arms:
        off,on=rows[base],rows[base+'+T']
        check(not off['trace'] and not off['calls'] and bool(on['trace']),'arm switch')
        check(off['mode']==on['mode']==base and on['calls']==int(on['trace']['has'])*on['cycles'],'template dispatch')
        check(off['native_inputs']==on['native_inputs'],'native key mutation')
        check(off['msa_tape']==on['msa_tape'] and off['trunk']['sampled_msa']==on['trunk']['sampled_msa'],'MSA draws')
        check(off['diffusion']==on['diffusion']==rows['M']['diffusion'],'diffusion mismatch')
        check(rows['M+T']['trace']==on['trace'] and rows['M+T']['tpl_inputs']==on['tpl_inputs'],'different template draw')
        if zero or not on['trace']['has']:
            check(off['hashes']==on['hashes'] and off['rank1']==on['rank1'] and off['ranking']==on['ranking'],'zero/off mismatch')
        if rnp:
            check(any(k.startswith('template_')for k in off['native_inputs']),'missing protein templates')
            check(off['trunk']['cycles'][0]['pre']==on['trunk']['cycles'][0]['pre'],'native protein template drift')

@torch.no_grad()
def predict(h,b,index,*,high=False,reverse=False,zero=False,**kwargs):
    check(b['split'] in ('Stage1C_Dev36','M1b_RNP_Dev','Stage1C_Train','M1b_RNP_Train'),'unsupported split')
    joint=b['split'].startswith('M1b')
    arms=['M','M+T']if joint else ['A1','M','A1+T','M+T']
    rows,coords={},{}
    for arm in arms[::-1] if reverse else arms:
        p=mh.prepare(h,b,arm.split('+')[0],index if arm.endswith('+T') else None,policy=TemplatePolicy(include_high=high))
        rows[arm],coords[arm]=infer(h,b,p,**kwargs)
        del p
    paired(rows,zero,joint)
    return rows,coords


def score(b,row,xyz):
    from rna_metrics_exact import rna_c1_lddt_exact30
    from scipy.spatial.distance import cdist
    stats=[]
    if b['split'].startswith('Stage1C'):
        gt=b['gt_c1'].numpy().astype('d')
        index=b['atom_indices']['C1p'].numpy()
        for i,y in enumerate(xyz):
            m,_=best_perm_exact(y[index].astype('d'),gt,b['seqs'])
            stats.append(dict(m,**row['geometry'][i]))
    else:
        # Fixed joint assembly. Resolved C1' and representative protein atoms, native chain order.
        f=b['ifd']
        gt=b['gt_coords'].numpy().astype('d')
        ok=b['gt_atom_mask'].numpy().astype(bool)
        rna=b['c1_mask'].numpy()&ok
        prot=f['is_protein'].bool().numpy()&f['distogram_rep_atom_mask'].bool().numpy()&ok
        check(rna.sum()>=3 and prot.sum()>=3,'insufficient resolved RNP atoms')
        d=cdist(gt[rna],gt[prot])
        contact=d<15
        for y in xyz.astype('d'):
            dd=np.abs(cdist(y[rna],y[prot])-d)
            stats.append(dict(rmsd=float(kabsch_rmsd(y[rna],gt[rna])),
                 lddt=float(rna_c1_lddt_exact30(y[rna],gt[rna])),protein_rmsd=float(kabsch_rmsd(y[prot],gt[prot])),
                 interface_n=int(contact.sum()),interface_lddt=float(np.mean([np.mean(dd[contact]<t)for t in [.5,1,2,4]]))
                      if contact.any() else None))
    errs=[m['rmsd'] for m in stats]
    row.update(per_sample=stats,first=stats[row['rank1']],mean=float(np.mean(errs)),best=min(errs))
    return row

def contrasts(records,seed=20261224):
    """Paired PDB-cluster bootstrap, equal target weights. Positive RMSD deltas are worse."""
    def summarize(vals):
        groups=defaultdict(list)
        for pdb,delta in vals:
            groups[pdb].append(delta)
        if not groups:
            return dict(n=0)
        x=np.array([v for _,v in vals])
        sizes=np.asarray([len(a)for a in groups.values()])
        sums=np.asarray([sum(a)for a in groups.values()])
        sampled=np.random.default_rng(seed).integers(len(groups),size=(10000,len(groups)))
        boot=sums[sampled].sum(1)/sizes[sampled].sum(1)
        return dict(n=len(x),pdb=len(groups),mean=float(x.mean()),median=float(np.median(x)),
                    wins=int((x<0).sum()),losses=int((x>0).sum()),ties=int((x==0).sum()),
                    ci95=np.quantile(boot,[.025,.975]).tolist()if len(groups)>1 else None)
    groups=defaultdict(list)
    detail=[]
    for arms in records:
        r=arms['M+T']
        p=r['pdb']
        labels=[r['split']]
        if 'A1' in arms and p not in DEV30_EXCLUDE:
            labels.append('Dev30_CLEAN')
        strata=['all','covered' if r['trace']['has'] else 'uncovered',
                'deep' if arms['M']['depth']>2 else 'shallow','length_le100' if r['length']<=100 else 'length_gt100',
                r['identity_band']]
        for field in ['first','mean','best']:
            def gap(base):
                def val(k):
                    return arms[k]['first']['rmsd'] if field=='first' else arms[k][field]
                return val(base+'+T')-val(base)
            comp={'M+T-M':gap('M')}
            if 'A1' in arms:
                comp.update({'A1+T-A1':gap('A1'),'interaction':gap('M')-gap('A1')})
            detail.append(dict(pdb=p,metric=field,**comp))
            for family in labels:
                for band in strata:
                    for name,val in comp.items():
                        groups['/'.join([family,band,field,name])].append((p,val))
    return dict(seed=seed,replicates=10000,targets=detail,summary={k:summarize(v)for k,v in groups.items()})

def validation(h,index,args,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=True)
    allp=[k[1] for k in index.samples if k[0]=='Stage1C_Dev36']
    allr=[k[1] for k in index.samples if k[0]=='M1b_RNP_Dev']
    pure=allp if args.dev is None else args.dev
    rnp=allr if args.rnp_dev==['all'] else args.rnp_dev
    check((pure or rnp) and set(pure)<=set(allp) and set(rnp)<=set(allr) and
          len(pure)==len(set(pure)) and len(rnp)==len(set(rnp)),'invalid dev list')
    def read(pdb):
        return (mi.isolated_rnp(pdb,'M1b_RNP_Dev',out,labels=True) if pdb in rnp
                else mi.pure_record(pdb,'Stage1C_Dev36'))
    opts=dict(n_cycle=args.cycles,n_step=args.steps,n_sample=args.samples,base_seed=args.seed,high=getattr(args,'high',False))
    def dump(name,record):
        (out/name).write_text(json.dumps(record,indent=2,sort_keys=True,allow_nan=False)+'\n')
    check(not (out/'configuration.json').exists(),'existing eval output')
    dump('configuration.json',dict(base=mh.BASE_SHA,m1=h.source,ema={k:mh.module_sha(getattr(h,k))for k in
         ['bridge','adapter','aux','lora']},pack=index.sha256,mode=h.bridge.mode,opts=opts,pure=pure,rnp=rnp,
         step=getattr(args,'measured_step',0),checkpoint=getattr(args,'checkpoint_sha',None)))
    selected={}
    for p in pure+rnp:
        b=read(p)
        rows,coords=predict(h,b,index,zero=not bool(h.bridge.W0.weight.count_nonzero()),**opts)
        trace=rows['M+T']['trace']
        ids=[index.entries[c['key']]['hits'][i]['seq_id']for c in trace['chains']for i in c['used_rows']]
        rows['M+T']['identity_band']=('none' if not ids else 'id_le50' if max(ids)<=.5 else 'id_50to95' if max(ids)<=.95 else 'id_gt95')
        selected[p]=rows
        np.savez(out/(p+'.npz'),**coords)
        del b,coords
    dump('selected.json',selected)
    for p,rows in selected.items():
        b=read(p)
        with np.load(out/(p+'.npz'),allow_pickle=False)as f:
            for arm,r in rows.items():
                xy=f[arm]
                check(tensor_hash(torch.from_numpy(xy))==r['hashes']['coords'],'changed prediction')
                score(b,r,xy)
        del b
    dump('scored.json',selected)
    result=contrasts(list(selected.values()),args.seed)
    dump('paired.json',result)
    return result

def main():
    parser=mh.add_options(argparse.ArgumentParser(description=__doc__))
    parser.add_argument('--high',action='store_true',help='Prespecified high-ID sensitivity only')
    args=parser.parse_args()
    h,index,state=mh.open_run(args)
    if state is not None:
        expected={'bridge','adapter','aux','lora'}if state['training']=='joint'else {'bridge'}
        check(set(state['ema'])==expected,'incomplete EMA')
        for key in expected:
            getattr(h,key).load_state_dict(state['ema'][key],strict=True)
        args.measured_step=state['step']
    elif args.high:
        raise ValueError('sensitivity requires a fitted bridge')
    validation(h,index,args,args.output)

if __name__=='__main__':
    main()
