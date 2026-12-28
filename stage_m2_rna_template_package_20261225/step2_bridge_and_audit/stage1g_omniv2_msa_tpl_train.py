"""Stage 1G reference entry. Requires local Stage1C / FrozenRNP dependencies and an externally pinned template pack."""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, random
from pathlib import Path
import numpy as np
import torch
from rna_template_bridge import (TemplatePolicy,RNATemplateIndex,dropout_modes,check,
                                omniv2_msa_tpl_pairformer_forward)
import m2_host as mh
import m2_inputs as mi

class NamedEMA:
    """One schedule/EMA step per actual optimizer step. Never decay an inactive tensor."""
    def __init__(self,host,total,lr=2e-4,decay=.99):
        self.mods={'bridge':host.bridge}
        self.total=total
        self.decay=decay
        self.step=0
        self.live=0
        if host.training=='joint':
            self.mods.update(adapter=host.adapter,lora=host.lora,aux=host.aux)
        rates={'bridge':lr,'adapter':1.5e-4,'lora':8e-5,'aux':2e-4}
        params=[dict(name=k,lr=rates[k],base_lr=rates[k],params=list(m.parameters())) for k,m in self.mods.items()]
        self.opt=torch.optim.AdamW(params,weight_decay=.01)
        self.ema={k:copy.deepcopy(m.state_dict()) for k,m in self.mods.items()}
        self.opt.zero_grad(set_to_none=True)
    def backward(self,loss):
        check(loss.ndim==0 and bool(loss.isfinite()),'nonfinite loss')
        if not loss.requires_grad:
            return False
        loss.backward()
        self.live+=1
        return True

    def commit(self):
        n=self.live
        params=[]
        for group in self.opt.param_groups:
            for p in group['params']:
                if p.grad is None:
                    continue
                check(n>0 and bool(p.grad.isfinite().all()),'nonfinite or stale gradient')
                if not torch.count_nonzero(p.grad).item():
                    p.grad=None
                    continue
                p.grad.div_(n)
                params.append(p)
        self.live=0
        if not params:
            self.opt.zero_grad(set_to_none=True)
            return dict(step=self.step,skipped=True,effective=n)
        self.step+=1
        ratio=min(1.,self.step/25)*(.1+.45*(1+math.cos(math.pi*self.step/self.total)))
        for g in self.opt.param_groups:
            g['lr']=g['base_lr']*ratio
        gn=torch.nn.utils.clip_grad_norm_(params,2.,error_if_nonfinite=True)
        self.opt.step()
        with torch.no_grad():
            for name,mod in self.mods.items():
                for key,t in mod.state_dict().items():
                    v=self.ema[name][key]
                    if t.is_floating_point():
                        if not torch.equal(t,v):
                            v.lerp_(t,1-self.decay)
                    else:
                        v.copy_(t)
        self.opt.zero_grad(set_to_none=True)
        return dict(step=self.step,skipped=False,effective=n,grad_norm=float(gn),
                    rates={g['name']:g['lr']for g in self.opt.param_groups})

    def snapshot(self,host,index,visit):
        return dict(version=1,step=self.step,visit=visit,mode=host.bridge.mode,training=host.training,
                    total=self.total,decay=self.decay,base_sha=mh.BASE_SHA,m1_sha=host.source,
                    pack_sha=index.sha256,ema=self.ema,online={k:m.state_dict()for k,m in self.mods.items()},
                    optimizer=self.opt.state_dict(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),
                    py_rng=random.getstate(),np_rng=np.random.get_state())

    def resume(self,host,index,data):
        check(data['version']==1 and data['base_sha']==mh.BASE_SHA and data['m1_sha']==host.source and
              data['pack_sha']==index.sha256 and data['training']==host.training and
              data['mode']==host.bridge.mode and data['total']==self.total and
              data['decay']==self.decay,'resume mismatch')
        self.step=data['step']
        for k,m in self.mods.items():
            m.load_state_dict(data['online'][k],strict=True)
            self.ema[k]={n:v.to(host.device) for n,v in data['ema'][k].items()}
        self.opt.load_state_dict(data['optimizer'])
        torch.set_rng_state(data['rng'].cpu())
        torch.cuda.set_rng_state(data['cuda_rng'].cpu())
        random.setstate(data['py_rng'])
        np.random.set_state(data['np_rng'])
        return data['visit']


from contextlib import contextmanager
from types import SimpleNamespace
from m0_rna_msa_eval import MSADrawTape
from stage1f_omniv2_msa_train import (MSELoss,SmoothLDDTLoss,DistogramLoss,compute_lddt_mask,
      sample_diffusion_training,compute_rna_geom_aux_losses,compute_low_noise_geom_reg)

def objective(h,b,pred,prep,diff_bs):
    """Use the Stage1F composite objective on pure RNA. For joint inputs mask protein-only supervision."""
    device,v2,cfg=h.device,h.v2,h.cfg
    adapter,aux_heads=h.adapter,h.aux
    s_in,s_st,z_st=pred
    args=SimpleNamespace(diff_bs=diff_bs,sigma_gate=3.,w_clash=.25,w_bond=.50)
    ifd,rna_m,ctx=prep.x,prep.mask,prep.ctx
    is_rnp=b['split']=='M1b_RNP_Train'
    gt_c=b['gt_coords'].to(device,dtype=torch.float32)
    gt_m=b['gt_atom_mask'].to(device,dtype=torch.float32)
    N_atom,L=len(gt_m),len(rna_m)
    if not is_rnp:
        tok_ch=ifd['asym_id']
        o3p_pairs=b['atom_indices']['o3p_pairs'].to(device,dtype=torch.long)
    mse_loss_fn=MSELoss(**cfg.loss.diffusion.mse)
    smooth_lddt_fn=SmoothLDDTLoss(**cfg.loss.diffusion.smooth_lddt)
    disto_loss_fn=DistogramLoss(**cfg.loss.distogram)
    sigma_data=float(cfg.sigma_data)
    # Local adaptation of stage1f_omniv2_msa_train.py, lines 379-460.

    with torch.autocast(device_type="cuda", enabled=False):
        disto_logits = v2.distogram_head(z_st)
        with torch.no_grad():
            asym = ifd["asym_id"]
            pw = torch.ones((L, L), device=device, dtype=torch.float32)
            inter_m = (asym[:, None] != asym[None, :])
            if inter_m.any():
                pw = pw + 2.0 * inter_m.float()
            if not is_rnp and b["gt_geom"].get("has_fr3d", False):
                lw19 = b["gt_geom"]["lw19_gt"].to(device)
                nc_m = (lw19 >= 2) & (lw19 <= 18)
                if nc_m.any():
                    pw = pw + 3.0 * nc_m.float()
        if is_rnp:
            pw=pw*(rna_m[:,None]|rna_m[None,:]).float()
        l_dist = disto_loss_fn(
            logits=disto_logits, true_coordinate=gt_c,
            coordinate_mask=gt_m, rep_atom_mask=ifd["distogram_rep_atom_mask"],
            token_pair_weight=pw,
        )

        pair_z = v2.diffusion_module.diffusion_conditioning.prepare_cache(ifd["relp"], z_st, False)
        p_lm, c_l = v2.diffusion_module.atom_attention_encoder.prepare_cache(
            ref_pos=ifd["ref_pos"], ref_charge=ifd["ref_charge"], ref_mask=ifd["ref_mask"],
            ref_element=ifd["ref_element"], ref_atom_name_chars=ifd["ref_atom_name_chars"],
            atom_to_token_idx=ifd["atom_to_token_idx"], d_lm=ifd["d_lm"], v_lm=ifd["v_lm"],
            pad_info=ifd["pad_info"], r_l=True, z=pair_z, inplace_safe=False,
        )
        eff_bs = args.diff_bs if L <= 260 else max(2, args.diff_bs // 2)
        _, x_den_f, sig_f = sample_diffusion_training(
            noise_sampler=v2.train_noise_sampler, denoise_net=v2.diffusion_module,
            label_dict={"coordinate": gt_c, "coordinate_mask": gt_m},
            input_feature_dict=ifd, s_inputs=s_in, s_trunk=s_st, z_trunk=None,
            pair_z=pair_z, p_lm=p_lm, c_l=c_l, N_sample=eff_bs, diffusion_chunk_size=2,
            use_conditioning=True, enable_efficient_fusion=False,
        )
        per_sample_scale = (sig_f ** 2 + sigma_data ** 2) / ((sigma_data * sig_f) ** 2)
        if is_rnp:
            gt_m=gt_m*ifd["is_rna"].float()
        l_mse = mse_loss_fn(
            pred_coordinate=x_den_f, true_coordinate=gt_c, coordinate_mask=gt_m,
            is_dna=ifd["is_dna"], is_rna=ifd["is_rna"], is_ligand=ifd["is_ligand"],
            per_sample_scale=per_sample_scale,
        )
        with torch.no_grad():
            dist_mask = gt_m[:, None] * gt_m[None, :]
            true_dist = torch.cdist(gt_c, gt_c) * dist_mask
            lddt_mask = compute_lddt_mask(
                true_distance=true_dist, distance_mask=dist_mask,
                is_nucleotide=(ifd["is_rna"].bool() | ifd["is_dna"].bool()),
                is_nucleotide_threshold=30.0, is_not_nucleotide_threshold=15.0,
            )
        if N_atom <= 3500:
            l_sl = smooth_lddt_fn.dense_forward(
                pred_coordinate=x_den_f, true_coordinate=gt_c,
                lddt_mask=lddt_mask, diffusion_chunk_size=2, true_distance=true_dist,
            )
        else:
            l_sl = smooth_lddt_fn.sparse_forward(
                pred_coordinate=x_den_f, true_coordinate=gt_c,
                lddt_mask=lddt_mask, diffusion_chunk_size=2,
            )

        if is_rnp:
            return 4.0*(l_mse+l_sl)+l_dist
        reg = compute_low_noise_geom_reg(
            x_den_f, sig_f, gt_m, ifd["atom_to_token_idx"], tok_ch, o3p_pairs,
            clash_cut=2.0, bond_lo=1.52, bond_hi=1.70, sigma_gate=args.sigma_gate,
        )
        l_resp = 0.05 * adapter.response_penalty(ctx)
        gt_geom_dev = {
            k: (v.to(device=device, dtype=torch.float32) if (torch.is_tensor(v) and v.is_floating_point())
                else (v.to(device=device) if torch.is_tensor(v) else v))
            for k, v in b["gt_geom"].items()
        }
        if "lw19_gt" in gt_geom_dev:
            gt_geom_dev["lw19_gt"] = gt_geom_dev["lw19_gt"].long()
        pair_rna_m = rna_m[:, None] & rna_m[None, :]
        al = compute_rna_geom_aux_losses(aux_heads(z_st), gt_geom_dev, pair_rna_m)

        loss = (
            4.0 * (l_mse + l_sl)
            + 1.0 * l_dist
            + l_resp
            + (0.10 * al["loss_multi_dist"] + 0.10 * al["loss_lw19"] + 0.20 * al["loss_base_frame"])
            + args.w_clash * reg["loss_clash"]
            + args.w_bond * reg["loss_bond"]
        )

        return loss

def microbatch(h,optimizer,b,index,*,draw,cycles,diff_bs=4,bf16=True):
    check(b['split'] in ('Stage1C_Train','M1b_RNP_Train'),'no validation targets for optimization')
    rnp=b['split']=='M1b_RNP_Train'
    deep=rnp or any(s.upper().replace('T','U') in h.msa.seq_to_deep for s in b['seqs'])
    mode,drop=dropout_modes(draw,deep)
    if rnp:
        mode='M'  # A1 replacement is forbidden on joint RNP inputs.
    prep=mh.prepare(h,b,mode,index,policy=TemplatePolicy(training=True),draw=draw)
    check(drop==prep.trace['dropped'],'inconsistent template draw')
    info=dict(draw=draw,pdb=b['pdb'],split=b['split'],mode=mode,depth=prep.depth,cycles=cycles,
              trace=prep.trace,active=False)
    if not prep.trace['has'] and h.training=='bridge_only':
        return info
    tape=MSADrawTape(len(prep.x['msa']),cycles,f"{b['pdb']}|{mode}|train={draw}")
    tel={}
    with h.lora.active(prep.mask):
        y=omniv2_msa_tpl_pairformer_forward(h.v2,prep.x,h.adapter,prep.ctx,bridge=h.bridge,n_cycle=cycles,
                    train_grad=True,use_bf16_trunk=bf16,lora=h.lora,rna_tok_mask=prep.mask,
                    depth_feat=prep.depth,msa_tape=tape,telemetry=tel)
        loss=objective(h,b,y,prep,diff_bs)
        active=optimizer.backward(loss)
    return dict(info,active=active,loss=float(loss.detach()),msa_tape=tape.tape_sha256,
                draws=tel['sampled_msa'],cycles_info=tel['cycles'])

@contextmanager
def ema_view(opt):
    backup={k:copy.deepcopy(m.state_dict())for k,m in opt.mods.items()}
    train={k:m.training for k,m in opt.mods.items()}
    try:
        for k,m in opt.mods.items():
            m.load_state_dict(opt.ema[k],strict=True)
            m.eval()
        yield
    finally:
        for k,m in opt.mods.items():
            m.load_state_dict(backup[k],strict=True)
            m.train(train[k])

def checkpoint(h,opt,index,visit,path,config):
    check(opt.live==0,'checkpoint requires a completed accumulation group')
    tmp=path.with_suffix('.part')
    torch.save(dict(opt.snapshot(h,index,visit),run_config=config),tmp)
    tmp.replace(path)
    return mi.digest(path.read_bytes())


def train(h,index,args,state=None):
    from m2_rna_tpl_eval import validation
    check(args.total_steps>0 and args.accum>0 and args.diff_bs>0 and 0<=args.rnp_prob<=1 and
          0<args.lr and 0<=args.decay<1 and 0<=args.deep_sample_prob<=1,'training options')
    corpus=json.loads(mi.verified_bytes(mi.CORPUS,mi.CORPUS_SHA))['train']
    deep=[row['pdb']for row in corpus if any(s.upper().replace('T','U')in h.msa.seq_to_deep for s in row['seqs'])]
    shallow=[r['pdb']for r in corpus if r['pdb'] not in set(deep)]
    joint=[p for split,p in index.samples if split=='M1b_RNP_Train']
    check((len(deep),len(shallow),len(joint))==(180,397,76),'train split')
    out=args.output
    config={k:getattr(args,k)for k in ('seed','mode','training','total_steps','lr','decay','accum','rnp_prob',
                                      'deep_sample_prob','diff_bs','fp32','train_cycles')}
    opt=NamedEMA(h,args.total_steps,lr=args.lr,decay=args.decay)
    visit=0
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    if state is not None:
        check(state['run_config']==config,'resume changed experiment')
        visit=opt.resume(h,index,state)
    initial=dict(config=config,base=mh.BASE_SHA,m1=h.source,m1_step=h.step,manifest=index.sha256,
                 resume=args.checkpoint_sha,initial_step=opt.step,initial_visit=visit,
                 p_drop_deep=.35,p_drop_template=.45,p_drop_shallow=.50,fallback='A1',rnp='frozen joint M only',
                 p_occlude=.15,training_tier='std_le95')
    suffix=f'from_{visit:07d}'
    with (out/(suffix+'.json')).open('x')as f:
        json.dump(initial,f,indent=2)
    h.bridge.train()
    idle=0
    with (out/(suffix+'.jsonl')).open('x') as log:
        while opt.step<args.total_steps:
            for slot in range(args.accum):
                draw=[args.seed,visit]
                rg=np.random.default_rng([args.seed,visit,101])
                rnp=rg.random()<args.rnp_prob
                pop=joint if rnp else (deep if rg.random()<args.deep_sample_prob else shallow)
                pdb=pop[int(rg.integers(len(pop)))]
                b=mi.isolated_rnp(pdb,'M1b_RNP_Train',out,labels=True)if rnp else mi.pure_record(pdb,'Stage1C_Train')
                n=args.train_cycles or int(rg.choice([2,4,6,8,10],p=[.15,.25,.20,.20,.20]))
                rec=microbatch(h,opt,b,index,draw=draw,cycles=n,diff_bs=args.diff_bs,bf16=not args.fp32)
                print(json.dumps(rec,allow_nan=False),file=log,flush=True)
                visit+=1
                del b
            info=opt.commit()
            print(json.dumps(info,allow_nan=False),file=log,flush=True)
            if info['skipped']:
                idle+=1
                check(idle<200,'no effective gradient in 200 consecutive accumulation groups')
                continue
            idle=0
            validate=bool(args.eval_every and (opt.step%args.eval_every==0 or opt.step==args.total_steps))
            if validate or opt.step%args.save_every==0 or opt.step==args.total_steps:
                dest=out/f'step{opt.step:06d}.pt'
                check(not dest.exists(),'snapshot already exists')
                pin=checkpoint(h,opt,index,visit,dest,config)
                dest.with_suffix('.sha256').write_text(f'{pin}  {dest.name}\n')
                if validate:
                    with ema_view(opt),torch.random.fork_rng(devices=[h.device]):
                        opt_args=copy.copy(args)
                        opt_args.checkpoint_sha, opt_args.measured_step=pin,opt.step
                        validation(h,index,opt_args,out/f'dev{opt.step:06d}')
    return opt.step,visit

def parser():
    p=mh.add_options(argparse.ArgumentParser(description=__doc__))
    p.add_argument('--training',choices=['bridge_only','joint'],default='bridge_only')
    p.add_argument('--total-steps',type=int,default=400)
    p.add_argument('--lr',type=float,default=2e-4)
    p.add_argument('--decay',type=float,default=.99)
    p.add_argument('--accum',type=int,default=4)
    p.add_argument('--save-every',type=int,default=100)
    p.add_argument('--eval-every',type=int,default=400)
    p.add_argument('--diff-bs',type=int,default=4)
    p.add_argument('--train-cycles',type=int,default=0,help='0 uses M1 cycle sampling')
    p.add_argument('--fp32',action='store_true')
    p.add_argument('--rnp-prob',type=float,default=0.)
    p.add_argument('--deep-sample-prob',type=float,default=.55)
    p.set_defaults(seed=20261225)
    return p

def main():
    args=parser().parse_args()
    check(args.save_every>0 and args.eval_every>=0 and args.train_cycles>=0,'invalid schedule')
    train(*_load(args))

def _load(args):
    h,index,state=mh.open_run(args)
    return h,index,args,state

if __name__=='__main__':
    main()
