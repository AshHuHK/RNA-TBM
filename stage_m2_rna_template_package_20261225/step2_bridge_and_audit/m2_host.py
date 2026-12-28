"""Immutable M1 host and four-arm input/tape preparation."""
from __future__ import annotations
import io
import hashlib
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from rna_template_bridge import (RNATemplateBridge,assemble_rna_template_for_ifd,TemplatePolicy,
                                 tensor_hash,check)
from m2_inputs import WORK,verified_bytes,pure_chains,ready_rnp_ifd

M1A=WORK/'omniv21_runs/OmniV2_MSA_M1a_DepthGate/ckpt_best_ema.pt'
M1A_SHA='4b3830daf2d187ae817090802462b853863b362937052c3ff913c675b86dc5b4'
BASE_SHA='8f931f9774a396b67033d0e58628e1834f4a1448165e04254b40a780b0c0d599'

def module_sha(module):
    return hashlib.sha256(''.join(k+tensor_hash(v)for k,v in sorted(module.state_dict().items())).encode()).hexdigest()

def load_host(checkpoint=M1A,expected=M1A_SHA,mode='tri_wrapper',training='bridge_only',device='cuda:0'):
    import stage1f_omniv2_msa_train as m1
    from m0_rna_msa_eval import RNAMSABundleIndex
    check(training in ('bridge_only','joint'),'invalid training mode')
    device=torch.device(device)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    m1.enforce_fp32_no_tf32()
    check(m1.file_sha256(m1.P3/'checkpoint/protenix-v2.pt')==BASE_SHA,'base digest mismatch')
    state=torch.load(io.BytesIO(verified_bytes(checkpoint,expected)),map_location='cpu',weights_only=False)
    check(state.get('base_v2_sha')==BASE_SHA and state.get('use_depth_gate'),'incompatible M1 host')
    v2,cfg=m1.load_frozen_protenix_v2(device)
    m1.enforce_fp32_no_tf32(cfg)
    check(not any(p.requires_grad for p in v2.parameters()),'unfrozen host')
    ad=m1.OmniV2MSAMultiDepthAdapter(c_z=256,d_rfm=64)
    lo=m1.PairformerRNAGatedLoRA(v2,rank=8,alpha=8.0)
    ax=m1.RNAGeometricAuxHeads(c_z=256,n_bins=64)
    for mod,key in [(ad,'adapter'),(lo,'lora'),(ax,'aux')]:
        sd=state.get(key+'_ema',state.get(key+'_state_dict'))
        check(isinstance(sd,dict),'missing '+key)
        mod.load_state_dict(sd,strict=True)
        mod.to(device).eval().requires_grad_(training=='joint')
    v2.eval()
    bridge=RNATemplateBridge(v2.template_embedder,mode).to(device)
    return SimpleNamespace(v2=v2,cfg=cfg,adapter=ad,lora=lo,aux=ax,bridge=bridge,
                           device=device,msa=RNAMSABundleIndex(),source=expected,step=state['step'],
                           training=training)

def prepare(host,b,mode,index=None,*,policy=TemplatePolicy(),draw=None):
    from stage1a_train_refiner import move_dict_to_device
    from stage1f_omniv2_msa_train import assemble_rna_msa_for_ifd,extract_rna_token_mask
    from stage1c_omniv2_multidepth import sample_vaccine_cond
    raw=b['split'].startswith('M1b_RNP_')
    if raw:
        check(mode=='M','never replace frozen joint features')
        cpu=b['ifd']
        specs=b['chains']
        meta=dict(assembled_S=len(cpu['msa']),non_query_rows_assembled=b['rna_depth'])
    else:
        check(mode in ('A1','M'),'unsupported MSA mode')
        cpu,meta=assemble_rna_msa_for_ifd(b['ifd'],b['seqs'],mode,host.msa)
        specs=pure_chains(cpu,b['seqs'])
    depth=math.log1p(meta['non_query_rows_assembled'])/10 if mode=='M' else 0.
    trace={}
    if index is not None:
        cpu,trace=assemble_rna_template_for_ifd(cpu,specs,index,target_pdb=b['pdb'],
                            split=b['split'],query_date=b['release_date'],policy=policy,draw=draw)
    x=ready_rnp_ifd(host.v2,dict(b,ifd=cpu),host.device) if raw else move_dict_to_device(cpu,host.device)
    mask=extract_rna_token_mask(x,b['L'])
    cond=sample_vaccine_cond(b,host.device,use_rnet2=False,use_rfm=True,training=policy.training) if not raw else b.get('cond',{})
    cond=move_dict_to_device(cond,host.device)
    ctx=host.adapter.encode(mask,cond=cond)
    return SimpleNamespace(x=x,ctx=ctx,mask=mask,depth=depth,meta=meta,trace=trace,base_mode=mode)


def add_options(parser):
    parser.add_argument('--pack',type=Path,required=True)
    parser.add_argument('--manifest-sha',required=True)
    parser.add_argument('--m1',type=Path,default=M1A)
    parser.add_argument('--m1-sha',default=M1A_SHA)
    parser.add_argument('--mode',choices=['tri_wrapper','pair_conv'],default='tri_wrapper')
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--checkpoint-sha')
    parser.add_argument('--seed',type=int,default=20261224)
    parser.add_argument('--cycles',type=int,default=10)
    parser.add_argument('--samples',type=int,default=5)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--dev',nargs='*',default=None,help='Subset of Dev36. Omit for Dev36, pass no IDs for RNP only.')
    parser.add_argument('--rnp-dev',nargs='*',default=[])
    return parser

def open_run(args):
    from rna_template_bridge import RNATemplateIndex
    import os
    check(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8',':16:8'),'set deterministic cuBLAS workspace before importing torch')
    check(torch.cuda.device_count()==1,'expose only the assigned accelerator')
    check(min(args.cycles,args.samples,args.steps)>0,'invalid schedule')
    index=RNATemplateIndex(args.pack,args.manifest_sha)
    check(not index.doc.get('fixture_only') and index.doc['spec_sha256']=='88e92019a010d9034312550358a30e1be194ade49c61cd65383311b1ea0a3133','not an M2 v1 release')
    check(len(index.entries)==964 and len(index.samples)==790,'incomplete official pack')
    check(not args.output.resolve().is_relative_to(index.root),'never write back into input pack')
    args.output.mkdir(parents=True,exist_ok=True)
    state=None
    if args.checkpoint:
        state=torch.load(io.BytesIO(verified_bytes(args.checkpoint,args.checkpoint_sha)),map_location='cpu',weights_only=False)
        check(state['version']==1 and state['mode']==args.mode and state['base_sha']==BASE_SHA and
              state['m1_sha']==args.m1_sha and state['pack_sha']==index.sha256,'wrong checkpoint')
    else:
        check(not args.checkpoint_sha,'missing checkpoint')
    h=load_host(args.m1,args.m1_sha,args.mode,getattr(args,'training','bridge_only'))
    return h,index,state

