"""Live M2 integration suite. Real host and nonsealed inputs with isolated RNA interface fixtures."""
from __future__ import annotations
import copy, gc, json, time, tempfile
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import torch
import m2_host as mh
import m2_inputs as mi
import m2_fixtures as fx
import rna_template_bridge as br
from m0_rna_msa_eval import MSADrawTape

def save(tag,**values):
    record=dict(id=tag,passed=True,**values)
    path=Path('checks')/(tag+'.json')
    path.parent.mkdir(exist_ok=True)
    tmp=path.with_suffix('.new')
    tmp.write_text(json.dumps(record,sort_keys=True,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)
    print('PASS',tag,flush=True)
    return record

def inputs(h,folder):
    rb=mi.isolated_rnp('3qjj','M1b_RNP_Dev',folder,labels=True)
    tr=mi.pure_record('5f5f','Stage1C_Train')
    dv=mi.pure_record('2a43','Stage1C_Dev36')
    def mk(b,k=4):
        specs=b['chains'] if 'chains' in b else mi.pure_chains(b['ifd'],b['seqs'])
        return fx.fixture(folder/(b['pdb']+str(k)),specs,k=k,split=b['split'],pdb=b['pdb'],day=b['release_date'])
    return tr,rb,dv,mk(tr),mk(rb),mk(dv),mk(tr,0)

def test01(h):
    t=h.v2.template_embedder
    gen=torch.get_rng_state()
    gcuda=torch.cuda.get_rng_state()
    both={}
    for mode in ('tri_wrapper','pair_conv'):
        b=br.RNATemplateBridge(t,mode).to(h.device)
        assert not set(map(id,h.v2.parameters()))&set(map(id,b.parameters()))
        assert torch.equal(b.linear_a_rna.weight[:,:108],t.linear_no_bias_a.weight)
        assert not b.linear_a_rna.weight[:,108:].count_nonzero()
        assert not b.W0.weight.count_nonzero()
        assert b.W0.bias is None and b.gate.bias.count_nonzero()==b.gate.weight.count_nonzero()==0
        assert (2*b.gate(torch.ones(3,device=h.device)).sigmoid()).item()==1
        assert torch.equal(gen,torch.get_rng_state()) and torch.equal(gcuda,torch.cuda.get_rng_state())
        sd=copy.deepcopy(b.state_dict())
        b.load_state_dict(sd,strict=True)
        try:
            b.load_state_dict(dict(list(sd.items())[1:]),strict=True)
        except RuntimeError:
            pass
        else:
            raise AssertionError('accepted partial state')
        both[mode]=dict(params=sum(p.numel()for p in b.parameters()),sha=mh.module_sha(b))
    assert not any(p.requires_grad for p in h.v2.parameters())
    assert not t.training and h.step==400 and h.source==mh.M1A_SHA
    assert len(t.pairformer_stack.blocks)==2 and len(h.v2.pairformer_stack.blocks)==48
    return save('B01',base_sha=mh.BASE_SHA,m1_sha=h.source,m1_step=h.step,
                dev=torch.cuda.get_device_name(),torch_version=str(torch.__version__),
                block_count=2,projection=list(t.linear_no_bias_a.weight.shape),
                baseline_sha=mh.module_sha(h.v2),modes=both,random_state_preserved=True)

def forward(h,b,cycles=2,bf16=False,grad=False,ck=True,seed='M2-check',bridge=None):
    tape=MSADrawTape(len(b.x['msa']),cycles,seed)
    tel={}
    y=br.omniv2_msa_tpl_pairformer_forward(h.v2,b.x,h.adapter,b.ctx,bridge=h.bridge if bridge is None else bridge,
                    n_cycle=cycles,train_grad=grad,use_bf16_trunk=bf16,lora=h.lora,
                    rna_tok_mask=b.mask,depth_feat=b.depth,msa_tape=tape,telemetry=tel,checkpoint=ck)
    assert all(t.isfinite().all() for t in y)
    assert len(tel['sampled_msa'])==cycles
    return y,tel

def original(h,b,cycles,bf16,seed):
    """Instrument only the reference eval call. No hooks installed during backward."""
    from stage1f_omniv2_msa_train import msa_pairformer_forward
    from contextlib import ExitStack
    tape=MSADrawTape(len(b.x['msa']),cycles,seed)
    old=tape.intercept_cycle
    info=[]
    stack=[]
    hits=[]
    def before(module,args):
        k=len(hits)
        hits.append(br.tensor_hash(args[1]))
        scope=old(k,info)
        scope.__enter__()
        stack.append(scope)
    def after(module,args,result):
        stack.pop().__exit__(None,None,None)
        posts.append(br.tensor_hash(result))
    posts=[]
    hooks=[h.v2.msa_module.register_forward_pre_hook(before),h.v2.msa_module.register_forward_hook(after)]
    try:
        y=msa_pairformer_forward(h.v2,b.x,h.adapter,b.ctx,n_cycle=cycles,train_grad=False,
                              use_bf16_trunk=bf16,lora=h.lora,rna_tok_mask=b.mask,depth_feat=b.depth)
    finally:
        for hook in hooks:
            hook.remove()
        while stack:
            stack.pop().__exit__(None,None,None)
    return y,hits,posts,info


def test02(h,tr,rb,ip,rp,empty):
    assert not h.bridge.W0.weight.count_nonzero()
    rows=[]
    for rec,index in [(tr,ip),(rb,rp)]:
        no=mh.prepare(h,rec,'M')
        on=mh.prepare(h,rec,'M',index)
        cases={'off':no,'zero':on}
        if rec is tr:
            cases.update(drop=mh.prepare(h,tr,'M',ip,policy=br.TemplatePolicy(training=True,drop=1),draw=95),
                         empty=mh.prepare(h,tr,'M',empty))
            # The M1 training corruption is a separate random stream from the switch under test.
            cases['drop'].ctx=no.ctx
        for bf in (True,False):
            seed=f"M2|{rec['pdb']}|M"
            with h.lora.active(no.mask):
                y,pre,post,draws=original(h,no,2,bf,seed)
                reference=[br.tensor_hash(t) for t in y]
                for tag,item in cases.items():
                    calls=h.bridge.calls
                    vals,log=forward(h,item,bf16=bf,seed=seed)
                    assert reference==[br.tensor_hash(t)for t in vals],(tag,rec['pdb'],bf)
                    assert draws==log['sampled_msa']
                    assert pre==[l['pre']for l in log['cycles']]
                    assert post==[l['post']for l in log['cycles']]==[l['after']for l in log['cycles']]
                    assert h.bridge.calls-calls==(2 if tag=='zero'else 0)
                    rows.append(dict(case=tag,pdb=rec['pdb'],bf16=bf,trunk=reference,log=log,calls=h.bridge.calls-calls))
    return save('B02',trunk_byte_equal=True,rows=rows)

def test03(h,rb,rp,folder):
    cases={}
    on=mh.prepare(h,rb,'M',rp)
    off=mh.prepare(h,rb,'M')
    for k,v in off.x.items():
        if torch.is_tensor(v):
            assert br.tensor_hash(v)==br.tensor_hash(on.x[k]) and v.dtype==on.x[k].dtype,k
    protein={k:br.tensor_hash(v) for k,v in off.x.items()if k.startswith('template_') and torch.is_tensor(v)}
    assert on.x['template_pseudo_beta_mask'].sum()>0 and len(protein)>=5
    g=torch.Generator(device=h.device).manual_seed(1003)
    with torch.no_grad():
        for mode in ['tri_wrapper','pair_conv']:
            b=br.RNATemplateBridge(h.v2.template_embedder,mode).to(h.device).eval()
            b.W0.weight.normal_(std=.01,generator=g)
            def draw(n):
                return torch.randn(n,n,256,device=h.device,generator=g)
            x=on.x
            n=len(x['asym_id'])
            pre=draw(n)
            post=draw(n)
            t=h.v2.template_embedder
            with torch.no_grad():
                assert br.tensor_hash(t(x,pre))==br.tensor_hash(t(off.x,pre))
            assert b(t,off.x,pre,post,n_cycle=2,depth_feat=0) is post
            y=b(t,x,pre,post,n_cycle=2,depth_feat=0)
            sel=on.mask[:,None]&on.mask[None,:]
            assert br.tensor_hash(y[~sel])==br.tensor_hash(post[~sel])
            assert not torch.equal(y[sel],post[sel])
            perturbed=copy.deepcopy(x)
            perturbed['rna_tpl_anchor'][:,~on.mask]=float('nan')
            assert br.tensor_hash(y)==br.tensor_hash(b(t,perturbed,pre,post,n_cycle=2,depth_feat=0))
            # Two copies in a non-contiguous protein context.
            specs=[fx.one_spec('ACGU'*4,8,0,1),fx.one_spec('ACGU'*4,20,1,19)]
            base=fx.fake_ifd(specs,N=36)
            idx=fx.fixture(folder/'copies',specs,k=3)
            fx0,_=br.assemble_rna_template_for_ifd(base,specs,idx,target_pdb='2abc',split='Stage1C_Train',query_date='2018-04-10')
            from stage1a_train_refiner import move_dict_to_device
            inp=move_dict_to_device(fx0,h.device)
            u,v=draw(36),draw(36)
            first=b(t,inp,u,v,n_cycle=4,depth_feat=.4)
            ca=inp['asym_id']==8
            cb=inp['asym_id']==20
            invalid=~((ca[:,None]&ca[None,:])|(cb[:,None]&cb[None,:]))
            assert torch.equal(first[invalid],v[invalid])
            inp['rna_tpl_anchor'][:,cb]*=2.5
            second=b(t,inp,u,v,n_cycle=4,depth_feat=.4)
            assert torch.equal(first[ca],second[ca]) and not torch.equal(first[cb],second[cb])
            # Physical permutation of all slots with the logical rank order restored.
            for key in list(inp):
                if key.startswith('rna_tpl_') and torch.is_tensor(inp[key]) and inp[key].ndim>=2:
                    inp[key]=inp[key].flip(0)
            for block in inp['rna_tpl_blocks']:
                block['slots']=[2-i for i in block['slots']]
            assert torch.equal(second,b(t,inp,u,v,n_cycle=4,depth_feat=.4))
            for key in list(inp):
                if key.startswith('rna_tpl_')and torch.is_tensor(inp[key])and inp[key].ndim>=2:
                    inp[key]=torch.cat([inp[key],torch.zeros_like(inp[key][:1])])
            for block in inp['rna_tpl_blocks']:
                block['slots'].append(3)
            assert torch.equal(second,b(t,inp,u,v,n_cycle=4,depth_feat=.4))
            cases[mode]=dict(changed_pairs=int(((y!=post).any(-1)).sum()),off_same_object=True,
                             chains_independent=True,padded_equal=True,outside_max=0)
    return save('B03',cases=cases,protein=protein,assembly=rb['assembly_sha'],trace=rb['trace_sha'])


def nondeterminism_probe(h,b):
    stat={}
    try:
        for flag in (False,True):
            torch.use_deterministic_algorithms(flag)
            with torch.no_grad():
                rr=[h.v2.input_embedder(b.x,inplace_safe=False,chunk_size=None)for _ in range(6)]
            stat[str(flag)]={'hashes':[br.tensor_hash(v)for v in rr],'max':max(float((rr[0]-v).abs().max())for v in rr)}
    finally:
        torch.use_deterministic_algorithms(True)
    assert len(set(stat['True']['hashes']))==1
    fx.write_json(Path('checks/determinism.json'),stat)

def test04(h,item):
    from stage1g_omniv2_msa_tpl_train import NamedEMA
    results={}
    old=h.bridge
    try:
        for mode in ['tri_wrapper','pair_conv']:
            b=h.bridge=br.RNATemplateBridge(h.v2.template_embedder,mode).to(h.device)
            opt=NamedEMA(h,total=4)
            before=mh.module_sha(b)
            assert not opt.backward(torch.zeros((),device=h.device))
            assert opt.commit()['skipped'] and opt.step==0 and mh.module_sha(b)==before
            w0=b.linear_a_rna.weight.detach().clone()
            logs=[]
            for step in (0,1):
                with h.lora.active(item.mask):
                    y,tel=forward(h,item,cycles=2,bf16=True,grad=True)
                    assert not tel['cycles'][0]['grad'] and tel['cycles'][1]['grad']
                    assert opt.backward(y[-1].square().mean())
                norm={k:float(p.grad.norm())if p.grad is not None else 0. for k,p in b.named_parameters()}
                norm['last3']=float(b.linear_a_rna.weight.grad[:,108:].norm())
                assert norm['W0.weight']>0 and all(np.isfinite(v)for v in norm.values())
                assert all((norm[k]>0)==bool(step)for k in ('linear_a_rna.weight','gate.weight','last3'))
                assert not any(p.grad is not None for p in h.v2.parameters())
                assert not opt.backward(y[-1].detach().mean())
                rec=opt.commit()
                assert rec['effective']==1 and not rec['skipped']
                assert torch.equal(w0,b.linear_a_rna.weight)==(step==0)
                logs.append(dict(step=step+1,gradients=norm,optimizer=rec))
            with h.lora.active(item.mask),torch.no_grad():
                y,t1=forward(h,item,cycles=1)
                p=copy.copy(item)
                p.x=dict(item.x)
                p.x['rna_tpl_anchor']=p.x['rna_tpl_anchor']*1.75
                v,t2=forward(h,p,cycles=1)
                assert t1['cycles'][0]['after']!=t2['cycles'][0]['after'] and not torch.equal(y[-1],v[-1])
                assert b(h.v2.template_embedder,{},None,y[-1],n_cycle=1,depth_feat=0) is y[-1]
                logs[-1]['perturbed_response']=float((y[-1]-v[-1]).abs().max())
            results[mode]=logs
    finally:
        h.bridge=old
    return save('B04',timing=results,empty_skipped=True,first_projection_unchanged=True)

@contextmanager
def ckpt_mode(h,on):
    mods=[m for m in h.v2.modules() if hasattr(m,'blocks_per_ckpt')]
    old=[m.blocks_per_ckpt for m in mods]
    try:
        if not on:
            for m in mods:
                m.blocks_per_ckpt=None
        yield
    finally:
        for v,m in zip(old,mods):
            m.blocks_per_ckpt=v

def preprobe(h,b):
    z=torch.zeros(len(b.mask),len(b.mask),256,device=h.device,requires_grad=True)
    with torch.no_grad():
        inputs=h.v2.input_embedder(b.x,inplace_safe=False,chunk_size=None)
    try:
        with MSADrawTape(len(b.x['msa']),1,'risk').intercept_cycle(0):
            t=h.v2.msa_module(b.x,z,inputs,pair_mask=None,triangle_multiplicative='torch',
                              triangle_attention='torch',inplace_safe=False,chunk_size=None)
        t.square().mean().backward()
    except RuntimeError as e:
        if not ('inplace' in str(e).lower() or 'version' in str(e).lower()):
            raise
        return dict(in_place_error=True,message=str(e)[:550])
    assert z.grad is not None and z.grad.isfinite().all()
    return dict(in_place_error=False,norm=float(z.grad.norm()))

def test05(h,b):
    vals=[]
    risk=preprobe(h,b)
    for mode in ['tri_wrapper','pair_conv']:
        bridge=br.RNATemplateBridge(h.v2.template_embedder,mode).to(h.device)
        with torch.no_grad():
            bridge.W0.weight.normal_(std=.01,generator=torch.Generator(device=h.device).manual_seed(994))
        for bf in (False,True):
            for nc in (1,2):
                gradients=[]
                outputs=[]
                for ck in (False,True):
                    bridge.zero_grad(set_to_none=True)
                    with ckpt_mode(h,ck),h.lora.active(b.mask):
                        y,tel=forward(h,b,cycles=nc,bf16=bf,grad=True,ck=ck,bridge=bridge)
                        y[-1].square().mean().backward()
                    assert [v['grad'] for v in tel['cycles']]==[False]*(nc-1)+[True]
                    gradients.append(torch.cat([p.grad.flatten() for p in bridge.parameters()]))
                    outputs.append(br.tensor_hash(y[-1]))
                assert all(torch.isfinite(v).all() and v.norm()>0 for v in gradients)
                rel=float((gradients[0]-gradients[1]).norm()/gradients[0].norm())
                assert outputs[0]==outputs[1] and rel<=(.01 if bf else 1e-5),(mode,bf,nc,rel)
                vals.append(dict(mode=mode,bf16=bf,cycles=nc,relative_l2=rel,output=outputs[0]))
    return save('B05',comparisons=vals,pre_probe=risk)


def test06(h,tr,rb,index,folder):
    from stage1a_train_refiner import move_dict_to_device
    rows=[]
    def bench(x,k,tag,depth,warm,repeat):
        n=len(x['asym_id'])
        gen=torch.Generator(device=h.device).manual_seed(9766)
        pre,post=[torch.randn(n,n,256,device=h.device,generator=gen) for _ in range(2)]
        post.requires_grad_(True)
        for mode in ['tri_wrapper','pair_conv']:
            t=h.v2.template_embedder
            b=br.RNATemplateBridge(t,mode).to(h.device)
            with torch.no_grad():
                b.W0.weight.normal_(std=.01,generator=torch.Generator(device=h.device).manual_seed(123))
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            tms=[]
            for i in range(-warm,repeat):
                b.zero_grad(set_to_none=True)
                post.grad=None
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                active=torch.cuda.memory_allocated()
                reserve=torch.cuda.memory_reserved()
                start=time.monotonic_ns()
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    y=b(t,x,pre,post,n_cycle=2,depth_feat=.5)
                torch.cuda.synchronize()
                mid=time.monotonic_ns()
                y.square().mean().backward()
                torch.cuda.synchronize()
                end=time.monotonic_ns()
                if i>=0:
                    tms.append([(mid-start)/1e6,(end-mid)/1e6,active,reserve,torch.cuda.max_memory_allocated(),torch.cuda.max_memory_reserved()])
                if k:
                    assert all(p.grad.isfinite().all() for p in b.parameters()) and b.W0.weight.grad.norm()>0
                else:
                    assert y is post and b.calls==0
                del y
            arr=np.array(tms)
            m=arr[:,2:].max(0)/2**20
            rows.append(dict(mode=mode,pdb=tag,n_token=n,n_rna=int(x['rna_tpl_token_mask'].sum()),chains=1,
                             k=k,depth=depth,active_counts=x['rna_tpl_anchor_mask'].sum(1).tolist(),
                             warmup=warm,iterations=repeat,precision='BF16 autocast, FP32 residual',
                             baseline_alloc_MiB=m[0],baseline_reserved_MiB=m[1],peak_alloc_MiB=m[2],
                             peak_reserved_MiB=m[3],extra_alloc_MiB=m[2]-m[0],extra_reserved_MiB=m[3]-m[1],
                             times_ms_p10_p50_p90=np.quantile(arr[:,:2],[.1,.5,.9],axis=0).tolist(),
                             W0_grad=float(b.W0.weight.grad.norm()) if k else 0.))
            post.grad=None
            del b
    for k in [0,1,4]:
        for record in (tr,rb):
            prep=mh.prepare(h,record,'M',index,policy=br.TemplatePolicy(keep=k or 4))
            if k==0:
                prep.x['rna_tpl_has']=False
                prep.x['rna_tpl_anchor_mask']=prep.x['rna_tpl_anchor_mask'][:0]
            else:
                assert len(prep.x['rna_tpl_blocks'][0]['slots'])==k
            bench(prep.x,k,record['pdb'],len(prep.x['msa']),3,10)
            del prep
        specs=[fx.one_spec('ACGU'*92+'A')]
        pack=fx.fixture(folder/'pressure'/str(k),specs,k=k)
        f,_=br.assemble_rna_template_for_ifd(fx.fake_ifd(specs),specs,pack,target_pdb='2abc',
                         split='Stage1C_Train',query_date='2018-04-10')
        bench(move_dict_to_device(f,h.device),k,'synthetic_pressure',1,0,1)
    return save('B06',rows=rows,manifest=index.sha256,isolated=True,ordering='forward,loss+backward',budget_GiB=24)


def finish02(h,tr,rb,ip,empty,real):
    import m2_rna_tpl_eval as ev
    rows=[]
    for b in [tr,rb]:
        off=mh.prepare(h,b,'M')
        zero=mh.prepare(h,b,'M',real)
        cases={'off':off,'zero':zero}
        if b is tr:
            drop=mh.prepare(h,tr,'M',ip,policy=br.TemplatePolicy(training=True,drop=1),draw='drop')
            drop.ctx=off.ctx
            cases.update(empty=mh.prepare(h,tr,'M',empty),drop=drop)
        opt=dict(n_cycle=1,n_sample=1,n_step=3)
        m0=ev.infer(h,b,off,reference=True,**opt)[0]
        for bf in [False,True]:
            ref=None
            for name,p in cases.items():
                y=ev.infer(h,b,p,bf16=bf,**opt)[0]
                if ref is None:
                    ref=y
                for key in ('hashes','native_inputs','diffusion','msa_tape','ranking','rank1'):
                    assert ref[key]==y[key] and (bf or m0[key]==y[key]),(name,key,b['pdb'],bf)
                assert y['trunk']['sampled_msa']==m0['trunk']['sampled_msa']
                rows.append(dict(pdb=b['pdb'],bf16=bf,state=name,hashes=y['hashes'],scores=y['ranking'],calls=y['calls'],
                                 diffusion=y['diffusion']['tape_sha256'],msa_tape=y['msa_tape'],time_s=y['elapsed_s']))
    return save('B02_full',rows=rows,original_FP32=True,real_manifest=real.sha256,
                bf16_reference='B02 layer parity with Stage1F then identical FP32 taped decode')

def test07(h,tr,rt,dv,rb,index,folder):
    import stage1g_omniv2_msa_tpl_train as sg
    import m2_rna_tpl_eval as ev
    import io
    from pathlib import Path
    old=h.bridge
    logs={}
    sm=dict(n_cycle=1,n_step=3,n_sample=1)
    frozen=[h.v2,h.adapter,h.lora,h.aux]
    before=[mh.module_sha(m)for m in frozen]
    negatives=[]
    def reject(bad,why):
        try:
            ev.paired(bad)
        except (KeyError,ValueError,AssertionError,RuntimeError):
            negatives.append(why)
        else:
            raise AssertionError('missed '+why)
    try:
        for mode in ['tri_wrapper','pair_conv']:
            print('B07',mode,flush=True)
            def fresh():
                h.bridge=br.RNATemplateBridge(h.v2.template_embedder,mode).to(h.device)
                return sg.NamedEMA(h,total=2)
            opt=fresh()
            start=mh.module_sha(h.bridge)
            initial,_=ev.predict(h,dv,index,zero=True,**sm)
            hist=[]
            for slot,b in enumerate([tr,rt]):
                seed=next(k for k in range(slot*20,slot*20+20) if not br.dropout_modes(k)[1])
                skip=next(k for k in range(slot*20,slot*20+20) if br.dropout_modes(k)[1])
                torch.manual_seed(seed)
                torch.cuda.reset_peak_memory_stats()
                t=time.perf_counter()
                empty=sg.microbatch(h,opt,b,index,draw=skip,cycles=1,diff_bs=1)
                assert not empty['active'] and empty['trace']['dropped']
                rec=sg.microbatch(h,opt,b,index,draw=seed,cycles=1,diff_bs=1)
                assert rec['active'] and rec['trace']['has'] and rec['draws']
                upd=opt.commit()
                assert upd['step']==slot+1 and upd['effective']==1
                torch.cuda.synchronize()
                hist.append(dict(rec=rec,skipped=empty,update=upd,seconds=time.perf_counter()-t,
                    allocated_MiB=torch.cuda.max_memory_allocated()/2**20,reserved_MiB=torch.cuda.max_memory_reserved()/2**20))
            trained=mh.module_sha(h.bridge)
            assert trained!=start
            with sg.ema_view(opt):
                ema=mh.module_sha(h.bridge)
                assert ema not in (start,trained)
                pure,_=ev.predict(h,dv,index,**sm)
                joint,_=ev.predict(h,rb,index,**sm)
            assert mh.module_sha(h.bridge)==trained
            for name in ['A1','M']:
                assert pure[name]['hashes']==initial[name]['hashes']
                assert pure[name+'+T']['hashes']['z']!=pure[name]['hashes']['z']
            assert joint['M+T']['hashes']['z']!=joint['M']['hashes']['z']
            path=folder/(mode+'.pt')
            digest=sg.checkpoint(h,opt,index,4,path,sm)
            path2=folder/(mode+'.copy.pt')
            path2.write_bytes(mi.verified_bytes(path,digest))
            payload=torch.load(io.BytesIO(mi.verified_bytes(path2,digest)),map_location='cpu',weights_only=False)
            opt=fresh()
            assert opt.resume(h,index,payload)==4 and opt.step==2 and mh.module_sha(h.bridge)==trained
            with sg.ema_view(opt):
                assert mh.module_sha(h.bridge)==ema
                for b,prev in [(dv,pure),(rb,joint)]:
                    row,_=ev.predict(h,b,index,reverse=True,**sm)
                    for arm,out in row.items():
                        for key in ('hashes','trace','msa_tape','diffusion','ranking','native_inputs','trunk','tpl_inputs'):
                            assert out[key]==prev[arm][key],(key,b['pdb'],arm)
            if not negatives:
                for why in ['switch','missing','template','rows','noise']:
                    mutated=copy.deepcopy(pure)
                    m=mutated['M+T']
                    if why=='switch':
                        m['calls']=0
                    if why=='missing':
                        del mutated['A1']
                    if why=='template':
                        m['native_inputs']['template_aatype']='changed'
                    if why=='rows':
                        m['trunk']['sampled_msa'][0]='changed'
                    if why=='noise':
                        m['diffusion']['eps_sha256']='changed'
                    reject(mutated,why)
            logs[mode]=dict(initial=start,online=trained,ema=ema,hist=hist,temporary_checkpoint_sha=digest,
                initial_prediction=initial,pure=pure,joint=joint,reverse_resume_identical=True)
    finally:
        h.bridge=old
    assert before==[mh.module_sha(m)for m in frozen]
    assert not any(p.grad is not None for m in frozen for p in m.parameters())
    return save('B07',modes=logs,config=sm,manifest=index.sha256,rejected=negatives,
                frozen_clean=True,frozen_hashes=before)


def training_loop(h,index,folder):
    import stage1g_omniv2_msa_tpl_train as sg
    out=folder/'cli'
    out.mkdir(parents=True)
    opts=sg.parser().parse_args(['--seed','1673','--pack',str(index.root),'--manifest-sha',index.sha256,
        '--output',str(out),'--total-steps','1','--accum','1','--diff-bs','1','--train-cycles','1',
        '--dev','2a43','--rnp-dev','3qjj','--steps','3','--samples','1','--cycles','1'])
    old=h.bridge
    try:
        h.bridge=br.RNATemplateBridge(h.v2.template_embedder).to(h.device)
        result=sg.train(h,index,opts)
        assert result==(1,1)
        records=json.loads((out/'dev000001/scored.json').read_text())
        assert set(records)=={'2a43','3qjj'}
        paired=json.loads((out/'dev000001/paired.json').read_text())
        assert len(paired['targets'])==6
        sha=(out/'step000001.sha256').read_text().split()[0]
        mi.verified_bytes(out/'step000001.pt',sha)
        names={p.name:mi.digest(p.read_bytes())for p in out.rglob('*.json')}
        return save('B07_entry',train=list(result),checkpoint=sha,temporary_reports=names,
              validation={k:list(v)for k,v in records.items()},training_seed=1673)
    finally:
        h.bridge=old

def joint_test(h,b,index):
    import stage1g_omniv2_msa_tpl_train as sg
    original=h.bridge
    snapshot={k:copy.deepcopy(getattr(h,k).state_dict())for k in ('adapter','lora','aux')}
    try:
        h.training='joint'
        for k in snapshot:
            getattr(h,k).requires_grad_(True)
        h.bridge=br.RNATemplateBridge(h.v2.template_embedder).to(h.device)
        opt=sg.NamedEMA(h,total=2)
        import random
        random.seed(100)
        torch.manual_seed(100)
        np.random.seed(100)
        off=sg.microbatch(h,opt,b,index,draw=[1673,0],cycles=1,diff_bs=1)
        assert off['active'] and not any(p.grad is not None for p in h.adapter.parameters())
        for m in opt.mods.values():
            m.zero_grad(set_to_none=True)
        opt=sg.NamedEMA(h,total=2)
        random.seed(101)
        torch.manual_seed(101)
        np.random.seed(101)
        rec=sg.microbatch(h,opt,b,index,draw=[1673,0],cycles=1,diff_bs=1)
        vals={name:sum(float(p.grad.norm())for p in m.parameters()if p.grad is not None)for name,m in opt.mods.items()}
        assert rec['active'] and all(v>0 and np.isfinite(v)for v in vals.values()),vals
        step=opt.commit()
        assert len(step['rates'])==4 and step['step']==1
        return save('B07_joint',pdb=b['pdb'],training='joint',norms=vals,step=step,rfm_dropped_seed100=True,rfm_live_seed101=True)
    finally:
        h.training='bridge_only'
        for k,sd in snapshot.items():
            m=getattr(h,k)
            m.zero_grad(set_to_none=True)
            m.load_state_dict(sd,strict=True)
            m.requires_grad_(False)
        h.bridge=original


def negative01(h):
    import types
    checks=[]
    def reject(tag,func):
        try:
            func()
        except (ValueError,RuntimeError,AttributeError,FileNotFoundError):
            checks.append(tag)
        else:
            raise AssertionError(tag+' accepted')
    t=h.v2.template_embedder
    t0=copy.copy(t)
    t0.n_blocks=1
    reject('one layer',lambda:br.RNATemplateBridge(t0))
    t1=copy.copy(t)
    t1._modules=t._modules.copy()
    t1.linear_no_bias_a=torch.nn.Linear(107,64,bias=False).requires_grad_(False)
    reject('width',lambda:br.RNATemplateBridge(t1))
    state={'module.'+k:v for k,v in h.bridge.state_dict().items()}
    reject('prefix',lambda:h.bridge.load_state_dict(state,strict=True))
    reject('fingerprint',lambda:mi.verified_bytes(mh.M1A,'0'*64))
    reject('missing file',lambda:mi.verified_bytes(mh.M1A.with_suffix('.absent'),mh.M1A_SHA))
    return save('B01_negatives',rejected=checks)

def run(h,index,folder):
    import random
    assert __debug__ and torch.are_deterministic_algorithms_enabled()
    random.seed(1003)
    torch.manual_seed(1003)
    np.random.seed(1003)
    timings={}
    def timed(label,call,*args):
        t=time.monotonic()
        call(*args)
        torch.cuda.synchronize()
        timings[label]=time.monotonic()-t
        fx.write_json(Path('checks/gpu_time.json'),timings)
    tr,rb,dv,ip,rp,dp,empty=inputs(h,folder)
    rt=mi.isolated_rnp('1xok','M1b_RNP_Train',folder,labels=True)
    prep=mh.prepare(h,tr,'M',index)
    timed('B01',test01,h)
    timed('B01_negatives',negative01,h)
    timed('determinism',nondeterminism_probe,h,prep)
    timed('B02',test02,h,tr,rb,index,index,empty)
    timed('B02_full',finish02,h,tr,rb,ip,empty,index)
    timed('B03',test03,h,rb,index,folder)
    timed('B04',test04,h,prep)
    timed('B05',test05,h,prep)
    timed('B06',test06,h,tr,rb,index,folder)
    timed('B07',test07,h,tr,rt,dv,rb,index,folder)
    timed('B07_entry',training_loop,h,index,folder)
    timed('B07_joint',joint_test,h,tr,index)
    print('ALL GPU PASS',flush=True)

def main():
    import os
    pin=os.getenv('M2_MANIFEST_SHA','51cd40c3cdc555b78384c8027bd3a8926220c1600310a4801f35bb52a43ffd60')
    index=br.RNATemplateIndex(os.environ['STEP1'],pin)
    h=mh.load_host()
    with tempfile.TemporaryDirectory(prefix='m2_complete_') as tmp:
        run(h,index,Path(tmp).resolve())

if __name__=='__main__':
    main()

