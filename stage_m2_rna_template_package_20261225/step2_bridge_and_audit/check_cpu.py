"""CPU acceptance and fault injections for the frozen M2 interface."""
import tempfile,copy,os,traceback,time
from collections import Counter
from pathlib import Path
from m2_fixtures import *
from rna_template_bridge import *
torch.set_num_threads(1)
torch.manual_seed(88)

def run(d):
    report={}
    raw='ACGU'*5
    specs=[one_spec(raw)]
    base=fake_ifd(specs)
    reg=dict(target_pdb='2abc',split='Stage1C_Train',query_date='2018-04-10')
    def load(z,**kw):
        return assemble_rna_template_for_ifd(kw.pop('base',base),kw.pop('specs',specs),z,**{**reg,**kw})
    def group(k):
        global cur
        cur=report[k]=dict(rejected={},passed=False,start=time.monotonic())
    def done(**extras):
        cur.update(passed=True,elapsed_s=time.monotonic()-cur.pop('start'),**extras)
        print('OK',list(report)[-1],len(cur['rejected']))
        write_json(Path('checks/A_in_progress.json'),report)
    def reject(name,fn,expected=None):
        try:
            fn()
        except (KeyError,ValueError,FileNotFoundError,IndexError,RuntimeError,TypeError) as ex:
            if expected and expected not in str(ex):
                raise
            cur['rejected'][name]=f'{type(ex).__name__} {ex}'[:160]
        else:
            raise AssertionError('malformed input accepted '+name)
    i=0
    def pack(m=None,**kw):
        nonlocal i
        i+=1
        return fixture(d/str(i),kw.pop('specs',specs),mutate=m,**kw)
    def bad(tag,fn,expected=None,**kw):
        reject(tag,lambda:load(pack(fn,**kw)),expected)
    group('A01')
    z=pack()
    before={k:tensor_hash(v)for k,v in base.items()}
    x,meta=load(z)
    assert x['rna_tpl_has'] and z.entries and len(z._checked)==1
    assert {k:tensor_hash(x[k])for k in base}==before
    reject('missing pin',lambda:RNATemplateIndex(z.root,''),'SHA')
    reject('self re-sign',lambda:RNATemplateIndex(z.root,'1'*64),'SHA')
    reject('duplicate key',lambda:parse('{"x":0,"x":1}'),'duplicate')
    reject('traversal',lambda:pinned(z.root,'../x',None),'path')
    (z.root/'link').symlink_to(z.root/'m2_manifest.json')
    reject('symlink',lambda:pinned(z.root,'link',z.sha256),'symlink')
    for action in ('missing','corrupt'):
        b=pack()
        p=b.root/next(iter(b.entries.values()))['npz_relpath']
        if action=='missing':
            p.rename(p.with_suffix('.off'))
        else:
            p.write_bytes(p.read_bytes()+b'x')
        reject(action,lambda:load(b),'unexpected_missing' if action=='missing' else 'SHA mismatch')
    bad('object array',lambda q,a:a.update(seq_id=a['seq_id'].astype(object)))
    bad('wrong dtype',lambda q,a:a.update(coords=a['coords'].astype('f8')))
    bad('oversize declaration',lambda q,a:q.update(K=999))
    bad('missing field',lambda q,a:a.pop('coverage'))
    done()
    group('A02')
    emp,em=load(pack(k=0))
    assert not emp['rna_tpl_has'] and emp['rna_tpl_anchor'].shape==(0,20,3)
    assert em['chains'][0]['status']=='explicit_unmapped'
    assert load(pack(k=1,high=True))[1]['chains'][0]['status']=='filtered_empty'
    for name,t,u in [('dropped',1,0),('masked_empty',0,1)]:
        a,r=load(z,policy=TemplatePolicy(training=True,drop=t,occlusion=u),draw=1)
        assert r['chains'][0]['status']==name and not a['rna_tpl_has']
    reject('wrong sequence',lambda:z.load('2abc',raw[::-1],reg['query_date']),'unexpected_missing')
    reject('wrong pdb',lambda:load(z,target_pdb='2aaa'))
    reject('wrong day',lambda:z.load('2abc',raw,'1990-01-01'),'cutoff')
    reject('wrong split',lambda:load(z,split='M1b_RNP_Dev'))
    bad('false empty',lambda q,a:q.update(status='explicit_unmapped'))
    reject('drop cannot hide corrupt file',
           lambda:load(pack(lambda q,a:q['hits'][-1].update(pdb='9bad')),
                       policy=TemplatePolicy(training=True,drop=1),draw=1),'forbidden')
    done()
    group('A03')
    bad('gaps',lambda q,a:a['mapped_mask'].__setitem__((1,3),False),'mapped')
    bad('wrong enumeration',lambda q,a:a['template_aatype'].__setitem__((1,3),25),'local6')
    bad('duplicate mapping',lambda q,a:a['template_index'].__setitem__((1,2),1))
    bad('reversed',lambda q,a:a['template_index'].__setitem__(0,a['template_index'][0,::-1]))
    bad('out of range',lambda q,a:a['template_index'].__setitem__((0,-1),81))
    bad('unknown match',lambda q,a:q['hits'][0].update(n_match=20),'hit counts')
    bad('tier substitution',lambda q,a:q['hits'][-1].update(tier='std_le95'),high=True)
    bad('canonical duplicate',lambda q,a:q['hits'][0].update(tpl_seq_sha256=q['seq_sha256']),'tier')
    bad('duplicate PDB',lambda q,a:q['hits'][3].update(pdb='z000'),'duplicate')
    reject('forbidden high training',lambda:TemplatePolicy(training=True,include_high=True))
    def eq95(q,a):
        h=q['hits'][0]
        a['template_aatype'][0]=[ALPHABET.index(c)for c in raw]
        a['template_aatype'][0,0]=5
        a['align_conf'][0]=a['cos_conf'][0]*a['map_support'][0]
        a['align_conf'][0,0]=0
        a['seq_id'][0]=.95
        h.update(seq_id=.95,n_match=19)
    assert load(pack(eq95,k=1))[0]['rna_tpl_has']
    done()
    group('A04')
    def update_date(day,q,a):
        q['hits'][4].update(release_date=day,tpl_date_sources={'pool_meta':'1970-01-01','other':day})
    assert cutoff('2020-04-29')=='2020-02-29' and cutoff('2021-11-29')=='2021-09-30'
    limit=cutoff(reg['query_date'])
    assert load(pack(lambda q,a:update_date(limit,q,a)))[0]['rna_tpl_has']
    bad('Q minus 59',lambda q,a:update_date(str(dt.date.fromisoformat(limit)+dt.timedelta(days=1)),q,a),'date')
    bad('late',lambda q,a:update_date('2021-10-01',q,a),'date')
    bad('self',lambda q,a:q['hits'][-1].update(pdb='2abc'),'forbidden')
    bad('blacklisted alias',lambda q,a:q['hits'][-1].update(pdb='9bad'),'forbidden')
    bad('bad source',lambda q,a:q['hits'][-1].update(tpl_date_sources={'pool_meta':None}),'date')
    bad('falsified earliest',lambda q,a:q['hits'][3]['tpl_date_sources'].update(extra='2023-03-01'),'date')
    done()

    group('A05')
    copies=[one_spec(raw,3,0),one_spec(raw,19,1,len(raw))]
    both=fake_ifd(copies)
    two=pack(specs=copies)
    v,info=load(two,base=both,specs=copies,policy=TemplatePolicy(training=True,drop=0),draw=43)
    assert v['rna_tpl_has'] and info['chains'][0]['used_rows']==info['chains'][1]['used_rows']
    assert torch.equal(v['rna_tpl_align_conf'][:,:20],v['rna_tpl_align_conf'][:,20:])
    expanded=one_spec('ACGXU',7,7)
    expanded.update(token_cols=[1,2,3,5,6,8,11],res_idx=[0,1,1,1,2,3,4],
                    center_atom_names=["C1'","P","C1'","N1","C1'","C1'","C1'"],entity_id='3')
    expanded['index_sha256']=index_digest(expanded['token_cols'],expanded['res_idx'])
    rnp=fake_ifd([expanded],N=13)
    rpack=pack(specs=[expanded],k=2)
    rb,_=load(rpack,specs=[expanded],base=rnp)
    assert rb['rna_tpl_anchor_mask'][:,3].any()
    assert not rb['rna_tpl_anchor_mask'][:,[0,2,4,5,7,8,9,10,12]].any()
    no=copy.deepcopy(expanded)
    no['center_atom_names'][2]="P"
    assert not load(pack(specs=[no],k=2),specs=[no],base=rnp)[0]['rna_tpl_anchor_mask'][:,3].any()
    badv=copy.deepcopy(expanded)
    badv['token_cols'][1]=4
    reject('RNP off by one',lambda:load(rpack,specs=[badv],base=rnp))
    reject('missing copy',lambda:load(two,specs=copies[:1],base=both))
    reject('permuted copies',lambda:load(two,specs=copies[::-1],base=both))
    for key in ('asym_id','residue_index','distogram_rep_atom_mask','atom_to_token_idx','restype'):
        wrong=copy.deepcopy(base)
        wrong[key][0]=0 if key not in ('atom_to_token_idx','residue_index')else 7
        reject('bad '+key,lambda:load(z,base=wrong))
    more=dict(base)
    more['atom_to_token_idx']=torch.cat([base['atom_to_token_idx'],torch.tensor([1])])
    more['is_rna']=torch.cat([base['is_rna'],torch.tensor([False])])
    more['distogram_rep_atom_mask']=torch.cat([base['distogram_rep_atom_mask'],torch.tensor([False])])
    reject('mixed atom',lambda:load(z,base=more))
    done()
    group('A06')
    b=x['rna_tpl_blocks'][0]
    f,D=features111(x,0,b)
    assert f.shape==(20,20,111) and torch.isfinite(f).all()
    assert not f[~D].any() and D[1,2] and not D[0].any()
    p=copy.deepcopy(x)
    rot=torch.tensor([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]])
    for key in ['anchor','origin']:
        p['rna_tpl_'+key]=p['rna_tpl_'+key]@rot+torch.tensor([8.,4.,-1.])
    p['rna_tpl_axes']=p['rna_tpl_axes']@rot
    rotated=features111(p,0,b)[0]
    error=(rotated-f).abs().max().item()
    assert error<1e-5,error
    p=copy.deepcopy(x)
    p['rna_tpl_anchor'][0,2]=float('nan')
    p['rna_tpl_origin'][0,3]=float('inf')
    p['rna_tpl_align_conf'][0,6]=0.
    badf,bd=features111(p,0,b)
    assert torch.isfinite(badf).all() and not badf[[2,6]].any() and not badf[:,[2,6]].any()
    assert not badf[3,:,104:108].any() and bd[3,1]
    zero=np.zeros((1,3),np.float32)
    assert not frame_from_points(zero,zero,zero,np.ones(1,bool))[1].any()
    assert not frame_from_points(zero,zero+1,zero+2,np.ones(1,bool))[1].any()
    for src in (2,3):
        def alt(q,a):
            a['coords'][0,:,0]=0
            a['atom_mask'][0,:,0]=False
            a['frame_source'][0]=src
        assert load(pack(alt))[0]['rna_tpl_frame_mask'][0,1]
    bp=copy.deepcopy(x)
    bp['rna_tpl_anchor'][0,1]=0
    bp['rna_tpl_anchor'][0,2]=torch.tensor([3.25,0.,0.])
    bp['rna_tpl_anchor'][0,3]=torch.tensor([4.5,0.,0.])
    bf=features111(bp,0,b)[0]
    assert not bf[1,2,:39].any() and bf[1,3,0]==1 and bf[1,3,:39].sum()==1
    bad('NaN observed',lambda q,a:a['coords'].__setitem__((0,1,2),np.nan),'nonfinite')
    bad('confidence >1',lambda q,a:a['align_conf'].__setitem__((0,2),1.1),'bounds')
    bad('hidden missing',lambda q,a:a['atom_mask'].__setitem__((0,1,2),False),'imputed')
    bad('left hand',lambda q,a:a['frame_axes'].__setitem__((0,1,2),-a['frame_axes'][0,1,2]),'handed')
    bad('transpose axes',lambda q,a:a['frame_axes'].__setitem__((0,1),a['frame_axes'][0,1].T.copy()),'convention')
    bad('swap ref',lambda q,a:a['frame_axes'].__setitem__((0,1),a['frame_axes'][0,1][[1,0,2]]*np.array([[1], [1], [-1]])))
    done(rotation_error=error)
    group('A07')
    from protenix.model.modules.pairformer import TemplateEmbedder
    t=TemplateEmbedder(n_blocks=2,c=64,c_z=256,hidden_scale_up=True).eval().requires_grad_(False)
    active=torch.where(D.diagonal())[0]
    ij=active[:,None],active[None,:]
    data=f[ij]
    ref={'template_distogram':data[None,:,:,:39],'template_pseudo_beta_mask':data[None,:,:,39],
         'template_unit_vector':data[None,:,:,104:107],'template_backbone_frame_mask':data[None,:,:,107],
         'template_aatype':x['rna_tpl_aatype'][0,active][None],'asym_id':base['asym_id'][active]}
    captured=[]
    handle=t.linear_no_bias_a.register_forward_pre_hook(lambda m,args:captured.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            t(ref,torch.zeros(len(active),len(active),256))
    finally:
        handle.remove()
    assert torch.equal(data[...,:108],captured[0])
    assert torch.equal(data[...,108],x['rna_tpl_align_conf'][0,active,None]*x['rna_tpl_align_conf'][0,None,active])
    for a1,a2 in [(40,72),(0,1)]:
        corrupted=data[...,:108].clone()
        size=32 if a1==40 else 1
        corrupted[...,a1:a1+size]=data[...,a2:a2+size]
        reject('column test '+str(a1),lambda:check(torch.equal(captured[0],corrupted),'column order'))
    done(verified_columns=108)
    group('A08')
    assert all(x[k] is base[k] and tensor_hash(base[k])==before[k] for k in before)
    assert all(rb[k] is rnp[k]for k in rnp)
    reject('stale',lambda:load(z,base=x),'stale')
    load(z)[0]['rna_tpl_align_conf'].zero_()
    assert load(z)[0]['rna_tpl_align_conf'].any()
    reject('RNP through pure',lambda:load(rpack,base=base,specs=specs))
    changed=dict(rnp,template_aatype=rnp['template_aatype'].clone()+1)
    reject('overwritten protein',lambda:check(tensor_hash(changed['template_aatype'])==tensor_hash(rb['template_aatype']),'protein'))
    done()

    group('A09')
    state=torch.get_rng_state()
    counts=Counter()
    K=Counter()
    occ=0
    q=next(iter(z.entries.values()))
    p=TemplatePolicy(training=True)
    n=24000
    for i in range(n):
        mode,drop=dropout_modes(i)
        counts[mode+('_' if drop else '+T')]+=1
        rows,mask=choose_rows(q,p,i)
        K[len(rows)]+=1
        occ+=int(mask.sum())
        assert rows==sorted(set(rows)) and 1<=len(rows)<=4
    assert torch.equal(state,torch.get_rng_state())
    for key,prob in {'M+T':.3575,'M_':.2925,'A1+T':.1925,'A1_':.1575}.items():
        assert abs(counts[key]/n-prob)<.014
    assert max(abs(K[k]/n-.25)for k in range(1,5))<.014 and abs(occ/(20*n)-.15)<.008
    assert load(z,policy=p,draw=11)[1]==load(z,policy=p,draw=11)[1]
    high=load(pack(k=6,high=True))[0]
    assert torch.equal(x['rna_tpl_anchor'],high['rna_tpl_anchor'])
    assert not choose_rows(q,TemplatePolicy(),0)[1].any()
    reject('no seed',lambda:load(z,policy=p))
    from m0_rna_msa_eval import MSADrawTape
    t1=MSADrawTape(8,3,'a')
    t2=MSADrawTape(8,3,'a')
    assert t1.tape_sha256==t2.tape_sha256
    reject('changed tape',lambda:check(t1.tape_sha256==MSADrawTape(8,3,'x').tape_sha256,'tape'))
    done(eligible=n,counts=dict(counts),K=dict(K),residue_drop_fraction=occ/(20*n))
    group('A10')
    from audit_step1_pack import ledger_guard
    pool=[dict(row=i,pdb=f'z{i:03d}',length=20,release_date='2019-01-01'if i<8 else '1988-02-14')for i in range(10)]
    deny={'z009'}
    rec={k:[8]for k in ('eligible_rows','nominations','normalization','medoid','scored','top')}
    assert ledger_guard(q,pool,deny,rec)==[8]
    for k in rec:
        forged={**rec,k:[]if k=='eligible_rows' else[1,8]}
        reject('late entry '+k,lambda:ledger_guard(q,pool,deny,forged))
    bad('ranking order',lambda q,a:q['hits'][2].update(rank=1))
    bad('wrong tier rank',lambda q,a:q['hits'][3].update(tier_rank=2))
    done()
    assert len(report)==10
    write_json(Path('checks/A.json'),report)
    return report

if __name__=='__main__':
    Path('checks').mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='m2a_') as tmp:
        run(Path(tmp))

