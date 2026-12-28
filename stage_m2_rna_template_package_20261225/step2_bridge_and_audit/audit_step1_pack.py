"""Independent offline verifier. Does not import the producer, ranker, or training loader."""
from __future__ import annotations
from pathlib import Path
import argparse, hashlib, json, datetime as dt, re, io
from collections import Counter,defaultdict
import numpy as np

def must(cond,reason):
    if not cond:
        raise ValueError(reason)

def digest(buf):
    return hashlib.sha256(buf).hexdigest()

def limit(qdate):
    day=dt.date.fromisoformat(qdate)
    return min(dt.date(2021,9,30), day-dt.timedelta(days=60)).isoformat()

def eligible(rows,query,deny):
    """Return pre-nomination eligibility. Preserve original pool row numbers."""
    q=query['target_pdb'].lower()
    l=query['L']
    bound=limit(query['query_date'])
    must(bound==query['query_cutoff'],'query cutoff')
    return [r['row'] for r in rows if r['pdb']!=q and r['pdb'] not in deny
            and r['release_date']<=bound and 2*r['length']>=l and r['length']<=2*l]

def ledger_guard(q,pool,deny,record):
    valid=eligible(pool,q,deny)
    must(record['eligible_rows']==valid,'pre-truncation universe mismatch')
    for name in ('nominations','normalization','medoid','scored','top'):
        ids=record[name]
        must(len(ids)==len(set(ids)) and set(ids)<=set(valid),'invalid '+name)
    must(set(record['top'])<=set(record['scored']),'unscored top')
    return valid


import os,sys,time,tempfile,copy
PIN='51cd40c3cdc555b78384c8027bd3a8926220c1600310a4801f35bb52a43ffd60'
SPEC='88e92019a010d9034312550358a30e1be194ade49c61cd65383311b1ea0a3133'
D='2021-09-30'
def strict(pairs):
    out={}
    for key,value in pairs:
        must(key not in out,'duplicate JSON key '+key)
        out[key]=value
    return out

def rawfile(root,name,pin):
    p=root/name
    must(not Path(name).is_absolute() and '..'not in Path(name).parts and p.resolve()==p and p.is_relative_to(root),'path escape')
    buf=p.read_bytes()
    must(digest(buf)==pin,'digest mismatch '+name)
    return buf

def decode(buf):
    return json.loads(buf,object_pairs_hook=strict)

def unpack(buf):
    with np.load(io.BytesIO(buf),allow_pickle=False) as arc:
        must(len(set(arc.files))==len(arc.files),'duplicate NPZ key')
        out={k:arc[k] for k in arc.files}
    for k,x in out.items():
        must(x.dtype.kind in 'biuf' and x.flags.c_contiguous and np.isfinite(x).all(),'NPZ nonfinite '+k)
    return out

def same(a,b,why):
    must(np.array_equal(a,b),why)

def close(a,b,why,eps=1e-6):
    a,b=np.asarray(a),np.asarray(b)
    must(a.shape==b.shape,'shape '+why)
    err=float(np.max(np.abs(a-b),initial=0))
    if err>eps:
        ix=np.unravel_index(np.argmax(np.abs(a-b)),a.shape)
        raise ValueError((why,err,ix,a[ix],b[ix]))
    return err

def frames(xyz):
    ok=np.isfinite(xyz).all(-1)
    src=np.zeros(len(xyz),int)
    ref=np.full_like(xyz[:,0],np.nan)
    for col,code in [(5,3),(4,2),(0,1)]:
        src[ok[:,col]]=code
        ref[ok[:,col]]=xyz[ok[:,col],col]
    origin=xyz[:,1].astype('d')
    first=ref-origin
    second=xyz[:,2]-origin
    a=np.linalg.norm(first,axis=1)
    first/=np.maximum(a[:,None],1e-6)
    second-=np.einsum('ij,ij->i',first,second)[:,None]*first
    b=np.linalg.norm(second,axis=1)
    second/=np.maximum(b[:,None],1e-6)
    E=np.stack([first,second,np.cross(first,second)],axis=1)
    valid=(src>0)&(a>1e-6)&(b>1e-6)&ok[:,1]&ok[:,2]
    close(E[valid]@E[valid].transpose(0,2,1),np.repeat(np.eye(3)[None],valid.sum(),0),'orthogonal')
    must(np.all(np.linalg.det(E[valid])>.999999),'chirality')
    E[~valid]=0
    origin[~valid]=0
    src[~valid]=0
    return origin,E,valid,src

def geometry(q,hit,arr,idx,pool,reg,xyz,maps,cosine,score,dates):
    t=pool[hit['pool_row']]
    r=reg[t['row']]
    seq=q['seq']
    m=maps[-1].astype('<i4')
    mask=m>=0
    match=np.flatnonzero(mask)
    a={k:v[idx]for k,v in arr.items()}
    same(a['template_index'],m,'index shift')
    same(a['mapped_mask'],mask,'mapping mask')
    types=np.array([0 if k<0 else '-ACGUN'.index(t['seq'][k])for k in m])
    same(a['template_aatype'],types,'base order')
    points=np.full((len(seq),6,3),np.nan,np.float32)
    points[mask]=xyz[r['offset']+m[mask]]
    atoms=np.isfinite(points[:,:4]).all(-1)
    same(a['atom_mask'],atoms,'imputation or missing point')
    same(a['coords'],np.nan_to_num(points[:,:4]),'source coordinates')
    origin,E,valid,src=frames(points)
    same(a['frame_source'],src,'reference atom')
    same(a['frame_mask'],valid,'frame mask')
    same(a['frame_origin'],origin,'frame origin')
    err=close(E,a['frame_axes'],'frame axes')
    window=((maps==m)&mask).sum(0)
    cum=np.pad(window,2)
    agree=np.convolve(cum,np.ones(5),mode='valid')/(4*np.convolve(np.pad(np.ones(len(seq)),2),np.ones(5),mode='valid'))
    cc=np.where(mask,np.clip(.5+.5*cosine,0,1),0)
    good=atoms[:,2]&(types!=5)&(np.array(list(seq))!='N')
    align=np.where(good,cc*agree,0)
    close(a['cos_conf'],cc,'cosine',3.e-6)
    close(a['map_support'],agree,'support')
    close(a['align_conf'],align,'alignment',3.e-6)
    nm=sum(seq[i]==t['seq'][m[i]]!='N' for i in match)
    direct=int(atoms[:,2].sum())
    high=20*nm>19*len(match) or t['seq']==seq
    meta=dict(row=idx,rank=idx+1,tier='high_id'if high else 'std_le95',pdb=t['pdb'],
          template_id=t['template_id'],auth_chain=t['chain_id'],entity_id=r['entity_id'],label_chain=r['label_chain'],
          tpl_len=t['length'],model=r['model'],tpl_seq_sha256=t['seq_sha256'],tpl_raw_seq_sha256=t['raw_seq_sha256'],
          release_date=t['release_date'],tpl_date_sources=dates[t['pdb']]['tpl_date_sources'],source_digest=r['cif_sha256'],
          mapping_digest=digest(m.tobytes()),n_direct=direct,n_aligned=len(match),n_match=nm,n_usable=int((align>0).sum()))
    for k,v in meta.items():
        must(hit[k]==v,'registry mismatch '+k)
    for k,v in dict(seq_id=nm/len(match),coverage=direct/len(seq),align_coverage=len(match)/len(seq),t3_score=score).items():
        close(hit[k],v,'metadata '+k,1e-8)
        close(a[k],np.float32(v),'disk '+k)
    stat=dict(hits=1,aligned=len(match),matches=nm,positions=len(seq),direct=direct,gaps=int((~mask).sum()),
              missing_P=int((mask&~atoms[:,0]).sum()),sugar_only=int((atoms[:,2]&~atoms[:,0]&~atoms[:,3]).sum()),
              missing_frames=int((mask&~valid).sum()),P=int((src==1).sum()),O5=int((src==2).sum()),C3=int((src==3).sum()),
              unknown=int((types==5).sum()),high=int(high),same_seq=int(t['seq']==seq),usable=meta['n_usable'])
    return stat,err

def rerank(e,js,q,tab,tiers,usable,score,ledger):
    decision=np.ones(len(js),'u1')
    rank=np.zeros(len(js),'i4')
    chosen=[]
    nominees=[]
    nomrank=[]
    nomtier=[]
    prior=set()
    for tier,cap,name in [(1,8,'std_le95'),(2,4,'high_id')]:
        order=np.flatnonzero(tiers==tier)
        order=order[np.lexsort((js[order],-score[order]))]
        accepted=[]
        ids=set()
        seqs=set()
        for k,ix in enumerate(order,1):
            j=int(js[ix])
            t=tab[j]
            p,u=t['pdb'],t['seq']
            rank[ix]=k
            code=(2 if usable[ix]<2 else 7 if p in prior else 3 if p in ids else 4 if u in seqs else 5 if len(accepted)>=20 else 6)
            decision[ix]=code
            if code==6:
                accepted.append(ix)
                ids.add(p)
                seqs.add(u)
        selected=js[accepted].tolist()
        must(selected==ledger[name],'nomination mismatch '+name)
        start=len(nominees)
        nominees+=selected
        nomtier.extend([tier]*len(selected))
        order=sorted(range(len(selected)),key=lambda k:(-e['scores'][start+k],k))
        nomrank+=list(np.argsort(order)+1)
        for pos in order[:cap]:
            j=selected[pos]
            chosen.append(j)
            prior.add(tab[j]['pdb'])
            decision[accepted[pos]]=0
    for label,v in dict(nominated_rows=nominees,nominated_rank=nomrank,nominated_tier=nomtier,
             decision=decision,retrieval_rank=rank,selected_rows=chosen).items():
        same(e[label],v,label)
    for name in ('nominations','normalization','medoid','scored'):
        same(ledger[name],nominees,'cross-tier contamination '+name)
    same(ledger['top'],chosen,'top list mismatch')
    must([h['pool_row']for h in q['hits']]==chosen and q['K']==len(chosen) and
         q['status']==('mapped'if chosen else'explicit_unmapped'),'selection/empty mismatch')
    must(q['reason']==(None if chosen else 'no_eligible_template' if not len(js) else 'no_usable_pair'),'unmapped reason')
    return nominees,chosen


class Replay:
    def __init__(self,root,doc):
        from audit_rank import Align
        self.root=root
        self.doc=doc
        def load(name):
            return decode(rawfile(root,name,doc['artifact_sha256'][name]))
        self.pool=p=load('meta/input_pool.json')
        self.dates=load('meta/tpl_dates.json')
        self.denied=set(load('meta/deny.json')['GLOBAL_RNA_DENY'])
        self.reg=r={x['row']:x for x in load('pool/registry.json')}
        must(set(r)=={t['row']for t in p if not t['excluded']},'registry universe')
        self.xyz=np.load(root/'pool/observed.npy',allow_pickle=False)
        self.length=np.array([a['length']for a in p])
        self.pdb=np.array([a['pdb']for a in p])
        self.release=np.array([a['release_date']for a in p])
        self.base=np.zeros(len(p),'u2')
        self.chars=np.zeros((len(p),738),'u1')
        self.observed=np.zeros((len(p),738),bool)
        self.seq=load('meta/sequences.json')
        self.uid={s:i for i,s in enumerate(self.seq)}
        self.byrow=np.array([self.uid.get(t['seq'],-1)for t in p])
        for i,t in enumerate(p):
            for z,v in enumerate(['GLOBAL_RNA_DENY','global_date','length_gt738','alphabet']):
                if v in t['excluded']:
                    self.base[i]|=1<<z
            if i not in r:
                continue
            if r[i]['reject']:
                self.base[i]|=128
                continue
            n=t['length']
            start=r[i]['offset']
            self.observed[i,:n]=np.isfinite(self.xyz[start:start+n,2,0])
            self.chars[i,:n]=np.frombuffer(t['seq'].encode(),'u1')
        self.model=load('reranker_refit/pairridge.json')
        self.grid=load('reranker_refit/grid.json')['choice']
        self.mono=load('prior/mono_target.json')
        must(self.mono['context']=='pure_mono' and self.mono['sha256']=='16da9b559f25122794d687605f11d9274ab95ef7b425d2999a906f4e30666b18' and
             set(self.mono['records'])=={q['seq_sha256']for q in doc['entries']},'2D prior identity')
        self.rf=load('prior/rfam_pp.json')['hits']
        with np.load(root/'prior/ri_pool.npz',allow_pickle=False)as f:
            self.means=f['means']
            self.maxes=f['maxes']
            self.off=f['off']
        same(np.diff(self.off),list(map(len,self.seq)),'prior offsets')
        emb=np.load(root/'prior/ri.npy',allow_pickle=False).astype('f')
        must(emb.shape==(int(self.off[-1]),1280) and np.isfinite(emb).all(),'embedding shape')
        emb/=np.linalg.norm(emb,axis=1,keepdims=True).clip(min=1.e-10)
        self.emb=[emb[a:b]for a,b in zip(self.off,self.off[1:])]
        self.dp=Align()
        self.err=defaultdict(float)

    def check_universe(self,q,e,log):
        from audit_rank import evidence_pp
        cutoff=limit(q['query_date'])
        s=q['seq'].encode()
        n=len(s)
        must(q['query_cutoff']==cutoff==log['query_cutoff'] and q['key']==log['key'],'query ledger')
        flags=self.base.copy()
        flags[self.pdb==q['target_pdb']]|=16
        flags[self.release>cutoff]|=32
        flags[(2*self.length<n)|(self.length>2*n)]|=64
        same(flags,e['reasons'],'rejection codes changed')
        allrows=np.flatnonzero((flags&119)==0)
        js=np.flatnonzero(flags==0)
        for key,expected in [('eligible_rows',allrows),('retrieval_rows',js)]:
            same(log[key],expected,'ledger '+key)
            same(e[key],expected,key)
        m=e['pair_map']
        must(m.shape==(len(js),n) and np.all((m>=-1)&(m<self.length[js,None])),'mapping bounds')
        good=m>=0
        prior=np.maximum.accumulate(m,axis=1)
        must(np.all((~good[:,1:])|(m[:,1:]>prior[:,:-1])),'nonmonotone alignment')
        classes=self.chars[js[:,None],m]
        query=np.frombuffer(s,dtype='u1')
        matched=(classes==query)&(query!=78)&good
        active=self.observed[js[:,None],m]&good
        nm,na=matched.sum(1),good.sum(1)
        usable=(active&(classes!=78)&(query!=78)).sum(1)
        uq=self.uid[q['seq']]
        ut=self.byrow[js]
        tier=np.where(na==0,0,np.where((20*nm<=19*na)&(ut!=uq),1,2))
        for k,val in dict(n_aligned=na,n_match=nm,n_direct=active.sum(1),n_usable=usable,tier=tier).items():
            same(e[k],val,'candidate '+k)
        uniques,inv=np.unique(ut,return_inverse=True)
        nw=[self.dp.nw(s,self.seq[i].encode())for i in uniques]
        sim=((self.means[uniques]*self.means[uq]).sum(1)+(self.maxes[uniques]*self.maxes[uq]).sum(1))*.5
        pp=[evidence_pp(uq,i,self.rf)for i in uniques]
        vals=np.column_stack([nw,sim,pp])[inv]
        close(vals,e['components'],'independent retrieval evidence',1e-7)
        raw=vals[:,0]+self.grid['pool']*(vals[:,1]-.5)+self.grid['family']*vals[:,2]-.06*np.abs(np.log(self.length[js]/n))
        close(e['retrieval'],raw,'retrieval order',1.e-8)
        ridge=np.asarray(self.model['coef'])/np.asarray(self.model['std'])
        close(e['scores'],e['feature_values']@ridge,'PairRidge replay',1e-10)
        nominees,chosen=rerank(e,js,q,self.pool,tier,usable,raw,log)
        c=dict(eligible=len(allrows),retrieval=len(js),std=int((tier==1).sum()),high=int((tier==2).sum()),
               no_alignment=int((tier==0).sum()),nominated_std=len(log['std_le95']),nominated_high=len(log['high_id']))
        must(c==q['counts'],'funnel')
        return {int(j):k for k,j in enumerate(js)},nominees,chosen

    def nominated(self,q,e,js,nominees):
        from audit_rank import stems,recompute_views,evidence_pp,medoids
        seq=q['seq'].encode()
        uq=self.uid[q['seq']]
        n=len(seq)
        key=q['seq_sha256']
        meta=self.mono['records'][key]
        must(meta['L']==n,'prior length')
        with np.load(io.BytesIO(rawfile(self.root,'prior/mono/'+key+'.npz',meta['sha256'])),allow_pickle=False) as f:
            x,y=f['ts'].astype('f'),f['vienna'].astype('f')
        must(x.shape==y.shape==(n,n)and np.isfinite(x).all()and np.isfinite(y).all(),'prior values')
        mat=self.grid['alpha']*x+(1-self.grid['alpha'])*y
        i,j=np.where(np.triu(mat,4)>=.15)
        order=np.argsort(-mat[i,j])[:2*n]
        a,b=i[order],j[order]
        w=mat[a,b]
        blocks=stems(zip(a.tolist(),b.tolist(),w.tolist()))
        cached={}
        views=[]
        features=[]
        for pos,k in enumerate(nominees):
            t=self.pool[k]
            u=self.byrow[k]
            ts=t['seq'].encode()
            pp=np.zeros((n,len(ts)),np.float32)
            evidence_pp(uq,u,self.rf,pp)
            r=self.reg[k]
            c1=self.xyz[r['offset']:r['offset']+len(ts),2]
            maps,dots,sk,adj=recompute_views(self.dp,self.grid,seq,ts,self.emb[uq],self.emb[u],pp,(a,b,w),blocks,c1,r['bp_cww'])
            same(maps,e['four_maps'][pos],'4-view replay pool row '+str(k))
            m=maps[3]
            ix=js[k]
            same(m,e['pair_map'][ix],'final alignment')
            ok=np.where(m>=0)[0]
            cos=np.zeros(n,'f')
            cos[ok]=dots[ok,m[ok]]
            self.maximum('cosine',close(cos,e['raw_cos'][pos],'embedding cosine',2e-6))
            cached[k]=(maps,cos,float(e['scores'][pos]))
            coords=np.full((n,3),np.nan,'f')
            coords[ok]=c1[m[ok]]
            views.append(coords)
            obs=np.isfinite(coords[:,0])
            contacts=(m[a]>=0)&(m[b]>=0)
            length=np.linalg.norm(coords[a]-coords[b],axis=1)
            near=np.isfinite(length)
            steps=np.linalg.norm(np.diff(coords,axis=0),axis=1)
            den=max(1e-8,float(w.sum()))
            features.append([e['components'][ix,0],float(e['n_match'][ix])/len(ok),obs.mean(),cos[ok].mean(),
                             pp[ok,m[ok]].sum()/n,(w[near]@np.exp(-((length[near]-10.5)/3.5)**2))/den,
                             (w@(adj[m[a],m[b]]&contacts))/den,(w@((length>18)|(length<5)))/den,sk,
                             (w@contacts)/den,min(n,len(ts))/max(n,len(ts)),(np.diff(np.r_[-1,np.where(obs)[0],n]).max()-1)/n,
                             ((steps>9)|(steps<3)).sum()/max(1,np.isfinite(steps).sum()),r['n_direct']/len(ts),0.])
        if features:
            fv=np.array(features)
            for tag in (1,2):
                rows=e['nominated_tier']==tag
                if rows.any():
                    fv[rows,-1]=medoids(np.asarray(views,dtype='d')[rows])
            self.maximum('features',close(fv,e['feature_values'],'independent 15 features',3.e-6))
            self.maximum('score',close((fv/np.array(self.model['std']))@self.model['coef'],e['scores'],'rerank rederived',3.e-6))
        return cached

    def maximum(self,name,value):
        self.err[name]=max(self.err[name],value)

    def inspect(self,q,root=None):
        root=root or self.root
        raw=rawfile(root,q['npz_relpath'],q['npz_sha256'])
        must(len(raw)==q['size'],'size mismatch')
        disk=unpack(raw)
        k,n=q['K'],q['L']
        shape={'template_index':('i4',()),'mapped_mask':('?',()),'template_aatype':('u1',()),'coords':('f4',(4,3)),
               'atom_mask':('?',(4,)),'frame_origin':('f4',(3,)),'frame_axes':('f4',(3,3)),'frame_mask':('?',()),
               'frame_source':('u1',()),'cos_conf':('f4',()),'map_support':('f4',()),'align_conf':('f4',())}
        header={'seq_id','coverage','align_coverage','t3_score'}
        must(set(disk)==set(shape)|header,'archive field whitelist')
        for name,x in disk.items():
            dtype,extra=shape.get(name,('f4',()))
            must(x.dtype==np.dtype(dtype).newbyteorder('<')and x.shape==((k,)if name in header else(k,n)+extra),'layout '+name)
        ledger=decode(rawfile(root,q['eligibility_ledger'],q['ledger_sha256']))
        must(ledger['evidence_sha256']==q['evidence_sha256'] and ledger['evidence_relpath']==q['evidence_relpath'] and
             ledger['lock_sha256']==self.doc['refit_lock_sha256'],'evidence binding')
        e=unpack(rawfile(root,q['evidence_relpath'],q['evidence_sha256']))
        must(set(e)==set(('reasons pair_map n_aligned n_match n_direct n_usable tier components retrieval decision '
             'retrieval_rank nominated_rows nominated_tier nominated_rank feature_values scores four_maps raw_cos '
             'selected_rows retrieval_rows eligible_rows').split()),'score whitelist')
        js,nominees,chosen=self.check_universe(q,e,ledger)
        cache=self.nominated(q,e,js,nominees)
        totals=Counter(keys=1,eligible=len(e['eligible_rows']),retrieval=len(js),nominated=len(nominees),empty=int(not k))
        for row,(u,h)in enumerate(zip(chosen,q['hits'])):
            maps,cos,score=cache[u]
            rank=nominees.index(u)
            must(h['tier_rank']==e['nominated_rank'][rank] and h['retrieval_rank']==e['retrieval_rank'][js[u]]
                 and h['retrieval_score']==e['retrieval'][js[u]],'rank or retrieval')
            stat,err=geometry(q,h,disk,row,self.pool,self.reg,self.xyz,maps,cos,score,self.dates)
            self.maximum('frame',err)
            totals.update(stat)
        must(q['n_high']==totals['high'] and q['n_std']==k-totals['high'],'tier counts')
        direct=disk['align_conf'][:min(q['n_std'],4)]>0
        return dict(key=q['key'],totals=dict(totals),selected=chosen,
                  effective_positions=int(np.count_nonzero(direct.any(0))),
                  effective_pairs=int((direct[:,:,None]&direct[:,None,:]).any(0).sum()),reason=q['reason'])


def tamper(a,targets,out):
    # Isolated copy of a Dev NPZ. Re-sign the copy and manifest, keeping independent upstream evidence fixed.
    from audit_bindings import check_binding
    q=next(q for q in targets if q['n_std']==8 and q['target_pdb']=='2a43')
    failures={}
    def must_fail(name,fn,expected):
        try:
            fn()
        except ValueError as err:
            must(expected in str(err),name+' wrong rejection '+str(err))
            failures[name]=str(err)
        else:
            raise AssertionError('accepted '+name)
    with tempfile.TemporaryDirectory(prefix='tamper_',dir=out)as d:
        tmp=Path(d).resolve()
        for field in ['npz_relpath','eligibility_ledger','evidence_relpath']:
            path=tmp/q[field]
            path.parent.mkdir(exist_ok=True,parents=True)
            path.write_bytes((a.root/q[field]).read_bytes())
        path=tmp/q['npz_relpath']
        original=path.read_bytes()
        path.write_bytes(bytes([original[0]^1])+original[1:])
        must_fail('unsigned_corruption',lambda:a.inspect(q,tmp),'digest mismatch')
        def resign(tag,why):
            v=copy.deepcopy(q)
            arr=unpack(original)
            h=v['hits'][5]
            if tag=='late':
                h['release_date']='2024-01-01'
                h['tpl_date_sources']={'pool_meta':'2024-01-01'}
            elif tag=='self':
                h['pdb']=q['target_pdb']
            elif tag=='shift':
                row=arr['template_index'][5]
                row[row>=0]+=1
                h['mapping_digest']=digest(row.tobytes())
            elif tag=='imputation':
                mask=arr['atom_mask']
                pos=np.argwhere(~mask[4:])
                if len(pos):
                    k,i,j=pos[0]
                    mask[k+4,i,j]=True
                    arr['coords'][k+4,i,j]=1.
                else:
                    arr['coords'][5,0,0]+=1.
                    why='source coordinates'
            elif tag=='false_empty':
                arr={k:x[:0]for k,x in arr.items()}
                v.update(K=0,hits=[],status='explicit_unmapped',reason='no_usable_pair',n_std=0,n_high=0)
            elif tag=='axes':
                arr['frame_axes'][5]=arr['frame_axes'][5].swapaxes(-2,-1)
            elif tag=='score':
                h['t3_score']+=.25
                arr['t3_score'][5]=h['t3_score']
            np.savez(path,**arr)
            v['npz_sha256']=digest(path.read_bytes())
            v['size']=path.stat().st_size
            payload=json.dumps(v).encode()
            (tmp/'resigned.json').write_bytes(payload)
            fresh=decode(rawfile(tmp,'resigned.json',digest(payload)))
            must_fail(tag,lambda:a.inspect(fresh,tmp),why)
        for name,why in [('late','release_date'),('self','pdb'),('shift','index shift'),('imputation','imputation'),
                         ('false_empty','selection/empty'),('axes','frame axes'),('score','metadata t3_score')]:
            resign(name,why)
        changed=[dict(split='Stage1C_Train',tag_or_pdb='2a43',target_pdb='2a43',copies=[])]
        expected={('Stage1C_Dev36','2a43'):('2a43',[])}
        payload=json.dumps(changed).encode()
        (tmp/'splits.json').write_bytes(payload)
        fresh=decode(rawfile(tmp,'splits.json',digest(payload)))
        must_fail('split_collision',lambda:check_binding(fresh,expected,{},{}),'split/key')
    result=dict(passed=True,key=q['key'],failures=failures,manifest=a.doc.get('spec_sha256'))
    (out/'C4.json').write_text(json.dumps(result,indent=2)+'\n')
    print('C4 rejections',len(failures),flush=True)

def package(root,manifest):
    doc=decode(rawfile(root,'m2_manifest.json',manifest))
    for k,v in dict(spec_sha256=SPEC,schema_version='m2_v1',residue_vocab='local6',distance_anchor="C1'",
                    base_kind='N9_N1',frame_convention='ref_then_c1',axes_layout='rows').items():
        must(doc[k]==v,'version '+k)
    keys={q['key']for q in doc['entries']}
    must(len(keys)==len(doc['entries'])==964,'duplicate/missing query')
    for folder,suffix in [('npz','.npz'),('evidence','.npz'),('eligibility_ledger','.json')]:
        must({p.name for p in (root/folder).iterdir()}=={k+suffix for k in keys},'orphan or absent '+folder)
    for name,pin in doc['artifact_sha256'].items():
        rawfile(root,name,pin)
    for name,pin in decode((root/'reranker_refit/LOCKED.json').read_bytes())['sha256'].items():
        rawfile(root,name,pin)
    return doc

def full(a,out,manifest):
    start=time.monotonic()
    qrows={}
    totals=Counter()
    with (out/'queries.jsonl').open('w')as log:
        for i,q in enumerate(a.doc['entries'],1):
            try:
                r=a.inspect(q)
            except Exception as ex:
                print(json.dumps(dict(key=q['key'],error=str(ex))),file=log,flush=True)
                raise
            print(json.dumps(r,allow_nan=False),file=log,flush=True)
            totals.update(r['totals'])
            qrows[q['key']]=r
            if i%50==0:
                print('keys',i,round(time.monotonic()-start,2),dict(a.err),flush=True)
    bysplit=defaultdict(Counter)
    targets=defaultdict(set)
    tpl=defaultdict(set)
    refs=defaultdict(set)
    for item in a.doc['samples']:
        split=item['split']
        c=bysplit[split]
        targets[split].add(item['target_pdb'])
        c['samples']+=1
        any_valid=False
        for cp in item['copies']:
            key=cp['key']
            refs[split].add(key)
            r=qrows[key]
            if 'representative_token_cols'in cp:
                must(min(cp['representative_token_cols'])>=0,'unrepresented RNP residue')
            for j in r['selected']:
                tpl[split].add(a.pool[j]['pdb'])
            c.update(copies=1,covered_copies=int(r['effective_pairs']>0),direct_pairs=r['effective_pairs'],
                     active_positions=r['effective_positions'])
            any_valid |= r['effective_pairs']>0
        c['covered_samples']+=int(any_valid)
    for k in bysplit:
        bysplit[k].update(keys=len(refs[k]),pdb=len(targets[k]),template_pdb=len(tpl[k]))
    overlaps={k+'|'+l:dict(shared_template_pdb=len(tpl[k]&tpl[l]),shared_target_pdb=len(targets[k]&targets[l]),
              shared_keys=len(refs[k]&refs[l]))for k in bysplit for l in bysplit if k<l}
    must(not set.union(*tpl.values())&a.denied,'deny violation')
    result=dict(passed=True,manifest=manifest,elapsed_s=time.monotonic()-start,totals=dict(totals),by_split=bysplit,
                shared_pdb=overlaps,error_max=dict(a.err),query_log_sha=digest((out/'queries.jsonl').read_bytes()))
    (out/'C_replay.json').write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print('replayed',dict(totals),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack',type=Path,default=os.getenv('STEP1'))
    parser.add_argument('--manifest-sha',default=PIN)
    parser.add_argument('--stage',choices=['all','replay','C4'],default='all')
    parser.add_argument('--output',type=Path,default=Path('checks'))
    args=parser.parse_args()
    root=args.pack.resolve()
    out=args.output.resolve()
    must(not out.is_relative_to(root),'producer directory is read-only')
    out.mkdir(parents=True,exist_ok=True)
    doc=package(root,args.manifest_sha)
    from audit_pins import PINS
    if args.stage=='all':
        import audit_pins,audit_bindings,audit_observed
        audit_pins.run(root,out,PINS['SHA256SUMS'])
        audit_bindings.run(root,doc,out)
        audit_observed.audit(root,out)
    if np.__version__!='1.26.4':
        import subprocess
        reference=os.getenv('M2_AUDIT_PYTHON','/opt/conda/bin/python3')
        must(Path(sys.executable).resolve()!=Path(reference).resolve(),'reference replay requires numpy 1.26.4')
        subprocess.run([reference,'-B','-u',str(Path(__file__).resolve()),'--stage',
                        'C4' if args.stage=='C4' else 'replay','--pack',str(root),
                        '--output',str(out),'--manifest-sha',args.manifest_sha],check=True)
        return
    a=Replay(root,doc)
    tamper(a,doc['entries'],out)
    if args.stage!='C4':
        full(a,out,args.manifest_sha)

if __name__=='__main__':
    main()
