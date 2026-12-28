"""Exact, ordered comparisons of INFERNAL 1.1.5, using a single supervisor."""
from common import *
from collections import defaultdict
import subprocess as sp
import shutil

ROOT_RF=W/'rfam'
DB=M/'rfam/Rfam.cm'
def panel(name):
    fasta=AUD2/'frozen_inputs'/f'{name}_rfam.fa'
    seqs={}
    for line in fasta.read_text().splitlines():
        if line.startswith('>'):
            key=line[1:]
            assert key.startswith('s') and key[1:].isdecimal() and key not in seqs
            seqs[key]=''
        else:seqs[key]+=line.strip()
    info=manifest2['rfam_panels'][name]
    assert len(seqs)==info['n_seqs'] and sum(map(len,seqs.values()))==info['total_nt']
    return fasta,seqs

def make_fa(path,records):
    path.write_text(''.join('>'+k+'\n'+s+'\n'for k,s in records))

def execute(tasks,workers):
    """Up to four independent commands. No Python executor threads."""
    active={}
    log=[]
    t=now()
    queue=iter(tasks)
    more=True
    peak=0
    try:
        while more or active:
            while more and len(active)<workers:
                item=next(queue,None)
                if item is None:
                    more=False
                    break
                label,args,target=item
                fd=open(target,'wb')
                err=open(str(target)+'.err','wb')
                clock=now()
                p=sp.Popen([str(a) for a in args],stdout=fd,stderr=err,env=dict(os.environ,INFERNAL_NCPU='1'))
                fd.close()
                err.close()
                active[p]=dict(label=label,t=clock,threads=1,max_rss_kib=0,cmd=list(map(str,args)))
            nl=0
            for p,row in list(active.items()):
                try:
                    status=Path(f'/proc/{p.pid}/status').read_text()
                    th=int(status.split('Threads:')[1].split()[0])
                    row['threads']=max(row['threads'],th)
                    nl+=th
                    if 'VmHWM:' in status:
                        row['max_rss_kib']=max(row['max_rss_kib'],int(status.split('VmHWM:')[1].split()[0]))
                except (FileNotFoundError,ProcessLookupError):pass
                if p.poll() is not None:
                    row['seconds']=now()-row.pop('t')
                    row['returncode']=p.returncode
                    log.append(row)
                    del active[p]
                    if p.returncode: raise RuntimeError(row)
            peak=max(peak,nl)
            if nl>5:raise RuntimeError('child thread budget exceeded')
            if active:time.sleep(.002)
    finally:
        for p in active:
            if p.poll() is None:p.terminate()
            p.wait()
    return dict(wall_s=now()-t,peak_children_threads=peak,log=log)

def scan(out,fasta,seqs,n,cpu,db=DB):
    # The database and per-query Z are invariant. Never force a batch Z.
    chunks=[list(range(len(seqs)))] if n==1 else partitions(n,[len(s)+36 for s in seqs.values()])
    todo=[]
    entries=list(seqs.items())
    for i,inds in enumerate(chunks):
        path=fasta
        if n>1:
            path=out/f'batch{i}.fa'
            make_fa(path,[entries[k]for k in sorted(inds)])
        args=[RB/'cmscan','--cpu',cpu,'--noali','--rfam','--cut_ga','--toponly','--tblout',out/f'scan{i}.tbl',db,path]
        todo.append((f'scan{i}',args,out/f'scan{i}.log'))
    stats=execute(todo,n)
    groups=defaultdict(list)
    for i in range(n):
        assert (out/f'scan{i}.log').read_text().rstrip().endswith('[ok]')
        for line in (out/f'scan{i}.tbl').read_text().splitlines():
            if not line or line.startswith('#'):continue
            v=line.split()[:17]
            assert len(v)==17 and v[16]=='!' and v[9]=='+' and v[2] in seqs
            groups[v[2]].append(v)
    rows=[v for key in seqs for v in groups[key]]
    return rows,stats

def align(out,seqs,rows,n,cpu):
    families=defaultdict(list)
    for r in rows:
        family,acc,key=r[:3]
        lo,hi=int(r[7])-1,int(r[8])
        assert 0<=lo<hi<=len(seqs[key])
        families[acc].append(dict(accession=acc,family=family,row=int(key[1:]),lo=lo,hi=hi,
                                bit_score=float(r[14]),sequence=seqs[key][lo:hi],trunc=r[10]))
    accs=sorted(families)
    fetch=execute([(k,[RB/'cmfetch',DB,k],out/(k+'.cm'))for k in accs],n)
    tasks=[]
    for k in accs:
        make_fa(out/(k+'.fa'),[(f'h{i}',r['sequence'])for i,r in enumerate(families[k])])
        tasks.append((k,[RB/'cmalign','--cpu',cpu,'--mxsize',2048,'--outformat','Pfam','-o',out/(k+'.sto'),
                          out/(k+'.cm'),out/(k+'.fa')],out/(k+'.log')))
    # Preserve order within a family. Schedule the heavier families first in the parallel arm.
    if n>1:tasks.sort(key=lambda t:-sum(len(r['sequence'])**2 for r in families[t[0]]))
    ali=execute(tasks,n)
    bins={str(i):[max(0,(2*i-1)/20),min(1,(2*i+1)/20)]for i in range(10)}
    bins['*']=[.95,1.]
    raw={}
    for k in accs:
        rf=None
        seq={}
        pp={}
        for line in (out/(k+'.sto')).read_text().splitlines():
            v=line.split()
            if not v:continue
            if v[0]=='#=GR' and v[2]=='PP':pp[v[1]]=v[3]
            elif v[0]=='#=GC' and v[1]=='RF':rf=v[2]
            elif v[0][0]=='h' and v[0][1:].isdigit():seq[v[0]]=v[1]
        assert rf and len(seq)==len(pp)==len(families[k])
        cols=np.array([c not in '.~-_' for c in rf])
        ixcol=np.where(cols,cols.cumsum()-1,-1)
        assert int(next(x.split()[1] for x in (out/(k+'.cm')).read_text().splitlines() if x.startswith('CLEN')))==int(cols.sum())
        raw[k]=dict(RF=rf,PP=pp,aligned=seq)
        for i,rec in enumerate(families[k]):
            h=f'h{i}'
            ix=[j for j,c in enumerate(seq[h])if c.isalpha()]
            assert ''.join(seq[h][j]for j in ix).upper().replace('T','U')==rec['sequence']
            assert len(rf)==len(seq[h])==len(pp[h])
            codes=''.join(pp[h][j]for j in ix)
            rec.update(sto_id=h,match_col=ixcol[ix].tolist(),pp_raw=codes,pp=[round(sum(bins[c])/2,3)for c in codes])
    return dict(accessions=accs,raw=raw,records=dict(families)),fetch,ali

def check_projection(seqs,data):
    target=load(PROJ/'dev2171_rfam_pp.json')['hits']
    expected=defaultdict(list)
    def key(r):return tuple(r[k] for k in ('row','accession','lo','hi','trunc'))
    for s in seqs:
        for h in target[s[1:]]:expected[key(h)].append(h)
    mapping=[]
    errors=[]
    for acc,items in data['records'].items():
        for h in items:
            v=expected[key(h)]
            if not v:
                errors.append([list(key(h)),'unexpected'])
                continue
            ref=v.pop(0)
            mapping.append([acc,h['sto_id'],ref['sto_id'],h['row'],h['lo'],h['hi']])
            copy=dict(h,sto_id=ref['sto_id'])
            if copy!=ref:errors.append([list(key(h)),[k for k in set(copy)|set(ref) if copy.get(k)!=ref.get(k)]])
    errors.extend([list(k),'missing',len(v)]for k,v in expected.items() if v)
    return mapping,errors

def run(name,n,cpu,phase,rep,order):
    fasta,seqs=panel(name)
    stage=f'{name}-{phase}-{rep}-{n}-{cpu}'
    out=ROOT_RF/stage
    out.mkdir(exist_ok=False,parents=True)
    print(utc(),'start',stage,flush=True)
    start=utc()
    t=now()
    rows,scan_stats=scan(out,fasta,seqs,n,cpu)
    data,fetch,ali=align(out,seqs,rows,n,cpu)
    data['hit17']=rows
    data['order']=list(seqs)
    table=''.join('\t'.join(r)+'\n' for r in rows).encode()
    (out/'hit17.tsv').write_bytes(table)
    save(out/'canonical.json',data)
    elapsed=now()-t
    mapping,err=check_projection(seqs,data)
    save(out/'projection.json',dict(columns=['accession','slice_sto_id','projected_sto_id','uid','lo','hi'],ids=mapping,errors=err))
    expected=manifest2['rfam_panels'][name]
    summary=dict(start=start,stage=stage,panel=name,n=n,cpu=cpu,phase=phase,rep=rep,order=order,
                 wall_s=elapsed,scan_s=scan_stats['wall_s'],fetch_s=fetch['wall_s'],align_s=ali['wall_s'],
                 n_hits=len(rows),accessions=len(data['accessions']),hit_seqs=len({r[2]for r in rows}),
                 projection_errors=len(err),sto_map=len(mapping),sto_renumbered=sum(r[1]!=r[2]for r in mapping),
                 sha256=digest(out/'canonical.json'),hit17_sha256=digest(out/'hit17.tsv'),
                 max_scan_threads=max(r['threads'] for r in scan_stats['log']),
                 max_align_threads=max(r['threads'] for r in ali['log']),
                 max_child_threads=max(x['peak_children_threads'] for x in (scan_stats,fetch,ali)),
                 max_child_rss_kib=max(r['max_rss_kib']for x in (scan_stats,fetch,ali)for r in x['log']))
    save(out/'commands.json',dict(scan=scan_stats,fetch=fetch,align=ali))
    append('rfam_times.jsonl',summary)
    print(utc(),stage,'s',round(elapsed,3),'scan',round(summary['scan_s'],3),'hit',len(rows),
          'thread',summary['max_scan_threads'],summary['max_align_threads'],'proj',len(err),'hash',summary['sha256'][:10],flush=True)
    assert len(rows)==expected['n_hits'] and len(data['accessions'])==expected['n_accessions']
    assert not err,err[:2]
    # Raw alignments, headers, tables, and diagnostics are retained. Temporary CM copies are redundant.
    for cm in out.glob('*.cm'):cm.unlink()
    return summary

def panel_runs(name):
    with locked('2B-2-'+name):
        a=run(name,1,1,'serial_check',0,0)
        b=run(name,1,0,'serial_check',0,1)
        assert a['sha256']==b['sha256'] and b['max_child_threads']==1
        for r in range(3):
            for i,n in enumerate([1,4][::1 if r%2==0 else -1]):
                d=run(name,n,1 if n==1 else 0,'paired',r,i)
                assert a['sha256']==d['sha256'] and a['hit17_sha256']==d['hit17_sha256']
                if n==4:assert d['max_scan_threads']==d['max_align_threads']==1 and d['max_child_threads']<=4

if __name__=='__main__':
    for name in (sys.argv[1:] or ['dev60','dev240']):panel_runs(name)

