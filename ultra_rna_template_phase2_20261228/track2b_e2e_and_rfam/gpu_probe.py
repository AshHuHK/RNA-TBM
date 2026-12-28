"""Bounded one-GPU feasibility test. Keep GPU candidates and CPU refinement separate."""
from common import *
from rfam_exact import panel,DB
import subprocess as sp
import collections,signal,shutil,ctypes as ct

U=ROOT/'ref_ultra_rna_msa/infernal-gpu-opt'
NVCC=Path('/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc')
G=W/'probe'
BUILD=W/'infernal_gpu_build'
FA=AUD2/'frozen_inputs/dev60_rfam.fa'
CM=G/'probe.cm'
cmd_records=[]
def subset():
    _,seqs=panel('dev60')
    pp=load(PROJ/'dev2171_rfam_pp.json')['hits']
    hits={v['accession']for s in seqs for v in pp[s[1:]]}
    assert len(hits)==21
    acc=[]
    found=[]
    import re,mmap
    with DB.open('rb') as f,CM.open('wb') as o,mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as db:
        offsets=[m.start() for m in re.finditer(rb'(?m)^INFERNAL1/a ',db)]+[len(db)]
        for i,(a,b) in enumerate(zip(offsets,offsets[1:])):
            current=re.search(rb'(?m)^ACC +([A-Za-z0-9._-]+)',db[a:a+1024])[1].decode()
            acc.append(current)
            if (i<100 or current in hits) and current not in found:
                found.append(current)
                o.write(db[a:b])
    assert len(acc)==len(set(acc))
    assert set(found)==set(acc[:100])|hits
    info=dict(full_count=len(acc),first100=acc[:100],known_hits=sorted(hits),accessions=found,models=len(found),
              cm_sha=digest(CM),fasta_sha=digest(FA),database_sha=digest(DB),cmpress_sha=digest(RB/'cmpress'),
              z_refine_mb=2*sum(map(len,seqs.values()))*len(found)/1e6,
              z_search_top_mb=sum(map(len,seqs.values()))/1e6,
              z_scan_mb={s:len(seq)*len(found)/1e6 for s,seq in seqs.items()})
    save(G/'subset.json',info)
    return info

def gpu_mem():
    lib=ct.CDLL('libnvidia-ml.so.1')
    h=ct.c_void_p()
    mem=(ct.c_ulonglong*3)()
    assert lib.nvmlInit_v2()==0 and lib.nvmlDeviceGetHandleByIndex_v2(1,ct.byref(h))==0
    name=ct.create_string_buffer(100)
    assert lib.nvmlDeviceGetName(h,name,len(name))==0 and b'4090' in name.value
    def used():
        if lib.nvmlDeviceGetMemoryInfo(h,ct.byref(mem))!=0:raise RuntimeError('NVML error')
        return int(mem[2])
    return used

def timed(label,args,cutoff,device=False,allow_failure=False):
    # Only the scanner and build subprocess see physical GPU 1. No GPU work in other branches.
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1' if device else '',CUDACXX=str(NVCC),
             GPU_MEM_RESERVE='8192',OMP_THREAD_LIMIT='1',PYTHONDONTWRITEBYTECODE='1',
             PYTHONPATH=str(U),INFERNAL_NCPU='1')
    env['PATH']=str(NVCC.parent)+':'+env['PATH']
    env['LD_LIBRARY_PATH']=str(NVCC.parents[1]/'lib')+':'+env.get('LD_LIBRARY_PATH','')
    cmd=list(map(str,args))
    if now()>=cutoff:raise TimeoutError(label)
    print(utc(),label,'start',flush=True)
    usage=gpu_mem() if label.startswith('scan_gpu') else None
    initial=usage() if usage else 0
    peak=initial
    thmax=0
    status='normal'
    start=utc()
    with (G/(label+'.stdout')).open('wb') as f,(G/(label+'.stderr')).open('wb') as err:
        t=now()
        child=sp.Popen(cmd,stdout=f,stderr=err,env=env,cwd=G,start_new_session=True)
        try:
            while child.poll() is None:
                if now()>cutoff:raise TimeoutError(label)
                if usage:
                    peak=max(peak,usage())
                    if peak-initial>14*1024**3:raise RuntimeError('device guard')
                try:
                    st=Path(f'/proc/{child.pid}/status').read_text()
                    thmax=max(thmax,int(st.split('Threads:')[1].split()[0]))
                except (FileNotFoundError,ProcessLookupError):pass
                time.sleep(.01)
        except BaseException as exc:
            status=str(exc)
            if child.poll() is None:
                os.killpg(child.pid,signal.SIGTERM)
                try:child.wait(timeout=2)
                except sp.TimeoutExpired:
                    os.killpg(child.pid,signal.SIGKILL)
                    child.wait()
            raise
        finally:
            rec=dict(label=label,cmd=cmd,rc=child.returncode,seconds=now()-t,utc=start,status=status,
                     gpu=1 if device else None,gpu_delta_bytes=peak-initial,process_threads=thmax)
            append('probe_times.jsonl',rec)
            cmd_records.append(rec)
            print(utc(),label,child.returncode,round(rec['seconds'],3),flush=True)
    if child.returncode and not allow_failure:raise RuntimeError(label+' failed')
    return rec

def tbl(path,scan):
    rows=[]
    for line in path.read_text().splitlines():
        if not line.strip() or line.startswith('#'):continue
        v=line.split()
        rows.append(tuple([v[2] if scan else v[0],v[1] if scan else v[3],int(v[7]),int(v[8]),v[9],
                           float(v[14]),float(v[15]),v[10],int(v[5]),int(v[6])]))
    return sorted(rows)

def compare(a,b):
    def overlap(ix):
        return sum((collections.Counter(r[:ix]for r in a)&collections.Counter(r[:ix]for r in b)).values())
    return dict(ref=len(a),alt=len(b),same_target_accession=overlap(2),same_locus_strand=overlap(5),
                same_with_score=overlap(6),same_with_evalue=overlap(7),same_with_trunc_model_bounds=overlap(10),
                minus_ref=sum(x[4]=='-' for x in a),minus_alt=sum(x[4]=='-' for x in b),equal=a==b)

def native(tag,model_count,rep,cutoff):
    out=G/f'{tag}{rep}.tbl'
    base=['--cpu',0,'--noali','--toponly']
    if tag=='cmscan':
        cmd=[RB/'cmscan',*base,'--rfam','--cut_ga']
    elif tag=='cmsearch':
        cmd=[RB/'cmsearch',*base,'--rfam','--cut_ga']
    else:
        cmd=[RB/'cmsearch',*base,'--nohmm','--nohmmonly','--notrunc','-Z',str(2*5159*model_count/1e6),'-E','1']
    r=timed(tag+str(rep),cmd+['--tblout',out,CM,FA],cutoff)
    return tbl(out,tag=='cmscan'),r['seconds']

def candidates(rep,ncm,cutoff):
    stream=G/f'stream{rep}'
    stream.mkdir()
    hits=G/f'candidates{rep}.tsv'
    dest=G/f'refined{rep}'
    t=now()
    scan=timed(f'scan_gpu{rep}',[BUILD/'infernal-gpu-scan',CM,FA,'--hits-out',hits,'--hits-stream',stream,
                 '--toponly','--evalue-models',ncm],cutoff,device=True)
    assert (stream/'DONE').exists()
    refine=timed(f'refine{rep}',[sys.executable,'-B','-m','infernal_gpu.search','--cm-lib',CM,'--n-models',ncm,
                 '--fasta',FA,'--infernal-bin',RB,'--out-dir',dest,'--refine-cores','1','--k6v3b-tickets','0',
                 '--replay-stream-dir',stream],cutoff)
    wall=now()-t
    info=load(dest/'summary.json')
    return tbl(dest/'hits.tbl',False),dict(wall_s=wall,scan_s=scan['seconds'],refine_s=refine['seconds'],
            vram_delta_bytes=scan['gpu_delta_bytes'],candidates=info['candidates'],hits=info['refined_hits'])

def probe():
    BUILD.mkdir(exist_ok=False)
    G.mkdir(exist_ok=False)
    t=now()
    end=t+1770
    out=dict(utc=utc(),go=False,build_ok=False,comparisons=[],measurements=[],reason='test covers selected models only')
    try:
        info=subset()
        n=info['models']
        out.update(subset=info)
        build_end=min(t+600,end)
        cfg=['cmake','-S',U,'-B',BUILD,'-DCMAKE_CUDA_ARCHITECTURES=89','-DCMAKE_BUILD_TYPE=Release',
             '-DCMAKE_CUDA_COMPILER='+str(NVCC)]
        cfg_res=timed('configure',cfg,build_end,device=True,allow_failure=True)
        rc=cfg_res['rc']
        if not rc:
            rc=timed('build',['cmake','--build',BUILD,'--target','infernal-gpu-scan','--parallel','1'],
                     build_end,device=True,allow_failure=True)['rc']
        if rc:
            # Equivalent standalone target, for CMake toolkit discovery failures.
            defs=['IL_PARALLEL_SCAN','IL_ZERO_EMISSION_SCAN','BIF_RING_INDEX','ROOT_STATE_FUSED','STATE_LEVEL_SCHED']
            sources=['cyk_kernel','inside_kernel','m5_fused_kernel','m7_wavefront_kernel','m8_warp_cyk_kernel',
                     'simt32_kernel','gpu_transfer','gpu_batch_scan','scan']
            cmd=[NVCC,'-std=c++14','-O3','-Xcompiler=-O3','-Xcompiler=-pthread','-rdc=true','-arch=sm_89','-I'+str(U/'src')]
            cmd+=['-D'+k for k in defs]+[U/'src'/f'{s}.cu'for s in sources]+['-o',BUILD/'infernal-gpu-scan']
            timed('nvcc_fallback',cmd,build_end,device=True)
        out['build_ok']=True
        out['build_total_s']=now()-t
        out['scanner_sha']=digest(BUILD/'infernal-gpu-scan')
        timed('cmpress',[RB/'cmpress',CM],end)
        scan0=None
        for rep in range(3):
            scan,ts=native('cmscan',n,rep,end)
            search,th=native('cmsearch',n,rep,end)
            if scan0 is None:scan0=scan
            assert scan==scan0
            item=dict(rep=rep,cmscan_s=ts,cmsearch_s=th)
            comp=dict(rep=rep,vs_cmsearch=compare(scan,search))
            out['measurements'].append(item)
            out['comparisons'].append(comp)
            save(W/'probe_result.json',out)
            try:
                gpu,meta=candidates(rep,n,end)
                item.update(meta)
                comp.update(vs_gpu=compare(scan,gpu),cmsearch_vs_gpu=compare(search,gpu))
                if rep==0:gpu0=gpu
                else:comp.update(repeat_gpu=compare(gpu0,gpu))
            except (RuntimeError,TimeoutError,AssertionError,ValueError) as exc:
                out['reason']='GPU probe incomplete: '+repr(exc)
                if rep==0:
                    for t2 in (1,2):
                        if now()+2*max(ts,th)+5>=end:break
                        _,s=native('cmscan',n,t2,end)
                        _,h=native('cmsearch',n,t2,end)
                        out['measurements'].append(dict(rep=t2,cmscan_s=s,cmsearch_s=h))
                return
            save(W/'probe_result.json',out)
            if now()+1.5*(ts+th+meta['wall_s'])+20>=end:break
        out['reason']='different reporting semantics and incomplete coverage'
        if now()+50<end:
            matched,sec=native('matched',n,0,min(end,now()+240))
            out['matched_search_s']=sec
            out['same_flags_reference_vs_gpu']=compare(matched,gpu0)
    except Exception as exc:
        out['error']=repr(exc)
        if not out['build_ok']:out['reason']='scanner build failed'
        traceback.print_exc()
    finally:
        out.update(elapsed_s=now()-t,end_utc=utc(),n_commands=len(cmd_records))
        save(W/'probe_result.json',out)
        print('Probe',out['elapsed_s'],out['reason'],flush=True)
if __name__=='__main__':
    with locked('2B-3-sm89'):probe()

