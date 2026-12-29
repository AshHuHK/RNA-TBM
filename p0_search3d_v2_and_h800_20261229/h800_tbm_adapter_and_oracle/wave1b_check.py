"""Black box A0 certificate. Only the published ABI is consumed, no peer Python, CUDA or C++."""
from pathlib import Path
import sys,ctypes as c,numpy as np,hashlib,os,json,collections,math,time
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W/'oracle'))
import scalar as oracle0
import dev54_usalign as dev
from scalar import check,compact,d0
C1=W.parent/'codex1_gpu0_search3d_v2'
LIB=C1/'libsearch3d_v2_gpu.so'
HASH='d4cdc86f4e62bfa981f9cdcc2ef3d59a6e69ab637bb37670162e33824535f6b7'
PAIR=np.dtype([(k,'i4') for k in 'q t n m'.split()]+[('scale','f4')])
FINE=np.dtype([('pose','f8',12),('tm','f8'),('best','i4'),('matched','i4'),('skip','u1',12),('fit','u1',48),
 ('q','i4',12),('t','i4',12),('length','i4',12),('values','f8',48)],align=True)
STATS='arena trace device_used chunks fast wide checkpoint prefix serialized shrunk transferred context valid edge gmin gmax'.split()
class Engine:
 def __init__(self):
  check(dev.sha(LIB)==HASH and os.environ['CUDA_VISIBLE_DEVICES']=='1','binary/device')
  l=self.lib=c.CDLL(str(LIB));p=c.c_void_p;i=c.c_int
  l.s3_abi.argtypes=[p];l.s3_abi.restype=i
  sizes=np.empty(5,'u8')
  check(l.s3_abi(sizes.ctypes.data)==1 and sizes.tolist()==[PAIR.itemsize,96,oracle0.R.itemsize,FINE.itemsize,128],'ABI')
  l.s3_create.argtypes=[];l.s3_create.restype=p
  l.s3_destroy.argtypes=[p];l.s3_destroy.restype=None
  l.s3_error.argtypes=[];l.s3_error.restype=c.c_char_p
  l.s3_run.argtypes=[p,i,p,p,i,p,c.c_uint32,c.c_uint64,i]+[p]*8;l.s3_run.restype=i
  self.ctx=l.s3_create();check(self.ctx,'context failure')
 def close(self):self.lib.s3_destroy(self.ctx)
 def run(self,items,force=False,group=4,limit=0,prefix=False,fine=False):
  parts=[];ixs=[];count=len(items);pairs=np.empty(count,PAIR);off=0
  for a,(_,x,y) in enumerate(items):
   q,ix=compact(x);t,iy=compact(y);n=len(q);m=len(t)
   parts.extend((q,t));ixs.extend((ix,iy));pairs[a]=(off,off+n,n,m,1./d0(n)**2);off+=n+m
  bank=np.vstack(parts);orig=np.hstack(ixs);total=int(pairs['n'].sum())
  scores=np.empty(count,'f8');coarse=np.empty(count,oracle0.R)
  best=np.empty(total,'i4');hist=np.empty((12,total),'i4');poses=np.empty((12,count,12),'f8')
  fin=np.empty(count,FINE);fmap=np.empty(total,'i4');stats=np.zeros(16,'u8')
  rc=self.lib.s3_run(self.ctx,off,bank.ctypes.data,orig.ctypes.data,count,pairs.ctypes.data,int(force)+int(fine)*2+int(prefix)*4,limit,group,
    scores.ctypes.data,coarse.ctypes.data,best.ctypes.data,hist.ctypes.data,poses.ctypes.data,
    fin.ctypes.data if fine else None,fmap.ctypes.data if fine else None,stats.ctypes.data)
  if rc:raise RuntimeError(self.lib.s3_error().decode())
  rec=dict(zip(STATS,stats.tolist()));check(rec['valid']==count and rec['fast']+rec['wide']==count and rec['device_used']<=12*2**30,rec)
  res={};b=0
  for i,(key,x,y) in enumerate(items):
   end=b+int(pairs[i]['n'])
   res[key]=dict(coarse=coarse[i],score=scores[i],path=best[b:end],maps=hist[:,b:end],poses=poses[:,i],fine=fin[i] if fine else None,fmap=fmap[b:end] if fine else None)
   b=end
  return res,rec
def diff(a,b):
 a=np.asarray(a);b=np.asarray(b)
 if a.shape!=b.shape or a.dtype!=b.dtype:return ['layout',str((a.shape,a.dtype)),str((b.shape,b.dtype))]
 if a.tobytes()==b.tobytes():return None
 x=np.frombuffer(a.tobytes(),'u1');y=np.frombuffer(b.tobytes(),'u1')
 i=int(np.flatnonzero(x!=y)[0])//a.itemsize
 return [i,a.flat[i].item(),b.flat[i].item(),a.flat[i].tobytes().hex(),b.flat[i].tobytes().hex()]
def compare(z,g):
 ix=z['base'];s=z['summary'];a=z['steps'][:12]
 tests=dict(tm=a['tm'],dp=a['dp'],status=np.r_[s['seedfit'][:4],a['fit']].astype('u1'),matched=a[ix]['matched'],best=s['base'],pose=a[ix]['pose'],orth=s['orth'],deterr=s['deterr'])
 got=dict((k,g['coarse'][k]) for k in tests)
 tests.update(maps=z['maps'][:12],path=z['maps'][ix],poses=a['pose'],score=a[ix]['tm'])
 got.update({k:g[k] for k in ('maps','path','poses','score')})
 errors={k:v for k in tests if (v:=diff(tests[k],got[k])) is not None}
 bits=hashlib.sha256(b''.join(np.asarray(got[k]).tobytes() for k in tests)).hexdigest()
 return bits,errors
def shapes():
 rng=np.random.default_rng(241)
 lengths=[3,7,8,9,31,32,33,127,128,129,255,256,257,511,512,513,767,768,769,975,1454,1535,1536,1537,4095,4096,4097]
 def xyz(n):return (rng.normal(size=(n,3)).cumsum(0)*2).astype('f4')
 rows=[]
 for n,m in [(47,k) for k in lengths]+[(k,39) for k in lengths]+[(255,256),(513,767),(768,768),(769,769),(1454,975),(4096,4096),(4097,4097)]:
  rows.append((f'shape/{n}/{m}',xyz(n),xyz(m)))
 a=xyz(760);b=xyz(1017)
 rows.extend([('ties',a*0,b*0),('line',np.repeat(np.arange(311)[:,None],3,axis=1),np.repeat(np.arange(811)[:,None],3,axis=1)),
  ('mirror',a,a*[-1,1,1]),('duplicates',np.repeat(a[:213],2,axis=0),np.repeat(b[:400],2,axis=0)),
  ('gap_horizontal',a,np.vstack([a[:256],b,a[256:]])),('gap_vertical',np.vstack([b[:128],a,b[128:]]),b),
  ('proper',a,a[:,[1,2,0]]+[0.,7.,-10.]),('collinear_blocks',np.zeros((311,3)),xyz(514))])
 a[::181]=np.nan;b[::128]=np.nan
 rows.append(('compact_both',a.copy(),b.copy()))
 y=xyz(775);y[::100]=np.nan;rows.append(('compact_route',xyz(250),y))
 return rows
def dev_cases():
 d,p=dev.load();out=[]
 choices={'6svs_1':2126,'3f4h_2':194,'2k96_1':568,'5xwp_2':1313,'4jrc_1':1794,'4x4o_2':890}
 ref=json.loads((W/'dev54_usalign_structure_diagnostic.json').read_text())
 us={q['tid']:q['top1_row'] for q in ref['queries']}
 for q in d['queries']:
  key=q['tid'];row=choices.get(key,us[key]);check(row in d['legal'][key]['legal_rows'],'nonlegal')
  out.append((f'dev/{key}/{row}',p[q['pool_row_id']]['coords_3bead'][:,2],p[row]['coords_3bead'][:,2]))
 return out
def suite():
 e=Engine()
 rows=shapes()+dev_cases();scalar={};cases={};batch_log=[];errors=[]
 try:
  for key,x,y in rows:
   n=len(compact(x)[0]);m=len(compact(y)[0])
   z=oracle0.run(x,y,False,den=n);scalar[key]=z
   cases[key]=dict(n=n,m=m,orig_n=len(x),orig_m=len(y),runs={})
  print('scalar cases',len(rows),flush=True)
  def invoke(name,items,**kw):
   result,stats=e.run(items,**kw)
   batch_log.append(dict(name=name,count=len(items),config=kw,stats=stats))
   for key,_,_ in items:
    bits,problems=compare(scalar[key],result[key]);cases[key]['runs'][name]=bits
    if problems:errors.append(dict(case=key,batch=name,errors=problems))
   print(name,stats,'mismatches',len(errors),flush=True)
  invoke('native',rows,group=4)
  invoke('forced_reversed',rows[::-1],force=True,group=2)
  perm=np.random.default_rng(241).permutation(len(rows))
  invoke('permuted',[rows[i] for i in perm],group=1)
  subset=[r for r in rows if r[0] in ('shape/513/767','shape/769/769','gap_horizontal','gap_vertical','compact_both')]
  for flag in (False,True):
   invoke('prefix' if flag else 'checkpoint',subset,force=True,group=4,limit=400000,prefix=flag)
  rejections=[]
  for s in (0,1,2):
   for n,m in [(s,3),(3,s)]:
    try:e.run([('reject',np.zeros((n,3)),np.zeros((m,3)))])
    except RuntimeError as exc:rejections.append([n,m,str(exc)])
    else:errors.append(dict(case=[n,m],batch='accepted_invalid'))
  check(batch_log[-1]['stats']['prefix'] and batch_log[-2]['stats']['checkpoint'],'recomputation not tested')
  check(batch_log[0]['stats']['fast'] and batch_log[0]['stats']['wide'] and batch_log[1]['stats']['wide']==len(rows),'route')
  out=dict(library=HASH,independent_scalar=dev.sha(W/'oracle/libscalar.so'),mode=0,seed=241,device=1,ABI=1,
    checked='12 steps: all DP and TM bytes, fit status, maps, scored poses, winner pose/map/matched, orth/det errors and returned score',
    normalization='finite query count for d0 and TM as specified by the library ABI',
    n_cases=len(cases),dev_cases=sum(k.startswith('dev/') for k in cases),n_runs=sum(len(a['runs']) for a in cases.values()),
    max_used_bytes=max(b['stats']['device_used'] for b in batch_log),rejections=rejections,
    batches=batch_log,errors=errors,mismatches=len(errors),passed=not bool(errors),cases=cases)
  (W/'wave1b_a0_independent_parity.json').write_text(json.dumps(out,indent=1,sort_keys=True)+'\n')
  check(not errors,errors[:1])
 finally:e.close()
if __name__=='__main__':suite()
