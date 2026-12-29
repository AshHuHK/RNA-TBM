"""Black box TM1 independent certificate. Only the published ABI is consumed, no peer Python, CUDA or C++."""
from pathlib import Path
import sys,ctypes as c,numpy as np,hashlib,os,json,collections,math,time
W=Path(__file__).resolve().parent
sys.path.insert(0,str(W/'oracle'))
import scalar_tm1 as oracle1
import dev54_usalign as dev
from scalar import check,compact,d0
C1=W.parent/'codex1_gpu0_search3d_v2'
LIB=C1/'libsearch3d_v2_tm1_gpu.so'
HASH='33246193cbb90424b2d4a301fa46c3672db65d039e7281eac7f191a76ffebdb4'
from wave1b_check import shapes,dev_cases
R=np.dtype([('tm','f8',18),('pose','f8',12),('orth','f8'),('deterr','f8'),('dp','f4',18),('status','u1',24),('best','i4'),('matched','i4')])
PAIR=np.dtype([(k,'i4') for k in 'q t n m'.split()]+[('scale','f4')])
FINE=np.dtype([('pose','f8',12),('tm','f8'),('best','i4'),('matched','i4'),('skip','u1',12),('fit','u1',48),
 ('q','i4',12),('t','i4',12),('length','i4',12),('values','f8',48)],align=True)
STATS='arena trace device_used chunks fast wide checkpoint prefix serialized shrunk transferred context valid edge gmin gmax'.split()
class Engine:
 def __init__(self):
  check(dev.sha(LIB)==HASH and os.environ['CUDA_VISIBLE_DEVICES']=='1','binary/device')
  l=self.lib=c.CDLL(str(LIB));p=c.c_void_p;i=c.c_int
  l.tm1_abi.argtypes=[p];l.tm1_abi.restype=i
  sizes=np.empty(5,'u8')
  check(l.tm1_abi(sizes.ctypes.data)==2 and sizes.tolist()==[PAIR.itemsize,96,R.itemsize,FINE.itemsize,128],'ABI')
  l.tm1_create.argtypes=[];l.tm1_create.restype=p
  l.tm1_destroy.argtypes=[p];l.tm1_destroy.restype=None
  l.tm1_error.argtypes=[];l.tm1_error.restype=c.c_char_p
  l.tm1_run.argtypes=[p,i,p,p,i,p,c.c_uint32,c.c_uint64,i]+[p]*8;l.tm1_run.restype=i
  self.ctx=l.tm1_create();check(self.ctx,'context failure')
 def close(self):self.lib.tm1_destroy(self.ctx)
 def run(self,items,force=False,group=4,limit=0,prefix=False,fine=False):
  parts=[];ixs=[];count=len(items);pairs=np.empty(count,PAIR);off=0
  for a,(_,x,y) in enumerate(items):
   q,ix=compact(x);t,iy=compact(y);n=len(q);m=len(t)
   parts.extend((q,t));ixs.extend((ix,iy));pairs[a]=(off,off+n,n,m,1./d0(n)**2);off+=n+m
  bank=np.vstack(parts);orig=np.hstack(ixs);total=int(pairs['n'].sum())
  scores=np.empty(count,'f8');coarse=np.empty(count,R)
  best=np.empty(total,'i4');hist=np.empty((18,total),'i4');poses=np.empty((18,count,12),'f8')
  fin=np.empty(count,FINE);fmap=np.empty(total,'i4');stats=np.zeros(16,'u8')
  rc=self.lib.tm1_run(self.ctx,off,bank.ctypes.data,orig.ctypes.data,count,pairs.ctypes.data,int(force)+int(fine)*2+int(prefix)*4,limit,group,
    scores.ctypes.data,coarse.ctypes.data,best.ctypes.data,hist.ctypes.data,poses.ctypes.data,
    fin.ctypes.data if fine else None,fmap.ctypes.data if fine else None,stats.ctypes.data)
  if rc:raise RuntimeError(self.lib.tm1_error().decode())
  rec=dict(zip(STATS,stats.tolist()));check(rec['valid']==count and rec['fast']+rec['wide']==count and rec['device_used']<=12*2**30,rec)
  res={};b=0
  for i,(key,x,y) in enumerate(items):
   end=b+int(pairs[i]['n'])
   res[key]=dict(coarse=coarse[i],score=scores[i],path=best[b:end],maps=hist[:,b:end],poses=poses[:,i],fine=fin[i] if fine else None,fmap=fmap[b:end] if fine else None)
   b=end
  return res,rec

def endpoint(row):
 i=np.flatnonzero(row>=0)[-1];return [int(i)+1,int(row[i])+1]
def inputs():
 r=shapes()+dev_cases()
 for n,m in [(5,11),(11,5),(129,769),(800,769),(768,768)]:
  r.append((f'tie/{n}/{m}',np.zeros((n,3)),np.zeros((m,3))))
 core=np.random.default_rng(243).normal(size=(8,3)).astype('f4');pad=np.vstack([core,core+200])
 return r+[('free_right',pad,core),('free_bottom',core,pad)]
def gpu(rows):
 e=Engine();runs={};logs=[];reject=[]
 try:
  def run(label,items,**kw):
   res,stats=e.run(items,fine=True,**kw)
   runs[label]=res;logs.append(dict(label=label,n=len(items),options=kw,stats=stats))
   print(label,stats,flush=True)
  run('native',rows,group=6)
  run('forced',rows[::-1],force=True,group=3)
  run('permuted',[rows[i] for i in np.random.default_rng(243).permutation(len(rows))],group=1)
  sub=[r for r in rows if r[0] in ['shape/513/767','shape/769/769','gap_horizontal','gap_vertical','compact_both']]
  for p in [False,True]:run('prefix' if p else 'checkpoint',sub,force=True,prefix=p,group=6,limit=400000)
  for s in range(3):
   for n,m in [(s,3),(3,s)]:
    try:e.run([('short',np.zeros((n,3)),np.zeros((m,3)))],fine=True)
    except RuntimeError as error:reject.append([n,m,str(error)])
  check(logs[-1]['stats']['prefix'] and logs[-2]['stats']['checkpoint'] and len(reject)==6,'missing branch')
 finally:e.close()
 return runs,logs,reject
def fields(z,g):
 a=z['steps'][:18];b=z['steps'][18:];s=z['summary'];k=z['base'];j=z['best'];co=g['coarse'];fi=g['fine']
 active=b['active']>0;skip=np.array([0,6,7,8,0])[s['skip']];bad=s['skip']==4;skip[bad]=s['seedfit'][6:][bad]
 r=z['rounds'];terminal=np.stack([r['end_i'],r['end_j']],axis=1)
 x=dict(tm=a['tm'],dp=a['dp'],status=np.r_[s['seedfit'][:6],a['fit']].astype('u1'),matched=a[k]['matched'],best=s['base'],pose=a[k]['pose'])
 y={i:co[i] for i in x}
 x.update(maps=z['maps'][:18],path=z['maps'][k],poses=a['pose'],score=a[k]['tm'])
 y.update({i:g[i] for i in ('maps','path','poses','score')})
 x.update(end=terminal[:18],scalar_end_check=terminal[:18],fine_end=terminal[j],fmap=z['maps'][j],fine_tm=z['steps'][j]['tm'],
   fine_best=np.int32(j-18 if j>=18 else -1),fine_matched=z['steps'][j]['matched'],fine_pose=z['steps'][j]['pose'],
   fine_skip=skip.astype('u1'),fine_fit=np.where(active,b['fit'],255).astype('u1'),fine_values=np.where(active,b['tm'],-1.))
 y.update(end=np.array(list(map(endpoint,g['maps'])),'i4'),scalar_end_check=np.array(list(map(endpoint,z['maps'][:18])),'i4'),
   fine_end=np.array(endpoint(g['fmap']),'i4'),fmap=g['fmap'])
 for v in ['tm','best','matched','pose','skip','fit','values']:y['fine_'+v]=fi[v]
 return x,y
def compare(label,rows,runs):
 stats={};details={};caps={}
 for key,x,y in rows:
  n=len(compact(x)[0]);m=len(compact(y)[0])
  z=oracle1.run(x,y,True,den=n)
  entry=dict(n=n,m=m,orig_n=len(x),orig_m=len(y),runs={},differences={});details[key]=entry
  for name,res in runs.items():
   if key not in res:continue
   src,dst=fields(z,res[key]);h=hashlib.sha256()
   for k,t in src.items():
    a=np.asarray(t);b=np.asarray(dst[k]);check(a.dtype==b.dtype and a.shape==b.shape,(k,a.dtype,b.dtype,a.shape,b.shape))
    rec=stats.setdefault(k,dict(total=0,different=0,cases=set(),max_abs=0.))
    rec['total']+=a.size;av=a.tobytes();bv=b.tobytes();h.update(bv)
    if av==bv:continue
    dt='u%d'%a.itemsize;idx=np.flatnonzero(np.frombuffer(av,dt)!=np.frombuffer(bv,dt));rec['different']+=len(idx);rec['cases'].add(key)
    delta=abs(a.astype('f8').ravel()[idx]-b.astype('f8').ravel()[idx]);ii=int(idx[delta.argmax()])
    d=float(delta.max());ex=[key,ii,a.flat[ii].item(),b.flat[ii].item(),a.flat[ii].tobytes().hex(),b.flat[ii].tobytes().hex()]
    if 'example' not in rec or d>rec['max_abs']:rec.update(max_abs=d,example=ex)
    if name=='native':entry['differences'][k]=dict(count=len(idx),max_abs=d,example=ex[1:])
   entry['runs'][name]=h.hexdigest()
   if name=='native':
    entry['end0']=dst['end'][0].tolist();entry['best']=[int(src['best']),int(dst['best']),int(src['fine_best']),int(dst['fine_best'])]
    if key.startswith('tie/'):check(entry['end0']==[n,min(n,m)],(key,entry))
    if key.startswith('free_'):check(entry['end0']==[8,8],(key,entry))
 for k,v in stats.items():v['cases']=sorted(v['cases'])
 bad=[k for k,v in details.items() if len(set(v['runs'].values()))>1]
 print(label,[(k,v['different'],v['max_abs'],v.get('example',[])[:4]) for k,v in stats.items() if v['different']],bad,flush=True)
 return dict(fields=stats,cases=details,reroute_discrepancies=bad)
def main():
 rows=inputs();runs,logs,reject=gpu(rows)
 data=dict(binary_sha256=HASH,scalar_sha256=dev.sha(W/'oracle/libscalar_tm1.so'),control_sha256=dev.sha(W/'tmp/order.so'),
  scope='Engineering audit on geometry only, dev54 and synthetic. No timing or accuracy claim. Normalizer uses compact n.',
  coverage='18 coarse maps and endpoints plus final winning map and endpoint. ABI has no explicit endpoints. Inferred from last diagonal (one-based), cross-checked against direct scalar DP terminals. Fine exposes 48 scores and fit codes but only winning trace. Counts include reruns. Raw bit differences count individual values including signed zero. Example is [case,flat index,CPU,GPU,CPU little endian,GPU little endian].',
  cases=len(rows),runs=sum(map(len,runs.values())),batches=logs,rejected=reject)
 data['original']=compare('original',rows,runs)
 orig=oracle1.fn;alt=c.CDLL(str(W/'tmp/order.so')).oracle_tm1;alt.argtypes=orig.argtypes;alt.restype=orig.restype
 try:
  oracle1.fn=alt;data['order_only']=compare('order_only',rows,runs)
 finally:oracle1.fn=orig
 (W/'wave1c_tm1_independent_parity.json').write_text(json.dumps(data,sort_keys=True,indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
