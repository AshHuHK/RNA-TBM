"""Python interface and independent evidence for Wave 1B. All alignment is scalar.cpp."""
import numpy as np,ctypes as ct,hashlib,json,sys,math
from pathlib import Path
DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[2]
FROZEN=ROOT/'work_ultra_rna_template_20261228/phase2_exec/track2a_cuda_v2/librigid_cpu.so'
STEP=np.dtype([('pose','<f8',(12,)),('tm','<f8'),('dp','<f4'),('fit','i4'),('matched','i4'),('seed','i4'),('iter','i4'),('active','i4')])
SUMMARY=np.dtype([('orth','<f8'),('deterr','<f8'),('best','i4'),('base','i4'),('seedfit','i4',(16,)),('skip','i4',(12,)),('anchor','i4',(12,3))])
R=np.dtype([('tm','<f8',(12,)),('pose','<f8',(12,)),('orth','<f8'),('deterr','<f8'),('dp','<f4',(12,)),('status','u1',(16,)),('best','i4'),('matched','i4')])
def check(t,*msg):
 if not t:raise ValueError(msg)
check((STEP.itemsize,SUMMARY.itemsize,R.itemsize)==(128,280,280))
ptr=ct.c_void_p
fn=ct.CDLL(str(DIR/'libscalar.so')).oracle
fn.argtypes=[ct.c_int]*3+[ptr]*4+[ct.c_float,ct.c_double,ct.c_int]+[ptr]*3
fn.restype=ct.c_int
def d0(n):
 if n>=30:return max(.7,.6*((n-.5)**.5)-2.5)
 return .7 if n>=24 else .6 if n>=20 else .5 if n>=16 else .4 if n>=12 else .3
def compact(x):
 x=np.ascontiguousarray(x,np.float32)
 check(x.ndim==2 and x.shape[1]==3 and len(x)<2**31-1,'invalid point matrix')
 ix=np.flatnonzero(np.isfinite(x).all(1)).astype('i4')
 return x[ix],ix
def run(x,y,fine=True,den=None):
 # Default original length, expose den for explicit comparison to compacted historical C ABI.
 q,ix=compact(x);t,iy=compact(y)
 n,m=len(q),len(t);den=len(x) if den is None else int(den)
 check(den>=n and den<2**31,'denominator')
 steps=np.zeros(60,dtype=STEP);maps=np.empty((60,n),'i4');s=np.zeros(1,dtype=SUMMARY)
 scale=1./d0(den)**2
 rc=fn(n,m,den,q.ctypes.data,t.ctypes.data,ix.ctypes.data,iy.ctypes.data,scale,d0(den),int(fine),steps.ctypes.data,maps.ctypes.data,s.ctypes.data)
 if rc:raise ValueError({1:'too_few',2:'invalid',3:'resource_exhausted'}[rc])
 best=int(s['best'][0]);base=int(s['base'][0])
 full=np.full(len(x),-1,dtype='i4');ok=maps[best]>=0
 full[ix[ok]]=iy[maps[best,ok]]
 return dict(steps=steps,maps=maps,summary=s[0],best=best,base=base,full_map=full,ix=ix,iy=iy,den=den,scale=np.float32(scale))
def reference(x,y):
 lib=ct.CDLL(str(FROZEN)).geom_cpu
 lib.argtypes=[ct.c_int,ptr,ct.c_int,ptr,ptr,ptr,ptr,ct.c_int]
 lib.restype=ct.c_int
 q,ix=compact(x);t,iy=compact(y)
 bank=np.vstack([q,t]);n=len(q);m=len(t)
 desc=np.zeros(1,dtype=[('q','i4'),('t','i4'),('n','i4'),('m','i4'),('scale','f4')])
 desc[0]=(0,n,n,m,1./d0(n)**2)
 r=np.zeros(1,dtype=R);path=np.zeros(n,'i4');history=np.full((12,n),-2,'i4')
 ret=lib(len(bank),bank.ctypes.data,1,desc.ctypes.data,r.ctypes.data,path.ctypes.data,history.ctypes.data,1)
 check(ret==0,'frozen rc',ret)
 return r[0],path,history
def check_old(x,y,z):
 ref,path,hist=reference(x,y);s=z['summary'];steps=z['steps'];i=z['base']
 status=np.r_[s['seedfit'][:4],steps['fit'][:12]].astype('u1')
 values=dict(dp=steps['dp'][:12],tm=steps['tm'][:12],pose=steps['pose'][i],matched=steps['matched'][i],best=s['base'],status=status)
 for name,v in values.items():
  check(v.tobytes()==ref[name].tobytes(),name,v,ref[name],len(x),len(y))
 for name in ['orth','deterr']:check(s[name].tobytes()==ref[name].tobytes(),name)
 check(hist.tobytes()==z['maps'][:12].tobytes(),'history mismatch',np.sum(hist!=z['maps'][:12]))
 check(path.tobytes()==z['maps'][i].tobytes(),'best map')
def suite():
 check(hashlib.sha256(FROZEN.read_bytes()).hexdigest()=='e88fe40d1ed5f6100b85a54e55b46f9a32cdb0ed99ede2d45c0f8c35bce2a90f','cpu binary')
 rng=np.random.default_rng(239)
 sizes=[3,7,8,9,31,32,33,127,128,129,255,256,257,511,512,513,767,768,769,975,1454,1535,1536,1537,4095,4096,4097]
 counts=dict(frozen_exact=0,valid=0,rejected=0,exercised=0)
 cases=[];skips=np.zeros(5,int)
 def compare(x,y,kind,old=False):
  n,m=len(x),len(y)
  z=run(x,y,False);f=run(x,y,True)
  a,b=z['steps'],f['steps'];i=f['best']
  if old:check_old(x,y,z);counts['frozen_exact']+=1
  check(a[:12].tobytes()==b[:12].tobytes() and z['maps'][:12].tobytes()==f['maps'][:12].tobytes(),'prefix drift')
  check(z['best']==f['base'] and b['tm'][i]>=a['tm'][z['best']],'incumbent')
  check(i==int(np.argmax(np.where(b['active'],b['tm'],-1.))),'order')
  for k in np.flatnonzero(b['active']):
   ids=f['maps'][k];js=ids[ids>=0]
   check(np.all(np.diff(js)>0) and len(js)==b['matched'][k] and np.all(js<len(f['iy'])),'indices')
   mat=b['pose'][k].reshape(4,3)
   check(abs(np.linalg.det(mat[:3])-1)<1e-9,'handedness')
   src=np.asarray(x,dtype='f4')[f['ix'][ids>=0]].astype('d');dst=np.asarray(y,dtype='f4')[f['iy'][js]].astype('d')
   err=src@mat[:3].T+mat[3]-dst
   replay=(1./(1.+(err*err).sum(1)*float(f['scale']))).sum()/n
   check(abs(replay-b['tm'][k])<1e-11,'scored pose/map',replay,b['tm'][k])
  np.add.at(skips,f['summary']['skip'],1)
  counts['valid']+=1;counts['exercised']+=int(b['active'].sum())
  cases.append(dict(n=n,m=m,case=kind,compared_frozen=old,base=z['best'],best=i,
   coarse=float(b['tm'][z['best']]),fine=float(b['tm'][i]),step_sha=hashlib.sha256(b.tobytes()+f['maps'].tobytes()).hexdigest()))
 for n in range(3):
  for x,y in ((n,9),(9,n)):
   try:run(np.zeros((x,3)),np.zeros((y,3)))
   except ValueError as e:check(str(e)=='too_few');counts['rejected']+=1
   else:raise RuntimeError('accepted too few')
 for n,m in [(41,k) for k in sizes]+[(k,37) for k in sizes]+[(41,41),(257,513),(512,768),(769,769),(4096,4096),(4097,4097)]:
  x=rng.normal(size=(n,3)).cumsum(0);y=rng.normal(size=(m,3)).cumsum(0)
  compare(x,y,'bounds',n<=768 and m<=768)
  print(n,m,counts,flush=True)
 a=rng.normal(size=(55,3));b=rng.normal(size=(90,3))
 for kind,x,y in [('tie',a*0,b*0),('line',np.tile(np.arange(55)[:,None],(1,3)),np.tile(np.arange(90)[:,None],(1,3))),('mirror',a,a*[-1,1,1]),('proper',a,a[:,[2,0,1]]+10),('gap',a,np.vstack([a[:25],b,a[25:]]))]:
  compare(x,y,kind,True)
 a[[12,23]]=np.nan;b[[10,17,21]]=np.nan;compare(a,b,'compaction')
 for j in range(40):
  n,m=rng.integers(3,201,size=2);compare(rng.normal(size=(int(n),3)),rng.normal(size=(int(m),3)),'random',True)
 data=dict(counts=counts,reason_histogram=skips.tolist(),cases=cases,scope='frozen CPU all 12 DP/TM/paths/status and best rotation, fine prefix and independent pose-score replay; cross-device reserved for 1B',seed=239)
 (DIR/'scalar_selftest.json').write_text(json.dumps(data,indent=1,allow_nan=False)+'\n')
 print(counts,flush=True)
if __name__=='__main__':suite()
