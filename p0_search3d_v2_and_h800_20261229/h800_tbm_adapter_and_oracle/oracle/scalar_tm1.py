"""Python interface and independent evidence for Wave 1B. All alignment is scalar.cpp."""
import numpy as np,ctypes as ct,hashlib,json,sys,math
from pathlib import Path
DIR=Path(__file__).resolve().parent
ROOT=DIR.parents[2]
FROZEN=ROOT/'work_ultra_rna_template_20261228/phase2_exec/track2a_cuda_v2/librigid_cpu.so'
STEP=np.dtype([('pose','<f8',(12,)),('tm','<f8'),('dp','<f4'),('fit','i4'),('matched','i4'),('seed','i4'),('iter','i4'),('active','i4')])
SUMMARY=np.dtype([('orth','<f8'),('deterr','<f8'),('best','i4'),('base','i4'),('seedfit','i4',(18,)),('skip','i4',(12,)),('anchor','i4',(12,3))])
R=np.dtype([('tm','<f8',(12,)),('pose','<f8',(12,)),('orth','<f8'),('deterr','<f8'),('dp','<f4',(12,)),('status','u1',(16,)),('best','i4'),('matched','i4')])
def check(t,*msg):
 if not t:raise ValueError(msg)
check((STEP.itemsize,SUMMARY.itemsize,R.itemsize)==(128,288,280))
ptr=ct.c_void_p
fn=ct.CDLL(str(DIR/'libscalar_tm1.so')).oracle_tm1
fn.argtypes=[ct.c_int]*3+[ptr]*4+[ct.c_float,ct.c_double,ct.c_int]+[ptr]*4
fn.restype=ct.c_int
def d0(n):
 if n>=30:return max(.7,.6*((n-.5)**.5)-2.5)
 return .7 if n>=24 else .6 if n>=20 else .5 if n>=16 else .4 if n>=12 else .3
def compact(x):
 x=np.ascontiguousarray(x,np.float32)
 check(x.ndim==2 and x.shape[1]==3 and len(x)<2**31-1,'invalid point matrix')
 ix=np.flatnonzero(np.isfinite(x).all(1)).astype('i4')
 return x[ix],ix
ROUND=np.dtype([('end_i','i4'),('end_j','i4'),('trials','i4'),('winner','i4'),('stopped','i4'),('scores','f8',4)],align=True)
check(ROUND.itemsize==56)
def run(x,y,fine=True,den=None):
 # Default original length, expose den for explicit comparison to compacted historical C ABI.
 q,ix=compact(x);t,iy=compact(y)
 n,m=len(q),len(t);den=len(x) if den is None else int(den)
 check(den>=n and den<2**31,'denominator')
 rounds=np.zeros(66,dtype=ROUND);steps=np.zeros(66,dtype=STEP);maps=np.empty((66,n),'i4');s=np.zeros(1,dtype=SUMMARY)
 scale=1./d0(den)**2
 rc=fn(n,m,den,q.ctypes.data,t.ctypes.data,ix.ctypes.data,iy.ctypes.data,scale,d0(den),int(fine),steps.ctypes.data,maps.ctypes.data,s.ctypes.data,rounds.ctypes.data)
 if rc:raise ValueError({1:'too_few',2:'invalid',3:'resource_exhausted'}[rc])
 best=int(s['best'][0]);base=int(s['base'][0])
 full=np.full(len(x),-1,dtype='i4');ok=maps[best]>=0
 full[ix[ok]]=iy[maps[best,ok]]
 return dict(steps=steps,rounds=rounds,maps=maps,summary=s[0],best=best,base=base,full_map=full,ix=ix,iy=iy,den=den,scale=np.float32(scale))

representatives=[('6svs_1',2126,.3833,.5290,.6146,.6167),('3f4h_2',194,.0966,.1367,.3181,.3276),
 ('2k96_1',568,.2474,.3106,.4507,.4762),('5xwp_2',1313,.1342,.1651,.3191,.3372),
 ('4jrc_1',1794,.2342,.4200,.4234,.4236),('4x4o_2',890,.3235,.4312,.4820,.5057)]
def compare_six():
 import dev54_usalign as dev
 import scalar as old
 d,p=dev.load()
 idx={q['tid']:q['pool_row_id'] for q in d['queries']}
 out=[]
 for tid,i,legacy,unweighted,irls,us in representatives:
  check(i in d['legal'][tid]['legal_rows'],'legal')
  q=p[idx[tid]]['coords_3bead'][:,2];t=p[i]['coords_3bead'][:,2]
  n=len(compact(q)[0])
  g=old.run(q,t,den=n);a=run(q,t,den=n);b=run(q,t,den=len(q))
  oldtm=float(g['steps'][g['best']]['tm'])
  val=float(a['steps'][a['best']]['tm'])
  out.append(dict(tid=tid,row=i,n=n,L=len(q),legacy=oldtm,legacy_spec=legacy,free_unweighted_spec=unweighted,tm1_spec=irls,us_spec=us,
       tm1=val,tm1_coarse=float(a['steps'][a['base']]['tm']),tm1_full_n=float(b['steps'][b['best']]['tm']),best=a['best'],spec_delta=val-irls))
 return out
