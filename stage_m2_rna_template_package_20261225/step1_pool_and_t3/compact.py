"""Disk layout frozen by M2 v1. No extrapolation or imputation."""
from mcommon import *
VERSION=dict(schema_version="m2_v1",residue_vocab="local6",distance_anchor="C1'",base_kind="N9_N1",frame_convention="ref_then_c1",axes_layout="rows")
ALPH='-ACGUN'
FIELDS=dict(template_index=('i4',(-1,)),mapped_mask=('?',(-1,)),template_aatype=('u1',(-1,)),coords=('f4',(-1,4,3)),atom_mask=('?',(-1,4)),frame_origin=('f4',(-1,3)),frame_axes=('f4',(-1,3,3)),frame_mask=('?',(-1,)),frame_source=('u1',(-1,)),cos_conf=('f4',(-1,)),map_support=('f4',(-1,)),align_conf=('f4',(-1,)),seq_id=('f4',()),coverage=('f4',()),align_coverage=('f4',()),t3_score=('f4',()))
def arrays(k,n):
 return {name:np.zeros((k,)+tuple(n if d==-1 else d for d in dims),dtype=np.dtype(dtype).newbyteorder('<'))for name,(dtype,dims)in FIELDS.items()}
def orthogonal(x):
 # Input rows: P, C4', C1', N9/N1, O5', C3'. Missing sites are NaN in the source.
 available=np.isfinite(x).all(2)
 source=np.select([available[:,j] for j in (0,4,5)],[1,2,3],0).astype('u1')
 ok=(source>0)&available[:,1]&available[:,2]
 o=x[:,1].astype('d')
 ref=x[np.arange(len(x)),np.take([0,0,4,5],source)].astype('d')
 d0=ref-o;d1=x[:,2].astype('d')-o
 def norm(v):
  n=np.linalg.norm(v,axis=-1)
  return v/np.maximum(n[:,None],1.e-6),n>1.e-6
 e1,a=norm(d0);e2,b=norm(d1-(d1*e1).sum(1,keepdims=True)*e1)
 e3,c=norm(np.cross(e1,e2))
 axes=np.stack((e1,e2,e3),axis=1)
 ok&=a&b&c&np.isfinite(axes).all((1,2))
 assert np.allclose(axes[ok]@axes[ok].transpose(0,2,1),np.eye(3),atol=1.e-6,rtol=0.)
 assert (np.linalg.det(axes[ok])>.999999).all()
 return np.where(ok[:,None],o,0),np.where(ok[:,None,None],axes,0),ok,np.where(ok,source,0)
def confidence(ms,cos):
 m=ms[3];n=len(m);valid=m>=0
 cc=np.where(valid,np.clip((1.+cos)*.5,0.,1.),0.).astype('<f4')
 count=((ms==m[None,:])&valid[None,:]).sum(0)
 cum=np.r_[0,count.cumsum()];ii=np.arange(n);lo=(ii-2).clip(0);hi=(ii+3).clip(max=n)
 support=((cum[hi]-cum[lo])/(4.*(hi-lo))).astype('<f4')
 return cc,support
def fill(z,i,a,t,ms,cos,score):
 s=a['seq'];n=len(s);m=ms[3].astype('<i4');valid=m>=0;idx=np.flatnonzero(valid)
 x=t['xyz'][m].copy();x[~valid]=np.nan
 typ=np.where(valid,np.array([ALPH.index(b)for b in t['seq']],dtype='u1')[m],0)
 assert not np.isfinite(x[typ==5]).any()
 mask=np.isfinite(x[:,:4]).all(-1)
 z['template_index'][i]=m;z['mapped_mask'][i]=valid;z['template_aatype'][i]=typ
 z['coords'][i]=np.where(mask[:,:,None],x[:,:4],0);z['atom_mask'][i]=mask
 o,axes,f,src=orthogonal(x)
 z['frame_origin'][i]=o;z['frame_axes'][i]=axes;z['frame_mask'][i]=f;z['frame_source'][i]=src
 cc,sup=confidence(ms,cos);z['cos_conf'][i]=cc;z['map_support'][i]=sup
 use=valid&mask[:,2]&(typ!=5)&(np.array(list(s))!='N')
 z['align_conf'][i]=np.where(use,cc*sup,0.)
 assert (z['align_conf'][i]>0).sum()>=2
 na=len(idx);nm=sum(s[k]==t['seq'][m[k]]!='N'for k in idx)
 nd=int(mask[:,2].sum())
 vals=dict(seq_id=nm/na,coverage=nd/n,align_coverage=na/n,t3_score=float(score))
 for key,v in vals.items():z[key][i]=v
 return dict(n_aligned=na,n_match=nm,n_direct=nd,n_usable=int((z['align_conf'][i]>0).sum()),mapping_digest=hashlib.sha256(m.tobytes()).hexdigest(),**vals)
def serialize(path,arrays):
 for name,a in arrays.items():
  assert np.isfinite(a).all()and a.flags.c_contiguous and not a.dtype.hasobject,name
  if a.dtype==bool:a.view('u1')[:]=np.where(a,1,0).astype('u1')
 with Path(path).open('wb') as f:np.savez_compressed(f,**arrays)
