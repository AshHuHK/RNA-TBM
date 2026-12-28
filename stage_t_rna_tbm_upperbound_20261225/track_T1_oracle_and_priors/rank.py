from data import *
import ctypes as C
lib=C.CDLL('./align.so')
I,F,V=C.c_int,C.c_float,C.c_void_p
lib.nw.argtypes=[C.c_char_p,I,C.c_char_p,I,V];lib.nw.restype=I
lib.realign.argtypes=[V,I,V,I,F,F,V];lib.realign.restype=F
def NW(s,t):
 m=np.empty(len(s),np.int32)
 score=lib.nw(s.encode(),len(s),t.encode(),len(t),m.ctypes.data)
 return m,score
def kmer(s):
 d=np.zeros(256,'f')
 a=[{'A':0,'C':1,'G':2,'U':3}.get(x,4)for x in s]
 for i in range(len(s)-3):
  if max(a[i:i+4])<4:d[64*a[i]+16*a[i+1]+4*a[i+2]+a[i+3]]+=1
 return d/max(np.linalg.norm(d),1.)
def seqrank():
 x=np.stack([kmer(s)for s in U])
 lens=np.array(list(map(len,U)))
 scores=[]
 for q in Q:
  s=q['seq']
  raw=np.array([lib.nw(s.encode(),len(s),t.encode(),len(t),None)for t in U])
  norm=raw/(len(s)+lens)
  scores.append(.8*norm+.2*(x@kmer(s)))
 np.save('seq_score_unique.npy',np.array(scores))
def sample(ix,n):
 return ix[np.linspace(0,len(ix)-1,n).round().astype(int)]
def feat(a):
 c=a['coords_3bead'][:,2,:]
 ix=np.where(np.isfinite(c).all(1))[0]
 y=c[sample(ix,min(96,len(ix)))]
 r,s=np.triu_indices(len(y),1)
 dist=np.linalg.norm(y[r]-y[s],axis=1)
 dg=np.bincount(np.minimum((dist/3.).astype(int),34),minlength=35)
 sg=[]
 for gap in [2,4,7,12,22]:
  dd=np.linalg.norm(c[gap:]-c[:-gap],axis=1)
  z=np.bincount(np.minimum((dd[np.isfinite(dd)]/2).astype(int),23),minlength=24)
  sg.append(z/max(z.sum(),1))
 et=a['eta_theta'];et=et[np.isfinite(et).all(1)]
 xy=np.floor((et+np.pi)*8/(2*np.pi)).astype(int)%8
 hg=np.bincount(8*xy[:,0]+xy[:,1],minlength=64)
 starts=np.where(ix[7:]-ix[:-7]==7)[0]
 mode=0
 if not len(starts):
  mode=1 if len(ix)>=8 else 2
  starts=np.arange(max(1,len(ix)-7))
 w=sample(starts,20)
 full=c[np.minimum(ix[np.minimum(w[:,None]+np.arange(8),len(ix)-1)],len(c)-1)]
 return (np.sqrt(dg/max(dg.sum(),1)),np.sqrt(np.hstack(sg)/5),np.sqrt(hg/max(hg.sum(),1)),full,mode)
def distw(x):
 r,s=np.triu_indices(x.shape[-2],1)
 return np.linalg.norm(x[...,r,:]-x[...,s,:],axis=-1)
def geo():
 L=np.array([a['length']for a in A]);N=np.array([a['n_c1']for a in A])
 f=list(zip(*(feat(a)for a in A)))
 dg,sg,hg,ww,mode=map(np.stack,f)
 print('windows',np.bincount(mode))
 np.save('train_window_fallback.npy',mode)
 all_geo=[];parts=[]
 for q in Q:
  d,s,h,w,k=feat(q);w=w[::3]
  rms=[]
  for zz,b in [(8,mode!=2),(7,mode==2)] if k!=2 else [(7,np.ones(len(A),bool))]:
   qt=w[:,:zz,:];tt=ww[b,:,:zz,:]
   qd=distw(qt);td=distw(tt)
   D=(td*td).sum(-1)[:,:,None]-2*(td@qd.T)
   jj=D.argmin(axis=1)
   p=tt[np.arange(len(tt))[:,None],jj]
   p=p-p.mean(-2,keepdims=True);x=qt-qt.mean(-2,keepdims=True)
   hess=p.swapaxes(-2,-1)@x
   u,sig,v=np.linalg.svd(hess)
   u[:,:,:,-1]*=np.sign(np.linalg.det(u@v))[...,None]
   rr=np.sqrt(np.mean(np.sum((p@(u@v)-x)**2,-1),-1))
   if not rms:rms=[np.empty((len(A),len(qt)))]
   rms[0][b]=rr
  fr=np.mean(1/(1+(rms[0]/1.35)**2),1)
  compat=.75*np.minimum(L/q['length'],q['length']/L)+.25*np.minimum(N/q['n_c1'],q['n_c1']/N)
  vals=np.stack([compat,dg@d,sg@s,hg@h,fr],axis=-1)
  v=vals@np.array([.31,.27,.19,.08,.15])
  print(q['tid'],ids[np.argmax(v)],round(max(v),4),'window_mode',k)
  all_geo.append(v);parts.append(vals)
 np.savez('geometry_full.npz',score=all_geo,features=parts,names=['length','global_c1','local_c1','eta_theta','fit8'],qid=qids,tid=ids)
def ranking(i,seq,geo):
 v=ids.index(Q[i]['v961_ref']['v961_tpl'])
 sr=np.argsort(-seq[i,ui],kind='stable')
 gr=np.argsort(-geo[i],kind='stable')
 osr=sr[old[sr]];ogr=gr[old[gr]]
 pool=set(sr[:100])|set(gr[:250])|{v}
 prev=set(osr[:100])|set(ogr[:250])|({v}if old[v] else set())
 return sr,gr,osr,ogr,pool,prev
if __name__=='__main__':
 {'seq':seqrank,'geo':geo}[sys.argv[1]]()
