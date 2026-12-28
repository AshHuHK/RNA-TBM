from structural import *
import multiprocessing as mp,time
D=Path('parts');D.mkdir(exist_ok=True)
seq=np.load('seq_score_unique.npy');geo=np.load('geometry_full.npz')['score']
ranks=[ranking(i,seq,geo) for i in range(len(Q))]
def chunks():
 for i,(sr,gr,osr,ogr,pool,prev) in enumerate(ranks):
  indices=sorted(pool|prev)
  n=18 if Q[i]['length']>250 else 48
  for pos in range(0,len(indices),n):
   yield i,pos,indices[pos:pos+n]
def generate(item):
 i,pos,jj=item
 path=D/f'{i:02}_{pos:03}.npz'
 if path.is_file():return i,0
 sr,gr,osr,ogr,pool,prev=ranks[i]
 data=[];one=[];three=[]
 for j in jj:
  sanity=(ids[j]==Q[i]['v961_ref']['v961_tpl'])or j==sr[0]or j==gr[0]
  try:d,z,m=both(i,j,bool(sanity))
  except Exception as exc:raise RuntimeError((i,j,qids[i],ids[j]))from exc
  d.update(full=j in pool,dated=j in prev,release=A[j]['release_date'],seq_rank=int(np.where(sr==j)[0][0])+1,geo_rank=int(np.where(gr==j)[0][0])+1)
  data.append(d);one.append(z);three.append(m)
 with open(path.with_suffix('.tmp'),'wb') as f:np.savez(f,stats=json.dumps(data,allow_nan=False),nw=np.array(one,np.int16),struct=np.array(three,np.int16))
 path.with_suffix('.tmp').rename(path)
 return i,len(data)
def read(i):
 rows={};maps={}
 for path in sorted(D.glob(f'{i:02}_*.npz')):
  with np.load(path) as a:
   for r,nw,st in zip(json.loads(str(a['stats'])),a['nw'],a['struct']):
    j=r['j'];rows[j]=r;maps[j]={'nw':nw,'struct':st}
 assert rows.keys()==ranks[i][-1]|ranks[i][-2]
 return rows,maps
if __name__=='__main__':
 t=time.time();total=0
 with mp.get_context('fork').Pool(int(sys.argv[1])) as p:
  for i,n in p.imap_unordered(generate,sorted(chunks(),key=lambda z:-Q[z[0]]['length']*sum(A[j]['length']for j in z[2]))):
   total+=n
   print(round(time.time()-t,1),i,total)
