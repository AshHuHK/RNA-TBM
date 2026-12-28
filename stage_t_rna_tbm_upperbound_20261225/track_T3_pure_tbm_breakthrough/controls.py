from predict import *
import subprocess
# Replay additional pre-existing locked comparison arms only. No target coordinates.
subprocess.run(['sha256sum','-c','--quiet','BLIND.sha256'],check=True)
locked()
def control(k):
 r=load('blind/'+k+'.json')
 for scope,block in r['pools'].items():
  for n,b in block['budget'].items():
   tags=b['combo'][:4];top=[]
   for t in tags:
    j=idx[t];m=np.array(block['rows'][t]['maps'][4])
    c,mask=coords(j,m)
    i=np.flatnonzero(m>=0)
    qh=unit(P.query(k)[i]);th=unit(P.template(t)[m[i]])
    f=np.zeros(len(m),'f');f[i]=np.clip(((qh*th).sum(1)+1.)*.5,0.,1.)
    top.append(dict(coords=c,mask=mask,j=j,conf=f*mask))
   folder=Path('t3_rerank_controls')/(scope+'_'+n)
   folder.mkdir(parents=True,exist_ok=True)
   packpred(folder/(k+'.npz'),top,np.sort(b['combo_scores'])[::-1],None,k)
   if n=='40'and not b['mosaic']['accepted']:
    primary=np.load(Path('t3_best_pure_tbm_preds'if scope=='prior'else'cut2021_preds')/(k+'.npz'))
    assert np.array_equal(primary['coords_3bead'],np.stack([x['coords']for x in top]))
    assert np.allclose(primary['per_res_confidence'],np.stack([x['conf']for x in top]),atol=1e-5)
for k in sorted(p.stem for p in Path('blind').glob('*.json')):control(k)
print('control replays',len(list(Path('t3_rerank_controls').glob('*/*.npz'))))
