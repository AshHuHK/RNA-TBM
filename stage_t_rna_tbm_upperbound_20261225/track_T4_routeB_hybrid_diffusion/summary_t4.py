"""Fixed comparisons, including one decision per query and separate controls for both candidate sources."""
from common import *
guard()
from measure import aggregate,avg
import numpy as np
from collections import Counter
from functools import lru_cache
def unpack(r,src,cfg):
 k=r['id'];z=[u for u in r['scores']if u['src']==src];assert len(z)==1+5*(len(cfg['grid'])+1)
 prim={u['arm']:u for u in z if u['primary']}
 methods={'native':prim['native'],'raw':prim['raw']}
 for a,spec in cfg['grid'].items():methods[spec['method']]=prim[a]
 methods['route']=prim[cfg['preferred']]
 for name,item in list(methods.items()):
  if name!='raw':methods[name+'_best5']=min((t for t in z if t['arm']==item['arm']),key=lambda t:t['rmsd'])
 if src==r['decision']['source']:
  d=r['decision'];pool=[prim[t['arm']]for t in d['top4']]
  assert all(x['j']==u['j']for x,u in zip(pool,d['top4']))
  methods['hybrid']=prim[d['choice']]
  assert methods['hybrid'] in pool and methods['hybrid']['j']==d['primary_j']
  methods['hybrid_best4']=min(pool,key=lambda t:t['rmsd'])
  methods['native_best4']=min((t for t in z if t['arm']=='native' and t['j']<4),key=lambda t:t['rmsd'])
 base=dict(id=k,pdb=r['pdb'],L=r['L'],src=src,template=prim['raw']['tid'],L_direct=r['L']-prim['raw']['holes'],seqid=prim['raw']['seqid'],coverage=prim['raw']['coverage'],matched_frac=prim['raw']['matched_frac'],native_agreement=prim['raw']['nat_agreement'],**r['historical'])
 return dict(base=base,methods=methods,decision=r['decision'])
def flat(row,include=True):
 r=row['base'].copy()
 if include:
  d=row['decision'];r.update(route_choice=d['choice'],reason=d['why'],nw_blind_score=d['scores']['nw'],geom_blind_score=d['scores']['geom'],route_conf_delta=d['guided_conf_delta'])
 for m,z in row['methods'].items():
  if not include and m.startswith(('hybrid','native_best4')):continue
  for x in ('arm','j','rmsd','tm','lddt','hole_rmsd','hole_core_fit','mapped_rmsd','n_hole_beads','bond_rate','clashes','obs_links','obs_bond_rate','obs_clashes','proxy_bond_rate','proxy_clashes','plddt','ptm','sat','agreement','gt_chain'):r[m+'_'+x]=z[x]
 for m in (['route','hybrid','hybrid_best4']if include else['route']):
  r[m+'_beats_both']=int(r[m+'_rmsd']<min(r['native_rmsd'],r['raw_rmsd']))
  r[m+'_minus_native']=r[m+'_rmsd']-r['native_rmsd']
  r[m+'_minus_raw']=r[m+'_rmsd']-r['raw_rmsd']
 return r
@lru_cache(None)
def weights(pdbs):
 unique=sorted(set(pdbs));m=len(unique)
 ix=np.array([unique.index(x)for x in pdbs])
 boot=np.random.default_rng(20261225).integers(m,size=(10000,m))
 freq=np.zeros((10000,m),np.float64)
 np.add.at(freq,(np.arange(10000)[:,None],boot),1)
 freq=freq[:,ix]
 return freq/freq.sum(1,keepdims=True),m
def paired(rows,a,b,key='rmsd'):
 def value(r,m):
  if m=='v961':return r['base']['v961_rmsd']
  return r['methods'][m][key]
 use=[r for r in rows if value(r,a)is not None and value(r,b)is not None]
 if not use:return dict(n=0)
 y=np.array([float(value(r,a))-float(value(r,b))for r in use])
 W,groups=weights(tuple(r['base']['pdb']for r in use));draw=W@y
 lower=key in ('rmsd','hole_rmsd','hole_core_fit','mapped_rmsd','obs_clashes','obs_clash_per_k')
 signs=y if lower else -y
 return dict(n=len(y),n_pdb=groups,delta=float(y.mean()),ci95=np.quantile(draw,[.025,.975]).tolist(),wins=int((signs<0).sum()),losses=int((signs>0).sum()),ties=int((signs==0).sum()))
def summary(rows,hybrid=True):
 if not rows:return dict(n=0)
 keys=['native','raw','B1','B2','route','route_best5','B1_best5','B2_best5','native_best5']
 if 'B12'in rows[0]['methods']:keys+=['B12','B12_best5']
 if hybrid:keys+=['hybrid','hybrid_best4','native_best4']
 stats={k:aggregate([r['methods'][k]for r in rows])for k in keys}
 comparisons={}
 for a in ['B1','B2','route','route_best5']+(['hybrid','hybrid_best4']if hybrid else[]):
  for b in (['native','raw']+(['native_best5']if 'best'in a else[])):
   comparisons[a+'-'+b]={key:paired(rows,a,b,key)for key in ['rmsd','tm','lddt','hole_rmsd','hole_core_fit','mapped_rmsd','obs_bond_rate','obs_clashes','obs_clash_per_k']}
  comparisons[a+'-v961']={'rmsd':paired(rows,a,'v961')}
 beats={}
 for m in (['route','hybrid','hybrid_best4']if hybrid else ['route']):
  beats[m]=[r['base']['id'] for r in rows if r['methods'][m]['rmsd']<min(r['methods'][b]['rmsd']for b in ('native','raw'))]
 both=[r['base']['id']for r in rows if all(r['methods']['route']['rmsd']<r['methods'][b]['rmsd']and r['methods']['route']['tm']>r['methods'][b]['tm']and r['methods']['route']['lddt']>r['methods'][b]['lddt']for b in ('native','raw'))]
 return dict(n=len(rows),pdbs=len(set(r['base']['pdb']for r in rows)),stats=stats,beats_both_rmsd=beats,route_beats_both_all3=both,paired=comparisons,
       choice_counts=dict(Counter(r['decision']['choice'] for r in rows))if hybrid else None,sources=dict(Counter(r['base']['src']for r in rows)),historical_rmsd=avg([r['base']for r in rows],'v961_rmsd'))
def strata(rows,cfg):
 return dict(all=rows,hard8=[r for r in rows if r['base']['id']in cfg['hard_ids']],other31=[r for r in rows if r['base']['id']not in cfg['hard_ids']],long=[r for r in rows if r['base']['L']>=200],high_native=[r for r in rows if r['methods']['native']['plddt']>60],high_native_weak_template=[r for r in rows if r['methods']['native']['plddt']>60 and r['methods']['raw']['rmsd']>=20.],low_id=[r for r in rows if r['base']['v961_ident']<.55],low_confidence=[r for r in rows if r['methods']['native']['plddt']<50.])
def main():
 assert active()and load('OPEN_EVAL.json')['lock']==sha('BLIND_T4.sha256')
 verify('BLIND_T4.sha256');verify('LOCKED_T4.sha256')
 cfg=load('LOCKED_T4_CONFIG.json');qs=load('input/val.json')
 allr=[load('scores/'+q['id']+'.json')for q in qs]
 chosen=[unpack(r,r['decision']['source'],cfg)for r in allr]
 forsrc={s:[unpack(r,s,cfg)for r in allr]for s in cfg['sources']}
 assert len(chosen)==39 and len(set(r['pdb']for r in allr))==35
 assert len(strata(chosen,cfg)['hard8'])==8
 tsv('routeB_val39_eval.tsv',[flat(r)for r in chosen])
 tsv('routeB_val39_sources.tsv',[flat(r,False)for rr in forsrc.values()for r in rr])
 tsv('routeB_val39_all_samples.tsv',[v for r in allr for v in r['scores']])
 results={k:summary(v)for k,v in strata(chosen,cfg).items()}
 for s,rows in forsrc.items():results[s]={k:summary(v,False)for k,v in strata(rows,cfg).items() if k in ('all','hard8','high_native_weak_template')}
 results.update(utc=now(),config_sha256=sha('LOCKED_T4_CONFIG.json'),prediction_lock=sha('BLIND_T4.sha256'),preferred=cfg['preferred'],notes=['Deltas are first minus second. Wins favor the first. 10000 PDB-cluster bootstrap draws. Best-of-k is an oracle, ranked by 3-bead RMSD, retaining metrics of that sample.','Raw and raw-selected rows: bond_rate and clashes use a CCD proxy. obs_ fields use the same directly measured atoms across methods. proxy_ uses the identical CCD reconstruction for every method.','Each source has identical native scores but different masks and hole metrics. All and hard8 refer to the prespecified blind source choice. v961_ref has only reported rank1 RMSD, no matched Top4 values.'])
 dump('routeB_val39_summary.json',results)
 for g in ['all','hard8','high_native_weak_template']:
  s=results[g];log(g,s['n'],{m:round(z['rmsd'],4)for m,z in s.get('stats',{}).items()})
 status('T4 39 条及两路来源配对评估已完成，核验实测原子掩码与分层，准备汇报')
if __name__=='__main__':main()
