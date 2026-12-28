"""A fixed low-dimensional family of source and routing choices, independent of any labels."""
from common import *
import numpy as np
GRID=[dict(tag='central',protect=65.,strong=.74,support=.57),
      dict(tag='protect',protect=55.,strong=.80,support=.63),
      dict(tag='template',protect=75.,strong=.68,support=.51)]
def source_scores(raw,nat):
 # Matched fraction and direct coverage dominate. Downweight geometric self-agreement for weak native.
 c=.5*nat['plddt']/100+.5*nat['ptm']
 return .42*raw['matched_frac']+.16*raw['coverage']+.16*raw['seqid']+.16*raw['sat']+.10*(c*raw['nat_agreement']+(1-c)*.5)
def choose(rows,preferred,router,src=None):
 prim={(r['src'],r['arm']):r for r in rows if r['primary']}
 scores={s:source_scores(r,prim[s,'native']) for (s,a),r in prim.items()if a=='raw'}
 if src is None:src=max(scores,key=scores.get)
 nat=prim[src,'native'];raw=prim[src,'raw'];rb=prim[src,preferred]
 p=nat['plddt'];s=scores[src]
 def q(r):return .57*r['plddt']/100+.21*r['ptm']+.17*r['sat']+.05*r['agreement']
 diff=q(rb)-q(nat)
 strong=raw['seqid']>=router['strong']and raw['coverage']>=.78 and s>=router['support']
 if p>=router['protect'] and nat['ptm']>=.20 and not strong:
  picked,why='native','native confidence protection'
 elif strong and p<router['protect'] and (diff<-.025 or rb['agreement']<.60) and raw['sat']>=.35:
  picked,why='raw','strong template and weak guided support'
 elif s<router['support'] and diff<=.015:
  picked,why='native','weak template without confidence gain'
 elif rb['bond_rate']<.90 or rb['clash_per_k']>max(12.,nat['clash_per_k']+8.):
  picked,why=('raw'if strong else'native'),'guided physical veto'
 elif diff<-.055 and not strong:
  picked,why='native','guided confidence veto'
 else:picked,why=preferred,'guided pass'
 return dict(source=src,scores=scores,choice=picked,why=why,guided_conf_delta=diff,strong=bool(strong))
def select(rows,cfg):
 use=cfg['preferred'];info=choose(rows,use,cfg['router'])
 src=info['source']
 order=['native','raw',use,next(k for k in cfg['pilot_preference'] if k!=use and k in cfg['grid'])]
 assert len(order)==len(set(order))==4 and info['choice']in order
 j={r['arm']:r['j']for r in rows if r['primary']and r['src']==src}
 info.update(top4=[dict(arm=k,j=j[k])for k in order],primary_j=j[info['choice']])
 return info
def gate_utility(z):
 # Only training-pilot labels are used. Raw TBM's CCD completion is never scored as a measured bond.
 u=.29*z['tm']+.24*z['lddt']+.27/(1+z['rmsd']/12.)+.12/(1+(z['hole_rmsd'] if z['hole_rmsd']is not None else z['rmsd'])/12.)
 bond=z['obs_bond_rate']
 if bond is None:bond=.5
 u+=.05*bond+.03*np.exp(-z['obs_clash_per_k']/10.)
 return float(u)
