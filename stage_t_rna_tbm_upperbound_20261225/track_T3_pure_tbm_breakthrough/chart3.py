import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path
a=json.loads(Path('t3_ablation_summary.json').read_text())
s=a['results']['prior'];k='compact_rmsd_3bead'
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#bdcbd5','axes.labelcolor':'#334a5e','text.color':'#142f46','xtick.color':'#46586a','ytick.color':'#142f46'})
fig=plt.figure(figsize=(12,7.4))
fig.text(.047,.929,'Blind RNA template transfer   /   T3',size=21,weight='bold')
fig.text(.048,.885,'39 queries  ·  35 PDB clusters  ·  templates released before each query  ·  compact three-bead RMSD',size=11,color='#416078')
def style(ax):
 ax.set_axisbelow(True);ax.grid(axis='x',lw=.8,c='#dfe6ee');ax.tick_params(axis='y',length=0,pad=7)
left=fig.add_axes([.192,.227,.348,.525])
style(left)
right=fig.add_axes([.635,.227,.32,.525])
style(right)
fig.text(.047,.805,'A    Mean RMSD by stage',weight='bold',size=13)
fig.text(.622,.805,'B    Rank-1 gain over affine NW',weight='bold',size=13)
steps=[('40',k)for k in ['A_NW','A_RiNALMo','A_RfamSoftPP','A_PairC2F','A_DualGeom','Dual_Ridge','Reranker','BlindMosaic2']]+[('20','Reranker')]
names=['Affine NW','+ Residue cosine','+ Soft PP','+ Pair DP','+ Gated geometry','+ Ridge','+ Fold consensus','+ Mosaic  /  primary','20 hits, no mosaic']
c1='#126d73';c2='#b45b25'
left.set_yticks(range(len(names)),names);left.set_xlim(9.9,20.5);right.set_xlim(-1.,9.3)
for ax in [left,right]:
 ax.set_ylim(8.6,-.6);ax.axhspan(6.52,7.48,color='#e3f1f2',zorder=-3);ax.axhline(7.52,color='#97aab8',ls='--',lw=.9)
right.set_yticks([]);right.axvline(0,color='#334a5e',lw=1.2)
for i,(n,j)in enumerate(steps):
 d=s[n][j];x=d['rank1'][k]['mean'];y=d['best4'][k]['mean']
 left.plot([x,y],[i,i],c='#b6cbcf',lw=2)
 for a0,col,offset,align in [(x,c1,.24,'left'),(y,c2,-.24,'right')]:
  left.scatter(a0,i,s=54,color=col,zorder=3)
  left.text(a0+offset,i,f'{a0:.2f}',ha=align,va='center',color=col,size=9.1)
 g=d['rank1']['vs_A_NW'];v=g['delta'];l,h=g['ci95']
 right.plot([l,h],[i,i],color=c1,lw=2)
 right.scatter(v,i,s=50,facecolor=c1 if l>0 else 'white',edgecolor=c1,zorder=3)
 right.text(h+.15,i,f'{v:+.2f}',va='center',ha='left',fontsize=9)
left.set_xlabel('RMSD (Å)   ·   lower is better',labelpad=10)
right.set_xlabel('Gain (Å)   ·   positive favors T3',labelpad=10)
fig.text(.047,.09,'●  Rank-1',color=c1,weight='bold')
fig.text(.146,.09,'●  Best of four',color=c2,weight='bold')
fig.text(.32,.09,'Bars show 95% PDB-cluster bootstrap intervals. Rows 1–8 use 40 candidates.',size=10)
fig.text(.047,.04,'The locked primary improves on affine NW. Its paired gain over historical Rank-1 is 1.05 Å (95% interval −2.08 to 4.06).',size=10)
fig.savefig('T3_results.png',dpi=130)
