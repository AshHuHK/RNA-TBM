from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
a=json.loads(Path('oracle_4layer_summary.json').read_text())
r=a['queries']
plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b6c4d2','axes.labelcolor':'#304459','text.color':'#153046','xtick.color':'#405569','ytick.color':'#153046'})
fig=plt.figure(figsize=(13,9.2),facecolor='white')
fig.text(.058,.951,'RNA template search   /   Where can accuracy improve?',size=20,weight='bold')
fig.text(.059,.916,"39 queries  ·  7,925 train entities  ·  chain chosen by minimum three-bead RMSD  ·  diagnostic oracles use target coordinates",size=11,color='#45627b')
ax=fig.add_axes([.202,.545,.73,.285])
names=['L1_rank1','L1_best4','L1_best96','L2','L3','L4','L4_join']
titles=['1D rank 1','1D best of 4','1D best of 96','3D pick + NW','3D pick + 3D fit','Two segments','Matched seam length']
colors=['#467798']*3+['#c17b32','#007b73','#007b73','#007b73']
ax.set_xlim(0,33);ax.set_ylim(-.75,6.75);ax.set_yticks(np.arange(7),titles);ax.invert_yaxis()
ax.grid(axis='x',color='#edf1f5',linewidth=.9);ax.set_axisbelow(True);ax.tick_params(axis='y',length=0,pad=8)
ax.set_xticks(np.arange(0,26,5));ax.set_xlabel('Mean three-bead RMSD (Å)  ·  white dots show medians',labelpad=8,loc='left')
for i,k in enumerate(names):
 d=a['layers'][k];v=d['rmsd_3bead']
 ax.barh(i,v['mean'],height=.62,color=colors[i])
 ax.scatter(v['median'],i,s=40,color='white',edgecolor=colors[i],zorder=3)
 ax.text(v['mean']+.3,i,f"{v['mean']:.2f}",va='center',weight='bold',color=colors[i])
 for x,j in [(27.3,'tm_c1'),(31,'lddt_c1')]:ax.text(x,i,f"{d[j]['mean']:.3f}",va='center',ha='center',weight='bold')
for x,label in [(27.3,'TM'),(31,'lDDT')]:ax.text(x,-.95,label,weight='bold',ha='center')
fig.text(.060,.849,'A    All queries',weight='bold',size=12)
fig.text(.06,.403,'B    RMSD gains across all queries, sorted by the single-template oracle',weight='bold',size=12)
b=fig.add_axes([.202,.177,.73,.18])
order=np.argsort([z['layers']['L3']['rmsd_3bead']for z in r])
cols=['rerank','within96_realign_and_reselect','recall_at_3D','mosaic']
vals=np.array([[r[i]['gaps'][k] for i in order]for k in cols])
from matplotlib.colors import TwoSlopeNorm,LinearSegmentedColormap
cm=LinearSegmentedColormap.from_list('g',['#d58a37','#f5f7fa','#95d5ce','#007970','#0b374b'],N=256,gamma=1)
cm=LinearSegmentedColormap.from_list('gain',[(0.,'#d58a37'),(.5,'#f5f7fa'),(.6,'#95d5ce'),(.8,'#007970'),(1.,'#0b374b')])
im=b.imshow(vals,cmap=cm,norm=TwoSlopeNorm(vcenter=0,vmin=-2,vmax=28),aspect='auto')
b.set_xticks(range(39),[r[i]['qid']for i in order],rotation=90,fontsize=8.6)
b.set_yticks(range(4),['Rerank top 96','Realign + reselect','Expand search','Two segments'])
b.tick_params(axis='both',length=0,pad=7)
for j in np.arange(.5,39):b.axvline(j,lw=.5,color='white')
for j in np.arange(.5,4):b.axhline(j,lw=.5,color='white')
for y,x in zip(*np.where(vals>=8)):b.text(x,y,str(int(round(vals[y,x]))),ha='center',va='center',color='white' if vals[y,x]>13 else '#153046',fontsize=7.7)
ca=fig.add_axes([.202,.051,.29,.014])
cb=fig.colorbar(im,cax=ca,orientation='horizontal',ticks=[-2,0,7,14,21,28])
cb.outline.set_visible(False);cb.ax.tick_params(labelsize=8)
fig.text(.518,.047,'Gain in Å    ·    16 eligible mosaics, 23 single-template carryovers',size=9.2)
fig.savefig('T1_oracles.png',dpi=155)
