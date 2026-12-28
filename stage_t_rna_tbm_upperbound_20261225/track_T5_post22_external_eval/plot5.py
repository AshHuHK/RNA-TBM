"""Primary comparison and limits from the locked scores."""
from common import *
import numpy as np,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib import rcParams
rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'axes.labelcolor':'#324556','xtick.color':'#445566','ytick.color':'#243545','text.color':'#162d3c','axes.titlecolor':'#142e40','axes.titleweight':'bold','axes.labelpad':6,'xtick.major.size':0,'ytick.major.size':0,'pdf.fonttype':42})
s=load('t5_post22_summary.json');groups=s['cohorts']
r='rmsd_3bead'
g=groups['ALL47']['budget']['20']
color='#0B7383';deep='#233E60';amber='#BF571D';grey='#788B9E';ink='#162d3c';grid='#DEE5EB'
fig=plt.figure(figsize=(14.4,10.0),facecolor='white')
fig.text(.038,.951,'Frozen template ranking on 47 later RNA structures',fontsize=22,weight='bold')
fig.text(.039,.914,'Rank 1 unless marked otherwise     /     20 templates per query     /     4,966 template chains released by 30 Sep 2021',color='#44586a',fontsize=12)
def panel(pos,title,axis='x'):
 a=fig.add_axes(pos);a.set_axisbelow(True);a.grid(True,axis=axis,color=grid,lw=.8);a.set_title(title,loc='left',pad=15,fontsize=13.5);return a
def pair(a,b):return g['contrasts']['rank1'][a+'->'+b][r]
a=panel([.144,.552,.315,.264],'A   Mean error by method')
methods=['A_NW','SeqOnly_PairRidge','Reranker','Protenix','Gate','Oracle']
labels=['NW','Seq-only ridge','T3 reranker','Protenix 0.5','Fixed gate','Oracle']
for i,sn in enumerate(methods):
 x,y=[g['scores'][h][sn][r]['mean']for h in ['rank1','best']]
 c=deep if i==5 else color
 a.plot([y,x],[i,i],color='#a4b5bf',lw=2)
 a.scatter(x,i,s=58,color=c,zorder=4)
 a.scatter(y,i,s=55,color='white',ec=c,lw=1.7,zorder=3)
 a.annotate(f'{x:.2f}',xy=(x,i),xytext=(9,0),textcoords='offset points',va='center',weight='bold',color=c,fontsize=10)
a.set_yticks(range(len(labels)),labels);a.set_ylim(5.5,-.55)
a.set_xlim(0,max(g['scores']['rank1'][v][r]['mean']for v in methods)*1.2)
a.set_xlabel('Three-bead RMSD (Å)    ·    lower is better')
a.legend([Line2D([],[],ls='',marker='o',color=color),Line2D([],[],ls='',marker='o',mfc='white',mec=color,mew=1.6)],['Rank 1','Best of 4 TBM or 5 Protenix'],ncol=2,loc='lower left',bbox_to_anchor=(-.04,-.36),frameon=False,handletextpad=.3,columnspacing=1.4,fontsize=10)
a=panel([.650,.552,.312,.264],'B   T3 improvement over NW')
a.axvline(0,color=grey,linestyle='--',lw=1.15)
names=['All 47','Single chain 29','Homolog 12','Novel 17','Multichain 18','No dev PDB 27','Plus seq. filter 22']
lims=[]
for i,sn in enumerate(groups):
 t=groups[sn]['budget']['20']['contrasts']['rank1']['A_NW->Reranker'][r]
 lo,hi=t['ci95'];l=t['mean'];c=color if i<5 else amber
 a.plot([lo,hi],[i,i],lw=2,color=c,solid_capstyle='round')
 a.scatter(l,i,color=c,edgecolor='white',linewidth=.8,s=64,zorder=3)
 lims.extend([lo,hi])
 a.annotate(f'{l:+.2f}',xy=(hi,i),xytext=(5,0),textcoords='offset points',va='center',color=c,fontsize=9.5)
a.axhline(4.5,color=grid);a.set_yticks(range(7),names);a.set_ylim(6.5,-.6)
span=max(lims)-min(0,min(lims));a.set_xlim(min(0,min(lims))-.05*span,max(lims)+.24*span)
a.set_xlabel('Reduction in RMSD (Å)    ·    paired 95% CI')
a.text(0,-.275,'Orange rows exclude development overlaps.',transform=a.transAxes,color=amber,fontsize=10)
a=panel([.144,.139,.315,.236],'C   Source preference per query','both')
rows=readtsv('t5_post22_per_query.tsv')
def pts(sn):return {q['qid']:q for q in rows if q['budget']=='20'and q['readout']=='rank1'and q['stage']==sn}
v,w=pts('Reranker'),pts('Protenix');mx=max(float(q[r])for q in list(v.values())+list(w.values()))*1.07
a.plot([0,mx],[0,mx],color='#7d94a4',alpha=.95,ls='--',lw=1.1)
for gate,c,mk in [('Reranker',amber,'s'),('Protenix',color,'o')]:
 ids=[k for k in v if v[k]['route']==gate]
 x=[float(v[k][r])for k in ids];y=[float(w[k][r])for k in ids]
 a.scatter(x,y,marker=mk,s=44,color=c,ec='white',alpha=.9,lw=.75,zorder=3,label=('T3' if gate=='Reranker'else 'Protenix')+f' ({len(ids)})')
a.set_xlim(0,mx);a.set_ylim(0,mx)
a.set_xlabel('T3 reranker RMSD (Å)');a.set_ylabel('Protenix RMSD (Å)')
a.text(.03,.90,'T3 wins',transform=a.transAxes,fontsize=10,color=ink)
a.text(.97,.04,'Protenix wins',transform=a.transAxes,fontsize=10,ha='right',color=ink)
a.legend(ncol=2,loc='lower left',bbox_to_anchor=(-.075,-.43),title=None,frameon=False,columnspacing=.9,handletextpad=.25,fontsize=9.7)
a=panel([.650,.139,.312,.236],'D   Paired changes across methods')
a.axvline(0,color=grey,linestyle='--',lw=1.15)
tests=[('A_PairC2F','A_DualGeom'),('SeqOnly_NW','SeqOnly_PairRidge'),('Reranker','Protenix'),('Reranker','Gate'),('Protenix','Gate'),('Gate','Oracle')]
labels=['Pair → geometry','Seq NW → ridge','T3 → Protenix','T3 → gate','Protenix → gate','Gate → oracle']
lims=[]
for i,(x,y) in enumerate(tests):
 t=pair(x,y);lo,hi=t['ci95'];l=t['mean'];c=deep if i==5 else color if lo>0 else amber if hi<0 else grey
 a.plot([lo,hi],[i,i],lw=2,color=c,solid_capstyle='round')
 a.scatter(l,i,color=c,edgecolor='white',linewidth=.8,s=64,zorder=3)
 lims.extend([lo,hi]);a.annotate(f'{l:+.2f}',xy=(hi,i),xytext=(5,0),textcoords='offset points',va='center',color=c,fontsize=9.5)
a.set_yticks(range(len(labels)),labels);a.set_ylim(len(labels)-.45,-.55)
span=max(lims)-min(lims);a.set_xlim(min(lims)-.07*span,max(lims)+.22*span)
a.set_xlabel('Reduction in RMSD (Å)    ·    positive favors second')
a.text(0,-.335,'Intervals use 10,000 paired PDB resamples.',transform=a.transAxes,color='#455d6d',fontsize=10)
fig.text(.038,.019,'20 panel PDBs appeared as T3 development candidates. Best-of-list and oracle choices use reference coordinates. Symbols in C show the blind gate.',fontsize=10.2,color='#405768')
fig.savefig('T5_external_eval.png',dpi=165,facecolor='white')
fig.savefig('T5_external_eval.pdf',metadata={'CreationDate':None},facecolor='white')
