from common import *
import numpy as np,matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
font=fm.FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
fm.fontManager.addfont(font.get_file())
mpl.rcParams.update({'font.family':[font.get_name()],'font.size':11,'axes.unicode_minus':False,'text.color':'#152c46','axes.labelcolor':'#152c46','xtick.color':'#33546c','ytick.color':'#33546c','axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#a5b7c0','svg.hashsalt':'T2-39','svg.fonttype':'path'})
rows=readtsv('protenix3d_fold_search_eval.tsv')
def vals(k):return np.array([float(x[k])for x in rows])
hist=vals('v961_rmsd');px=vals('native_rmsd')
low=vals('v961_ident')<.55
navy='#183a61';teal='#00867c';orange='#cd622b'
fig,axes=plt.subplots(1,3,figsize=(15.3,5.6))
fig.subplots_adjust(left=.059,right=.973,top=.76,bottom=.215,wspace=.32)
fig.text(.03,.925,'RNA 结构预测与模板检索',fontsize=21,weight='bold')
fig.text(.03,.855,'39 条验证查询  /  35 个 PDB     ·     逐查询时间截断     ·     三珠 RMSD 越低越好，C1′ TM 越高越好',fontsize=12,color='#426076')
for ax in axes:ax.grid(True,color='#dee7ed',lw=.65);ax.set_axisbelow(True)
for j,(x,y,lim) in enumerate([(hist,px,[1.4,139]),(vals('same_nw_avg_tm'),vals('geom_avg_tm'),[0,.70])]):
 ax=axes[j]
 if j==0:
  ax.set_xscale('log');ax.set_yscale('log');ticks=[2,5,10,20,50,100]
  ax.set_xticks(ticks,labels=ticks);ax.set_yticks(ticks,labels=ticks)
  ax.set_title('A   模型与历史模板各有优势',loc='left',color=navy,pad=14,fontsize=13)
  ax.set_xlabel('历史 v9.6.1 首选 RMSD (Å)',labelpad=6);ax.set_ylabel('Protenix 首选 RMSD (Å)')
 else:
  ax.set_title('B   同模板下对齐位置的影响',loc='left',color=navy,pad=14,fontsize=13)
  ax.set_xlabel('同模板 NW 对齐平均 TM',labelpad=6);ax.set_ylabel('几何对齐平均 TM')
 ax.set_xlim(lim);ax.set_ylim(lim);ax.plot(lim,lim,'--',color='#8599a5',lw=1.1)
 for mask,c,marker in [(~low,navy,'o'),(low,orange,'D')]:
  ax.scatter(x[mask],y[mask],c=c,marker=marker,edgecolors='white',linewidth=.65,s=40,alpha=.9)
 for k,offset in ([('9lel_1',(-12,10)),('9xcf_2',(-54,-5)),('9t74_1',(5,-12))] if j==0 else [('9obm_1',(18,1)),('9yck_3',(14,0))]):
  i=[r['id']for r in rows].index(k)
  ax.annotate(k,(x[i],y[i]),xytext=offset,textcoords='offset points',fontsize=9,color='#223e54')
ax=axes[-1]
b=load('posthoc.json')['budgets']['prior']['all']['means']
names=['序列 20','几何 20','两路各 10','序列 4','几何 4','融合 4','模型 + 3 模板']
values=[b[k]for k in ['nw20','geom20','mix20','nw4','geom4','hybrid4','diverse4_native']]
positions=[7,6,5,3.55,2.55,1.55,.55]
ax.barh(positions,values,height=.62,color=[navy,'#6388ac',teal,navy,'#6388ac','#3976a2',teal])
for p,v in zip(positions,values):ax.text(v+.3,p,f'{v:.2f}',va='center',fontsize=10)
ax.grid(False,axis='y');ax.set_yticks(positions,labels=names);ax.tick_params(axis='y',length=0)
ax.set_xlim(0,21.5);ax.set_xticks([0,5,10,15,20]);ax.axhline(4.28,lw=1,color='#becdd2')
ax.set_title('C   固定预算下的候选池上限',loc='left',color=navy,pad=14,fontsize=13)
ax.set_xlabel('逐查询取最小 RMSD 后平均 (Å)',labelpad=6)
fig.text(.04,.052,'蓝色圆点为历史模板同一性 ≥55%，橙色菱形为 <55%。A 使用对数坐标。B 每点平均 20 个几何召回模板。C 依赖真值取优，两路各 10 为事后分析。',fontsize=10.5,color='#426076')
for ext in ('svg','png'):fig.savefig('T2_overview.'+ext,dpi=155)
fig.savefig('tmp/preview.png',dpi=83)
log('figure',max(vals('geom_avg_tm')),max(vals('same_nw_avg_tm')))
