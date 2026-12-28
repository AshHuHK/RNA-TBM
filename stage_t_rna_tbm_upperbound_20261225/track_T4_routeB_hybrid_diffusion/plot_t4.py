from common import *
guard()
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager as fm
p=fm.FontProperties(fname='/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc')
fm.fontManager.addfont(p.get_file())
navy='#173853';teal='#007969';orange='#b04426'
mpl.rcParams.update({'font.family':p.get_name(),'font.size':11,'axes.unicode_minus':False,'text.color':navy,'axes.labelcolor':navy,'xtick.color':navy,'ytick.color':navy,'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#afc0cc','svg.hashsalt':'T4','svg.fonttype':'path'})
s=load('routeB_val39_summary.json');c=load('LOCKED_T4_CONFIG.json')
R={r['id']:r for r in readtsv('routeB_val39_eval.tsv')}
fig=plt.figure(figsize=(15,6.7))
fig.text(.025,.922,'RNA 模板引导扩散的收益与代价',fontsize=22,weight='bold')
fig.text(.025,.865,'39 条查询，35 个 PDB   /   B1 为软锚定，B2 为距离引导   /   所有 RMSD 单位为 Å，越低越好',fontsize=12,color='#526d7f')
a=fig.add_axes([.078,.20,.43,.525])
hard=c['hard_ids'];keys=['v961','native','raw','B1','B2','hybrid','hybrid_best4']
M=np.array([[float(R[k][v+'_rmsd'])for v in keys]for k in hard])
from matplotlib.colors import LinearSegmentedColormap
a.imshow(M,aspect='auto',vmin=0,vmax=55,cmap=LinearSegmentedColormap.from_list('scale',['#e1f4ef','#8cc7c1','#477f93','#193b58']))
for i,row in enumerate(M):
 for j,v in enumerate(row):a.text(j,i,'%.1f'%v,va='center',ha='center',color='white'if v>=30 else navy,fontsize=11)
a.set_xticks(range(len(keys)),['历史首选','原生','模板','B1','B2','路由','四选一'])
a.xaxis.tick_top();a.set_yticks(range(len(hard)),hard);a.tick_params(length=0,pad=8)
a.set_xticks(np.arange(len(keys)+1)-.5,minor=True);a.set_yticks(np.arange(len(hard)+1)-.5,minor=True)
a.grid(which='minor',color='white',lw=1.8);a.tick_params(which='minor',length=0)
for spine in a.spines.values():spine.set_visible(False)
fig.text(.077,.786,'A   八条预指定查询的三珠 RMSD',fontsize=14)
b=fig.add_axes([.648,.52,.323,.205]);b.axvline(0,color='#8b9fac',ls='--',lw=1)
cps=['B1-native','route-native','hybrid-native','hybrid-v961'];labels=['B1 - 原生','B2 - 原生','路由 - 原生','路由 - 历史']
for i,k in enumerate(cps):
 z=s['all']['paired'][k]['rmsd'];v=z['delta'];l,h=z['ci95']
 b.plot([l,h],[i,i],lw=2.1,c=teal if i==2 else '#69899c',solid_capstyle='round');b.plot(v,i,'o',color=teal if i==2 else navy,ms=7)
 b.text(5.73,i,'%+.2f'%v,va='center',ha='left',fontsize=10)
b.set_ylim(3.6,-.6);b.set_yticks(range(4),labels);b.set_xlim(-4.3,7.0);b.set_xticks([-4,-2,0,2,4]);b.spines['left'].set_visible(False);b.tick_params(axis='y',length=0)
fig.text(.573,.786,'B   全体首选差值与 95% 整簇区间',fontsize=14)
fig.text(.573,.407,'C   共同实测原子上每条查询的平均碰撞数',fontsize=14)
d=fig.add_axes([.648,.20,.323,.165])
for i,k in enumerate(['raw','native','B2','B1']):
 v=s['all']['stats'][k]['obs_clashes'];d.barh(i,v,height=.62,color=orange if k=='B1'else '#517991');d.text(v+1.5,i,'%.1f'%v,va='center',fontsize=10)
d.set_yticks(range(4),['模板','原生','B2','B1']);d.set_ylim(3.55,-.55);d.set_xlim(0,112);d.axis('on');d.set_xticks([0,25,50,75,100]);d.tick_params(axis='y',length=0);d.set_axisbelow(True);d.grid(axis='x',c='#d8e2e9',lw=.8)
fig.text(.027,.088,'原生、模板、B1、B2 各提供一份盲态首选。四选一按真值挑选，代表候选池上限。首选差值的负值表示前者 RMSD 更低。',fontsize=10.5)
fig.text(.027,.043,'共同实测原子仅含模板直接转移的同名骨架和相同碱基的已解析原子。碰撞按非直接成键重原子对的距离 <2.0 Å 计。',fontsize=10.5,color='#526d7f')
for ext in ('png','svg'):fig.savefig('T4_overview.'+ext,dpi=155)
fig.savefig('tmp/T4_preview.png',dpi=82)
