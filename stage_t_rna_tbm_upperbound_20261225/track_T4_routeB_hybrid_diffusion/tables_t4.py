"""Populate T4 report tables from frozen measurements. No refitting or reselection."""
from common import *
guard()
s=load('routeB_val39_summary.json')
p=load('pilot_train_dev_results.json')
cfg=load('LOCKED_T4_CONFIG.json')
diag=load('diagnostics.json')
r={x['id']:x for x in readtsv('routeB_val39_eval.tsv')}
names={'native':'原生','raw':'模板','B1':'B1','B2':'B2','hybrid':'路由','hybrid_best4':'混合 Best@4','B1_best5':'B1 Best@5','B2_best5':'B2 Best@5','native_best5':'原生 Best@5','native_best4':'原生 Best@4','v961':'v9.6.1'}
def tab(head,body):
 def fmt(row):return '| '+' | '.join(str(x)for x in row)+' |'
 return '\n'.join(fmt(t)for t in [head,['---']+['---:']*(len(head)-1),*body])
def metrics(data,keys,pilot=False):
 head=['方法','RMSD ↓','TM ↑','lDDT ↑','缺口 ↓','映射区 ↓','共同键合格率 ↑','共同碰撞 ↓']
 if pilot:head+=['效用 ↑']
 body=[]
 for k in keys:
  v=data[k];row=[names.get(k,k)]+['%.4f'%v[z]for z in ('rmsd','tm','lddt','hole_rmsd','mapped_rmsd')]+['%.2f%%'%(v['obs_bond_rate']*100),'%.2f'%v['obs_clashes']]
  if pilot:row+=['%.4f'%v['utility']]
  body.append(row)
 return tab(head,body)
model=['native','raw','B1','B2','hybrid','hybrid_best4']
def paired(group):
 comparisons=['B1-native','B1-raw','B2-native','B2-raw','hybrid-native','hybrid-raw','hybrid-v961','hybrid_best4-native_best5']
 rows=[]
 for k in comparisons+['hybrid_best4-native_best4']:
  x,y=k.split('-')
  v=s[group]['paired'][k]['rmsd']if k in comparisons else diag[group][x+'__'+y]
  rows.append([names[x]+' − '+names[y],'%+.3f'%v['delta'],'[%.3f, %.3f]'%tuple(v['ci95']),f"{v['wins']} / {v.get('losses',v.get('loss'))} / {v['ties']}"])
 return tab(['首项 − 次项','均差','95% CI','胜 / 负 / 平'],rows)
def phys():
 rows=[]
 for k in model:
  v=s['all']['stats'][k]
  rows.append([names[k]+(' *' if k in ('raw','hybrid','hybrid_best4')else ''),f"{v['obs_ok']}/{v['obs_links']}",f"{v['obs_ok_seam']}/{v['obs_seam_links']}",'%.2f'%v['obs_clash_per_k'],'%.2f%%'%(v['bond_rate']*100),'%.2f'%v['clashes']])
 return tab(['方法','共同距离合格数','其中跨断点合格数','共同碰撞/千原子','全长键合格率','全长碰撞'],rows)
def details(ids):
 rows=[]
 for k in ids:
  z=r[k]
  rows.append([k,z['L'],z['template'],int(z['L'])-int(z['L_direct'])]+['%.4f'%float(z[m+'_rmsd'])for m in ['v961']+model]+[names.get(z['route_choice'],'B2')])
 return tab(['查询','nt','模板','缺口 nt','v9.6.1','原生','模板转移','B1','B2','路由','混合 Best@4','路由来源'],rows)
def sources():
 body=[]
 for cohort in ['all','hard8']:
  for path in ['nw','geom','blind']:
   z=s[cohort]if path=='blind' else s[path][cohort]
   body.append([('全部'if cohort=='all'else'指定八条')+' · '+path]+['%.4f'%z['stats'][k]['rmsd']for k in ['raw','B1','B2','B1_best5','B2_best5']])
 return tab(['查询与来源','模板','B1','B2','B1 Best@5','B2 Best@5'],body)
values={'PILOT':metrics(p['arms'],p['arms'],True),'ALL':metrics(s['all']['stats'],model+['native_best4','native_best5','B1_best5','B2_best5']),'A_PAIRS':paired('all'),'H_PAIRS':paired('hard8'),'HARD':metrics(s['hard8']['stats'],model),'H_DETAIL':details(cfg['hard_ids']),'PHYS':phys(),'SOURCES':sources(),'OTHER':details([k for k in r if k not in cfg['hard_ids']])}
txt=Path('report_text.md.in').read_text()
for k,v in values.items():
 assert txt.count('@@'+k+'@@')==1
 txt=txt.replace('@@'+k+'@@',v)
assert '@@'not in txt
Path('T4_REPORT.md').write_text(txt)
