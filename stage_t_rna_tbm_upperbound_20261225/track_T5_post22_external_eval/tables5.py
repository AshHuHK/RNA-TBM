"""Tabulate predeclared readouts. All means and confidence limits use the same scored items."""
from common import *
s=load('t5_post22_summary.json');C=s['cohorts'];groups=list(C);P=s['plan']
S=load('sensitivity5.json')
metr=list(P['bootstrap']['direction'])
r=metr[0]
steps=P['pipeline']+['Pair_Ridge','SeqOnly_NW','SeqOnly_PairRidge','Protenix','Gate','Oracle']
def table(keys,rows):
 return '\n'.join(['| '+' | '.join(map(str,keys))+' |','|:---'+'|---:'*(len(keys)-1)+'|']+['| '+' | '.join(map(str,x))+' |'for x in rows])
def f(d):return f"{d['mean']:.4f} / {d['median']:.4f}"
def delta(d):
 a,b=d['ci95'];return f"{d['mean']:+.3f} [{a:+.3f}, {b:+.3f}]"
def wtl(d):return f"{d['wins']}/{d['ties']}/{d['losses']}"
def raw(c,b,h,x,metric=r):return C[c]['budget'][b]['scores'][h][x][metric]['mean']
def ab(c,b,h,t,key=r):return C[c]['budget'][b]['contrasts'][h][t][key]
def results(c,b):
 scores=C[c]['budget'][b]['scores']
 return table(['阶段','取值','全链 Å','映射 Å','TM','lDDT','覆盖'],([x,'首选' if h=='rank1' else '列表最优']+[f(scores[h][x][m])for m in metr]for x in steps for h in ['rank1','best']))
def diffs(c,b):
 return table(['参照 → 新方法','首选改善 Å [95% CI]','胜/平/负','列表改善 Å [95% CI]','胜/平/负'],([t.replace('->',' → ')]+[v for h in ['rank1','best']for v in [delta(ab(c,b,h,t)),wtl(ab(c,b,h,t))]] for t in C[c]['budget'][b]['contrasts']['rank1']))
def bycand(c,b):
 return table(['同一候选','均值改善 Å [95% CI]','按查询胜/平/负','按候选胜/平/负'],([t.replace('->',' → '),delta(z[r]),wtl(z[r]),'/'.join(map(str,z[r]['candidate_wtl']))]for t,z in C[c]['budget'][b]['contrasts']['matched'].items()))
def keytab(b):
 stages=['A_NW','SeqOnly_PairRidge','Reranker','Protenix','Gate','Oracle']
 def val(c,x):return ' / '.join(f'{raw(c,b,h,x):.4f}'for h in ['rank1','best'])
 return table(['分组','NW','SeqOnly_PairRidge','Reranker','Protenix','门控','事后互补上限'],([c]+[val(c,x)for x in stages]for c in groups))
def checks(b):
 return table(['分组','NW → Reranker','PairC2F → DualGeom','SeqOnly_NW → SeqOnly_PairRidge','Protenix → Gate'],([c]+[delta(ab(c,b,'rank1',t)) for t in ['A_NW->Reranker','A_PairC2F->A_DualGeom','SeqOnly_NW->SeqOnly_PairRidge','Protenix->Gate']]for c in groups))
def sensitivity():
 def show(d):return f"{d['delta']:+.3f} [{d['CI'][0]:+.3f}, {d['CI'][1]:+.3f}]"
 return table(['原组','T3 候选重叠 PDB 数','去重叠后 PDB 数','去重叠后改善 Å [95% CI]'],([c,C[c]['n']-q['n'],q['n'],show(q['A_NW->Reranker'])]for c,q in S['excluding_dev_by_group'].items()))
def appendix():
 t=['# T5 各层与预算的全部读数','取值和配对规则见 [主报告](T5_REPORT.md)。原始指标列为均值 / 中位数。首选为锁定顺序第一名。列表最优按同一个全链 RMSD 最低的候选统计。TBM 取前四，Protenix 取五个样本。正差代表新方法在相应指标上改善。按 PDB 配对的名义 95% 区间未经多重校正。完整五指标区间见 [对比表](t5_contrasts.tsv)。']
 for c in C:
  t+=['## '+c]
  for b in ('20','40'):
   t+=['### '+b+' 个候选',results(c,b),'#### 全链 RMSD 的配对差',diffs(c,b),'#### 固定候选逐一配对，按查询取平均',bycand(c,b)]
 Path('T5_TABLES.md').write_text('\n\n'.join(t)+'\n')
if __name__=='__main__':appendix()
