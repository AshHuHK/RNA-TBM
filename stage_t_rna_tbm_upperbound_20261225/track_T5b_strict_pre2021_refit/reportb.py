from commonb import *
S=load('t5b_strict_pre2021_summary.json');C=S['cohorts'];B=S['locked'];Q=load('QC.json')
def table(headers,rows):
 return '\n'.join(['| '+' | '.join(headers)+' |','|:---'+'|---:'*(len(headers)-1)+'|']+['| '+' | '.join(map(str,x))+' |'for x in rows])
def d(c,b,h,s):return C[c]['budgets'][b][h]['scores'][s]
def result(c,b,s):
 return ' / '.join(f"{d(c,b,h,s)['rmsd_3bead']['mean']:.4f}"for h in ('rank1','best'))
def ci(c,b,h,k):
 r=C[c]['budgets'][b][h]['paired'][k]['rmsd_3bead']
 return f"{r['delta']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]"
def results(b):
 return table(['组别','查询/PDB','原 T3','仅换权重','早期网格','早期网格 NW','Protenix'],([c,f"{v['n']}/{v['pdb']}"]+[result(c,b,x)for x in ['baseline.Reranker','swap_only.Reranker','grid_branch.Reranker','grid_branch.NW','Protenix']]for c,v in C.items()))
def paired(b):
 k=['baseline.Reranker->swap_only.Reranker','baseline.Reranker->grid_branch.Reranker']
 return table(['组别','仅换权重 首选','仅换权重 前四','早期网格 首选','早期网格 前四'],([c]+[ci(c,b,h,t)for t in k for h in ('rank1','best')]for c in C))
def nw(b):
 return table(['组别','原 NW → 仅换权重','原 NW → 早期网格','新 NW → 早期网格','新 PairC2F → DualGeom'],([c]+[ci(c,b,'rank1',t)for t in ['swap_only.NW->swap_only.Reranker','baseline.NW->grid_branch.Reranker','grid_branch.NW->grid_branch.Reranker','grid_branch.PairC2F->grid_branch.DualGeom']]for c in C))
def coefs():
 return table(['特征','旧系数','仅换权重','早期网格'],([r['feature']]+[f"{r[x+'_coef']:+.5f}"for x in ('baseline','swap_only','grid_branch')]for r in S['coefficient_stability']['rows']))
def audit():
 rows=[]
 for key in ('dev','kept_audit','grid','fixed_fit','grid_fit','inference'):
  d=S['exposure'][key];rows.append([key,d['n'],d['pdb'],d['latest'],'0 / 0',', '.join(d['POST22']['seq_hits'])or '无'])
 return table(['阶段','实体','PDB','最晚日期','PDB 交集 POST22 / val39','POST22 同序列查询'],rows)
text=f"""# T5b 早期 PDB 开发集重拟合与两面板复核

**预设权重替换结果。** 固定 T5 已封存的对齐和候选，只用截至 2021-09-30 的开发数据重拟合 15 个特征。POST22 的 20 候选首选 RMSD 从 8.0455 变为 **8.0749 Å**，改善 −0.0294 Å [−0.2462, 0.1508]，6 胜、37 平、4 负。Best@4 从 7.2532 变为 **7.0101 Å**，改善 0.2432 Å [0.0004, 0.6589]。该区间下限接近零，且排除早期同序列查询后跨零。数据不足以证明新旧模型等效。

**历史网格也需要隔离。** 直接复用旧映射仍保留旧网格的选择结果。为检验这一点，另以相同 T3 公式、相同备选值和原选择准则，在截止库重新选择全部对齐参数和岭回归强度。该分支的开发查询、网格、拟合候选和推理库与两个面板的 PDB 交集均为零。POST22 首选 / Best@4 为 **8.1795 / 6.9860 Å**。较新网格同池 NW 的首选改善 **3.2591 [1.4238, 5.3034] Å**。对照原 NW 仍改善 2.8280 [1.1679, 4.6693] Å，避免单靠基线变弱解释结果。

**结论范围。** 本轮消除了早期网格分支的这四类结构 PDB 重叠。旧面板分数在之前的阶段已知，外部 Rfam 模型有 2024 年的版本，RiNALMo 预训练语料的日期和重叠也未据此排除。日期结论限于开发及检索 PDB。对后续文稿，建议使用“按 PDB 时间截断并重拟合的复核”，不宜称为从未使用过的独立测试或所有先验均早于截止日。

## 20 个候选

下表为相同紧凑构筑、相同共享评分口径下的平均三珠 RMSD，按首选 / 前四最优列出，单位 Å。Protenix 取前五最优。各分支均不拼接。前四或前五最优按真值挑选，其他指标随同一个最优候选报告。

{results('20')}

### 相对原 T3 重排器的改善

{paired('20')}

各列为参照误差减新方法误差，正值表示改善，括号内是 95% 逐 PDB 配对区间。旧权重、仅换权重和早期网格的键名依次为 ~baseline~、~swap_only~ 和 ~grid_branch~。

### 参照变化及对齐贡献

{nw('20')}

- 排除与早期模板完全同序列的五条后，余 42 条，早期网格首选 8.8463 Å，同池 NW 12.4015 Å。单链排除三条后余 26 条，改善 5.0575 [3.0580, 7.3177] Å。该排除只针对全序列相同，不能保证远近同源全部排除。
- 在 17 条清单标记的新颖单链上，早期网格首选相对同池 NW 改善 6.7028 [4.0797, 9.6770] Å。多链来源的 18 条主链首选改善区间跨零，Best@4 回退 2.1785 [0.5912, 3.9045] Å。该组仅有第一条链作为输入，无法由这组结果单独断定性能变化的物理原因。
- val39 的 cut2021 保留 39 个查询并按 35 个 PDB 整簇重采样。仅换权重的首选改善 0.5432 [0.0005, 1.2687] Å，30 条保持原首选。独立早期网格相对旧重排器改善 0.0831 [−0.7218, 0.8750] Å。两个网格的候选集合会不同，只有仅换权重列可用于隔离系数变化。
- POST22 上独立早期网格相对 Protenix 的首选改善 0.5599 [−0.5309, 1.8149] Å，val39 为 −0.7214 [−2.5683, 1.6946] Å。两组均不足以推出首选优于 Protenix。

## 40 个候选

{results('40')}

{paired('40')}

## 结构隔离及拟合

{audit()}

- 按日期筛选 4,966 个模板，3,473 个 PDB、2,362 条唯一序列。以同 PDB、同序列或长度比 ≥0.85 且 LCS/较短长度 ≥0.85 合并，得到 858 个分量。沿用 T3 的分层及种子 159，选择 60 个分量各一条为开发查询。去掉整个开发分量共 425 条后，保留 4,541 个候选。独立检查 8,328 对长度相容的开发查询与唯一候选，最大 LCS 比为 0.83333。见 [审计](EXPOSURE_QC.json)。
- 两个拟合分支在 60 条开发查询上各使用 32 个候选，共 1,920 对。按查询中心化特征及负 log(1+RMSD) 目标，五折按分量分开，岭参数从 0.003、0.03、0.3、3.0 中选取。交叉验证仅用于开发选择。旧、仅换权重、早期网格的参数依次为 3、0.3、0.003。
- 在早期网格中，池化余弦、家族支持、残基余弦权重从 0.2、0.2、8 变为 1.2、0.6、1.5。软锚点、二级结构混合、茎和配对系数仍为 5、0.9、1.5、2.4。保留原 pLDDT ≥ 50 且 pTM ≥ 0.33 的门槛和融合规则。复用封存的逐残基表征、TS14k、ViennaRNA、Rfam、Protenix 和截止库 3D 候选。仅独立早期网格重算受变动影响的名单、映射与特征。
- 两个大型开发家族 RF02541、RF02546 在 CM 搜索前沿用固定的 0.5–2 倍长度规则，分别保留全部 667 和 62 条相容唯一序列，搜索空间和过滤参数按原库 0.964317 Mb 固定。RF00005 对照的 149 个有效命中均与全库扫描一致，见 [长度检查](RF_LENGTH_QC.json)。开发数据还包含一条与 8thv 同序列的早期查询，精确序列过滤组已排除。
- 两个面板的分组从已提供清单读取。val39 与整个早期库的精确序列交集为零。原分支只做对照。两阶段都没有根据本轮评估结果回调任何参数。

## 系数稳定性

下表为各自标准化后的系数。原系数与仅换权重的余弦为 0.9100，Pearson 相关 0.9082，13/15 同号。变号项为 ~seq_id~ 和 ~pair_support_frac~。改用各自尺度还原的有效系数后，余弦为 0.8635。独立早期网格与原系数的标准化余弦为 0.7756，12/15 同号，有效系数余弦 0.7224。该分支还改变了特征分布。各个权重和标准差见 [系数长表](coefficients.tsv)。

{coefs()}

## 时间线与核验

- 00:38:42 UTC 完成开发文件 367 项及模型锁定，00:39:19 UTC 完成 262 项盲态清单，00:39:30 UTC 打开测试坐标。2026-12-25，GPU 0 只用于早期开发查询的 TS14k temporal。两个评估面板未重跑预测网络。
- 每个面板内部按 PDB 有放回抽取 10,000 次，同一 PDB 包含的所有查询一起进入，每次按查询等权求均值，种子 163。报告差值的 2.5% 与 97.5% 分位数。次要对比未作多重校正。
- 从 8,600 行长表独立复算 992 个 RMSD 区间，最大误差小于 1e−12。旧排序跨双预算、双读数的 344 个模板 ID 和 RMSD 均与阶段 T3/T5 一致。检查了 172 份前四预测。见 [QC](QC.json)、[逐查询结果](t5b_per_query.tsv)、[五个指标](t5b_aggregate.tsv)、[配对统计](t5b_contrasts.tsv) 及 [汇总](t5b_strict_pre2021_summary.json)。
- ~ridge_pre2021.json~ 仅用于替换原排序权重。~ridge_grid.json~ 配合早期网格的映射。两者及原对照均列入 ~LOCKED_T5B_PRE2021.json~。仅替换权重的前四见 ~swap_preds/~，独立早期网格的前四见 ~strict_preds/~。预测文件内含坐标、掩码、按余弦计算的启发式置信、模板编号与排序分。
- 模型锁 ~{S["unlocked"]["lock"]}~
- 盲态清单 ~{S["unlocked"]["blind"]}~
""".replace('~',chr(96))
Path('T5B_REPORT.md').write_text(text)
