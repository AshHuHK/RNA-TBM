"""Generate the signed-off Track 1 tables from raw paired observations."""
from summarize import *
import platform
import sys

def gate(ok):return 'PASS' if ok else 'FAIL'
def f(x):return '—' if x is None else f'{x:.3f}'
def ratio(x):return '—' if x is None else f'{x:.3f}×'
def delta(x):return '—' if x is None else f'{100*(x-1):+.1f}%'
def table(head,rows):
    return '\n'.join(['|'+'|'.join(head)+'|','|'+'|'.join(['---']*len(head))+'|']+
                     ['|'+'|'.join(str(x) for x in row)+'|' for row in rows])

def report():
    op=operators()
    shared=operators('shared_')
    timings=read('query_times.jsonl')
    q,buckets=query_panels(timings)
    parity=load(W/'parity_track1.json')
    shared_p=[load(W/f'parity_shared_{op}.json') for op in ('Op-A','Op-B')]
    assert len(q)==4 and len(timings)==72 and parity['passed'] and all(x['passed'] for x in shared_p)
    locks=read('locks.jsonl')
    assert len(locks)==9 and all(x['ok']for x in locks)
    assert all(a['end']<=b['start']for a,b in zip(locks,locks[1:]))
    shopeak=max(max(x['rss_upper_kib'],x.get('build_rss_upper_kib',0)) for x in read('shared_ops_times.jsonl'))/2**20
    peak=max(x['rss_upper_kib']for x in timings)/2**20
    qa=next(x for x in q if x['pair']=='AB')
    st=next(x for x in q if x['pair']=='SC')
    panels=parity['workers'][0]
    rows=panels['rows']
    assert panels['rows']==parity['workers'][1]['rows']
    byrow=next(x for x in timings if x['kind']=='B')['queries']
    fixed=qa['fixed']
    first=qa['first']
    oc=parity['operators']['panels']
    tab1=table(['进程','任务','热原版 s','热候选 s','配对加速','胜次','冷原版 s','冷候选 s','冷变化','热 P50 原/新 s','热 P95 原/新 s','P95 变化','裁决'],
        [[a['workers'],a['pair'],f(a['warm_ref']),f(a['warm_new']),ratio(a['speed']),str(a['wins'])+'/5',f(a['cold_ref']),f(a['cold_new']),
         delta(a['cold_ratio']),f(a['p50_ref'])+'/'+f(a['p50_new']),f(a['p95_ref'])+'/'+f(a['p95_new']),delta(a['p95_ratio']),gate(a['pass_speed'])]for a in q])
    tab2=table(['进程','任务','层','键','总链对','实际检查','P50 原/新 s','P95 原/新 s','P95 变化','变慢键'],
        [[a['workers'],a['branch'],a['bucket'],a['queries'],a['chains'],a['scanned'],
          f(a['p50_ref'])+'/'+f(a['p50_new']),f(a['p95_ref'])+'/'+f(a['p95_new']),delta(a['p95_ratio']),a['slower_keys']]for a in buckets if a['bucket']!='all'])
    tab3=table(['进程','表构造','面板','原式 s/遍','查表 s/遍','一次构表 s','热加速','8 遍含构表','回本 N','冷 1 遍','冷 2 遍','冷 8 遍','裁决'],
        [[a['workers'],label,a['op'],f(a['direct_s']),f(a['gather_s']),f(a['warm_build_s']),ratio(a['hot']),ratio(a['with_build']),a['break_even'],
          ratio(a['cold1']),ratio(a['cold2']),ratio(a['cold8']),gate(a['pass_speed'])]for label,ls in [('串行',op),('并行补测',shared)]for a in ls])
    tab4=table(['进程','B 表 MiB','单位化向量 MiB','热前建表 s','热前单位化 s','冷建表中位 s','冷单位化中位 s','全证据 RSS 上界 GiB'],
            [[w,f(a['bytes']/2**20),f(a['unit_bytes']/2**20),f(a['build_s']),f(a['unit_s']),
              f(md(z['build_s'] for z in timings if z['kind']=='B' and z['workers']==w and z['phase']=='cold')),
              f(md(z['unit_s'] for z in timings if z['kind']=='B' and z['workers']==w and z['phase']=='cold')),
              f(max(z['rss_upper_kib']for z in timings if z['kind']in 'AB'and z['workers']==w)/2**20)]
             for w in (1,4) for a in [next(z for z in timings if z['kind']=='B'and z['workers']==w and z['phase']=='warm')]])
    # Sum of per-worker stage times is intentionally separate from elapsed wall time.
    stages=[]
    for w in (1,4):
        for branch in ('A','B'):
            batches=[r for r in timings if r['workers']==w and r['kind']==branch and r['phase']=='warm']
            stages.append([w,branch]+[f(md(sum(x[k] for x in z['queries'])for z in batches))
                                     for k in ('classify_s','intermediate_s','pack_s','write_s')])
    tab5=table(['进程','实现','准备和分类 s','中间读写 s','重排和打包 s','最终写入 s'],stages)
    verdict={a['pair']+str(a['workers']):gate(a['pass_speed'])for a in q}
    verdict.update({a['op']+str(a['workers'])+'_serial':gate(a['pass_speed']) for a in op})
    verdict.update({a['op']+'4_shared':gate(a['pass_speed'])for a in shared})
    save(W/'parity.json',parity)
    save(W/'verdict.json',dict(bit_parity=True,verdict=verdict,full=q,operators=op,supplementary=shared))
    desc='，'.join(str(w)+' 进程 '+pair+' '+gate(a['pass_speed'])+'（'+ratio(a['speed'])+'）' for pair in ('AB','SC') for w in (1,4) for a in q if a['pair']==pair and a['workers']==w)
    report=f"""# Track 1 · RNA Template 的 CPU 等价重放

60 条隔离开发查询全部通过逐位校验。AB 比较完整证据的基线和优化版本，SC 比较标准档的穷举和按需提名。{desc}。首次串行构表在四进程稀疏面板上未过 8 遍摊销门槛。保留首次记录后，另以单份共享表并行构造复测，Op-B 四进程含建表 8 遍 {ratio(shared[1]['with_build'])}，{gate(shared[1]['pass_speed'])}。所有速度比均为原耗时除以候选耗时。只对这份冻结开发面板、该节点和上述输出契约有效。

## 1. 验证范围

- 使用已签字规格 v1 与 audit/PHASE1_FROZEN_MANIFEST.json，SHA-256 为 {digest(MF)}。只核对配置明确许可的 82 项源码、投影和输入。只从冻结投影读取 2,171 个 UID 的 Ri、PP 和查询清单，使用开发折 7,695 池行，逐键用原 dev=True 资格码和日期规则复核候选。未打开全查询或全序列表，未进行训练或结构预测。
- 60 键共 70,773 对结构、19,728 对 UID、130,192,756 个 mode 0 格、603,032,992 个单遍链格。资格、实际检索行、两档全部映射与计数、提名、四图、15 特征（含 medoid）、分数、排序、紧凑数组和账本逐字段相同。A/B 共 {sum(k.startswith('A_B') for k in panels['fields'])} 个数组字段逐位零差，最大绝对差 0。标准档按 A→穷举标准档 S→按需 C 逐级比较。1 和 4 进程下均 60/60 的 rank-1、有序及集合 top-8/top-4 匹配，含空档。72 批快照均交叉核验，见 parity_track1.json、query_hashes.jsonl。
- 本面板标准档选中 {panels['counts']['top8_slots']} 条，高档 {panels['counts']['top4_slots']} 条。标准档不足 8 条的键有 {sum(x['n_std']<8 for x in rows)} 个，高档少于 4 条有 {sum(x['n_high']<4 for x in rows)} 个，其中高档空 {panels['counts']['top4_empty']} 个。合格配对中未对齐 {sum(x['unmapped']for x in rows)} 对，可用位少于 2 的有 {sum(x['low_usable']for x in rows)} 对。检索分同值的重复项 {sum(x['tied_retrieval']for x in rows)}，档内重排同分重复项 {sum(x['tied_scores']for x in rows)}。
- {len(parity['adversarial']['checks'])} 项定向检查通过，覆盖并列、重复 PDB/UID、N、19/20、重复散加、无边、C1′ 缺失、单可用位、无映射、仅高档、全空、固定点和第 20 个提名停止。算子另验 18 Å 阈值、NaN、重复和空索引。
- A 与 B 共享冻结定义。ref_replay.py 核对源码哈希，只抽取指定纯函数、初始化与分类/打包语句，替换为开发折参数和本地投影路径。入选元数据不补造白名单以外的 tpl_date_sources，开发键由 template_id 绑定。保留 pack.py 的 legal 行集合与实际检索行，后者逐键与冻结清单一致。没有发布生产索引。

## 2. 端到端查询段

{tab1}

AB 从 prep 到写完同内容的证据、紧凑数组与 JSON，含中间 NPZ 写入与读回。SC 只从 prep 到标准档 top-8 返回，两边均无高档、无全证据写盘，复核用数组在计时结束后保存。SC 两边均用未加速的几何算子，以隔离提前停止的影响。每次都重算每个查询，禁止复用答案。C 实际检查 {st['scanned']:,}/70,773 行（{100*st['scanned']/70773:.2f}%），其余行不产生证据。严禁将 C 当作双档替代。

B 复用逐模板行的 FP64 表、定向边和 UID 单位化向量。每批有 {qa['calls']:,} 次 pairmap，包含 {qa['calls']-70773:,} 次提名复核。零边 {qa['no_edges']:,} 次，无首轮有效边 {qa['no_first']:,} 次，首轮后无有效边 {qa['no_second']} 次，执行第二次修正 {qa['second']:,} 次。严格固定点仅计第一次修正前后有序边掩码和有序 v 均相同，{fixed:,}/{first:,} = {100*fixed/first:.2f}%（相对全部调用 {100*fixed/qa['calls']:.2f}%）。保留原有散加顺序和间隙同分的优先级。此次按组合改动计时，无法从组合加速单独估计各项贡献。

{tab4}

下表为每轮按查询累加的阶段秒数，取五轮中位数。并行时各进程时间相加会大于墙钟。

{tab5}

## 3. 边界与失败桶

{tab2}

长度超过 256 的查询只有 2 条，零边只有 1 条，另有 51 条查询没有高档命中。所有查询均凑满了 20 个标准档提名。对缺少合格模板的查询，C 仍可能扫完整池。\n\n热态延迟按同一桶全部五次的逐键服务时间汇总，四进程下包含同跑的资源竞争，不计排队。变慢键按每键 5 次中位数判定。空桶不外推结果。短档用标准不足 8、高档不足 4、标准提名不足 20 分列。query_buckets.tsv 还给出按键取中位再求 P95 的敏感性口径，便于核对。

## 4. 几何算子

{tab3}

- 仅此算子面板按早期 8,205 链结构池取行。Op-A 共 {oc[0]['indices']:,} 个有限源位置和 {oc[0]['elements']:,} 个元素，Op-B 共 {oc[1]['chains']:,} 条非空链、{oc[1]['indices']:,} 个端点和 {oc[1]['elements']:,} 个元素，另检 {oc[1]['empty']:,} 条零边链。全表 685,287,088 B，低于 1 GiB。两组 uint64 差异均为零。四进程共享补测也逐位相符。稀疏访问按 cWW 两端展开，真实查询的映射分布另由 AB 验收。
- 热态截取 8 遍的第 1、2、8 遍累计时间，主表取 8 遍热配对比中位数。回本 N 取 ceil(本次热前建表时间 / (原每遍中位秒数 − 缓存每遍中位秒数))，差值非正则无回本点。8 遍含构表按逐对比值取中位数。冷 1、2、8 遍比值包含新进程启动、读入、组任务和进程池准备，分母与热前一次建表不同。首次四进程测试中，原式计算由四进程分摊，建表仍由一个进程完成，因此稀疏访问 8 遍尚未回本。
- 后续独立补测沿用两组同序输入、同一门槛和访问循环。四进程按平方长度划分模板，在同一匿名共享映射的不相交区间构表，计入分配、划分、fork 与回收。仍构完整表，未剔除稀疏面板中的空行成本。原 AB 查询计时沿用串行构表，没有用补测结果回填。完整原始和补测分开存档。

## 5. 复现、环境和判据

本机 {platform.node()}，Python {sys.version.split()[0]}，NumPy {np.__version__}。CPU 48–63,112–127，1 或 4 个单线程计算进程，BLAS/OMP/MKL 单线程，GPU 不可见。查询 RSS 保守上界 {peak:.2f} GiB，共享建表补测上界 {shopeak:.2f} GiB。RSS 按各进程历史峰值之和，共享页会重复计算，此值高估瞬时物理占用。计时窗 {locks[0]['start']} 至 {locks[-1]['end']}，含等待。每一正式窗口独占 audit/TIMING_LOCK，详见 locks.jsonl。

每种实现用 3 个全新解释器进程分别测冷启动，不驱逐系统页缓存，操作系统和共享盘缓存可能已经热。热态同场预热后 5 轮 AB/BA 交替，按逐轮原版秒数除以新版秒数取中位，单独保留两侧中位时间。热态不含编译、输入哈希和一次性建表。冷态从发起子进程到完成输出，不含父进程事后读取哈希。文件计时至 close 返回，不声称持久介质同步写入。逐键 P95 用 NumPy 默认线性分位。

冻结硬门要求逐位相同。AB 热态中位 ≥1.30×，至少 4/5 胜，冷批中位与热单条 P95 恶化均 ≤10%。SC 热态 ≥2.0× 且 P95 无回退。算子热态分别 ≥2.0×，Op-B 八遍含构表 ≥1.25×。各门独立，既有冷库准备、Rfam、编码、消费侧及结构准确率均不在此计时内。

在获得授权的空白复现目录中使用本目录的 Python 源文件，保留与 audit 同级的目录结构。按以下顺序运行，正式计时脚本自己持锁。只在空白输出目录执行，避免合并不同会话的原始记录。

~~~bash
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/tmp"
mkdir -p "$TMPDIR"
taskset -pc 48-63,112-127 $$
python3 -B common.py
python3 -B bench_ops.py parity
python3 -B bench_ops.py
python3 -B audit_track1.py adversarial
python3 -B bench_replay.py trial
python3 -B bench_replay.py formal
python3 -B bench_shared.py
python3 -B audit_track1.py
python3 -B report_track1.py
~~~

query_times.jsonl、ops_times.jsonl、shared_ops_times.jsonl 为原始记录，query_hashes.jsonl 保存每一批产物的哈希。runs 按 1/4 进程和 A/B/S/C 保留最终数组快照。parity_track1.json（同 parity.json）收录全字段尺寸、逐位差异、按键入选与并列统计，parity_shared_Op-*.json 为补测校验。verdict.json 与各 TSV 为汇总，SHA256SUMS 覆盖交付目录。
"""
    (W/'TRACK1_SUMMARY.md').write_text(report)
    print(verdict,desc)

if __name__=='__main__':report()
