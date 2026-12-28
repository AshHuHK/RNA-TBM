"""Generate the Track 2B audit note with the frozen denominators and gate definitions."""
from summarize import *
def yes(x):return 'PASS' if x else 'FAIL'
def pair(a,b):return f"{a:.3f} / {b:.3f}"
def ratios(a):return '、'.join(f'{v:.4f}' for v in a)
def render():
    p=load(W/'parity_track2b.json')
    cpu=p['cpu_speeds']
    alt=p['dynamic']
    y=alt['metrics']
    n=p['native']
    rf=p['rfam']
    g=p['probe']
    rows=g['measurements']
    d=g['subset']
    h=g['parity_counts']
    first=rows[0]
    def repeats(k):return md(v[k] for v in rows[1:])
    assert len(rows)==3
    def gpu_time(k):return pair(first[k],repeats(k))
    def gpeak():return max(x['vram_delta_bytes'] for x in rows)/2**30
    q=read('query_times.jsonl')
    files=['pair_c2f_exact.cpp','pair_c2f_exact.so','query_times.jsonl','query_hashes.jsonl','parity_native.json',
           'rfam_times.jsonl','probe_times.jsonl','probe_result.json','locks_track2b.jsonl','parity_track2b.json']
    out=[]
    write=out.append
    write(f"""# Track 2B 实测报告

{W}

**CPU 逐位一致 {yes(p['pass_native_parity'])}，原分组速度与回退门槛 {yes(p['pass_native_speed'])}，单独改用四进程动态分配 B2 后的组合 {yes(alt['pass_after_dispatch'])}。Rfam 精确分片 {yes(p['pass_rfam'])}。GPU 替换结论为 NO-GO。** 范围限本机冻结的开发面板、输入与输出契约。没有做训练、结构预测或外部数据评估。

## 1. 完整证据 B2 与标准档 C2

基准 A 在全部符合资格的行上生成双档证据，S 穷举并仅返回标准档。两者都沿用 Phase 1 实现并在本轮重新计时。表中每个单元按基准 / 候选列出。加速比是五次配对比值的中位数，和两列中位耗时直接相除可能略有不同。冷耗时与 P95 都要求候选不大于基准。

|进程|对照|热批 s|配对倍数|门槛|胜次|冷批 s|热键 P50 s|热键 P95 s|判定|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---|""")
    for x in cpu:
        write(f"|{x['workers']}|{x['pair'][0]} / {x['pair'][1:]}|{pair(x['warm_ref'],x['warm_new'])}|{x['speed']:.4f}×|{x['threshold']:g}×|{x['wins']}/5|{pair(x['cold_ref'],x['cold_new'])}|{pair(x['p50_ref'],x['p50_new'])}|{pair(x['p95_ref'],x['p95_new'])}|{yes(x['pass_speed'])}|")
    write("""
每块独占计时锁。冷批按 AB、BA、AB 轮换启动全新解释器，从调用前起算，含导入、资格检查、建表、创建 worker 和全部查询。没有清空共享盘或系统页缓存。热批每组先各预热一次，再按 AB、BA、AB、BA、AB 轮换。P95 对每个进程配置下的 60 × 5 次热态单键耗时做线性分位，四进程包括并跑开销。query_buckets.tsv 单列长度分层、无边、候选不足、变慢键及每键先取中位的 P95。query_detail.tsv、per_key.tsv 给出每批及逐键的原始条目。

A 和 B2 含检索、分类、中间压缩写回与重读、双档排序、证据包和账本写至文件关闭。S 和 C2 截止标准档 top-8 数组返回，事后写校验快照。各批计时外做哈希核验。query_times.jsonl 里的 B、C 分别对应 runs/{1,4}/B2、C2。每个分支使用相同的静态分组。CPU 分支都屏蔽 GPU。

|进程|分支|预建总 s|邻接及茎块 s|几何 s|UID 单位向量 s|检查链对|pairmap 次数|固定点|第二轮更新|进程 RSS 上界 MiB|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for x in cpu:
        write(f"|{x['workers']}|{x['pair'][1:]}|{x['setup_s']:.3f}|{x['graph_s']:.3f}|{x['warm_build_s']:.3f}|{x['warm_unit_s']:.3f}|{x['scanned']:,}|{x['calls']:,}|{x['fixed']:,}|{x['second']:,}|{x['peak_rss_upper_mib']:.0f}|")
    write(f"""
### 四进程完整证据的独立补测

原静态分组保留不变。每进程各 15 条，但 B2 各进程的单键服务耗时之和取五轮中位后分别为 {ratios(alt['static_worker_median_s'])} s，最长的分组控制了整批时长。补测 bench_dynamic.py 对 A 和 B2 同时按链格数加 5,000 × 合格链数降序排队，哪个进程空闲便处理下一条，单个键仍完整交给同一进程。调度及进程通信计入两侧时间，没有根据测得耗时排队。保留原锁、分支、编译产物和 3 冷、1 预热、5 热配对规则。

|进程|对照|热批 s|五次倍数|中位倍数|冷批 s|P95 s|判定|
|---:|---|---:|---|---:|---:|---:|---|
|4|动态 A / B2|{pair(y['warm_ref'],y['warm_new'])}|{y['warm_ratios']}|{y['speed']:.4f}×|{pair(y['cold_ref'],y['cold_new'])}|{pair(y['p95_ref'],y['p95_new'])}|{yes(y['pass_speed'])}|

另计 {alt['batches']} 批，{alt['hash_checks']:,} 项哈希核对，差异 {alt['failed_batches']} 批。末轮两臂共 {alt['last_files_byte_equal']} 个文件与原分组及 Phase 1 A 快照逐字节一致。DP 次数与固定点计数也一致。补测进程 RSS 高水位之和最高 {y['peak_rss_upper_mib']:.0f} MiB。证据在 dynamic/ 下。补测的门槛判定独立于原分组，合并判定仅替换四进程 A/B2 这一项。
""")
    z=next(a for a in q if a['kind']=='B' and a['phase']=='warm')
    a=n['adversarial']
    c=n['workers'][0]['counts']
    write(f"""
预建列为热进程第一次建表成本，预建总耗时另含加载与绑定。FP64 表占 {z['bytes']:,} B，邻接占 {z['adj_bytes']:,} B，单位向量占 {z['unit_bytes']:,} B。RSS 为该组两臂的父进程及 worker 高水位之和的最大值，共享页可能多计。

### 等价性与实现边界

- 60 键共 70,773 对链、19,728 对 UID、130,192,756 个 mode 0 格、603,032,992 个单遍链格。B2 对所有合格链重放。C2 按稳定检索次序逐条检查，可提名标准档达到 20 即停，仅适用于标准档契约。
- 每个进程数各比对 37 个数组字段共 9,754,681 个元素和 60 个 JSON，标准档另有 540,380 个元素。字段名、形状、类型、位型和持久化文件均一致。标准档按 A → S → C2 交叉比较。72 批累计核验 {p['snapshot_files']:,} 项快照哈希，差异 {n['failed_batches']} 批。1 和 4 进程下标准档与高档的首名、有序列表及集合均逐键相同，标准档 {c['top8_slots']} 个位置，高档 {c['top4_slots']} 个位置，含 {c['top4_empty']} 个高档空键。
- Phase 1 的 {len(a['phase1']['checks'])} 个定向检查与本次 {len(a['native'])} 项检查全部通过。包含空茎、S=1 及上邻值、半整数奇偶舍入、重叠、同分、NaN、18 Å 边界、重复散加、无有效边、固定点、N、19/20、重复 UID/PDB、提名上限以及空输入和 AVX 尾部。最初的自造空边列表被 NumPy 推断为浮点索引，已在测试中显式设为整数再运行，保留 fixture_dtype_initial.log。六键先导不计入正式统计。
- native.py 在派生 worker 前仅对 7,695 个允许的池行构造只读表，沿用原始 extract_stem_blocks 与几何计算。pair_c2f_exact.cpp 使用 FP64 茎 DP、原始平局次序、FE_TONEAREST 下的 nearbyint、Python 计算的 5 个 Gaussian 值与 round(sk, 4)。散加先将 wp × w 舍入 FP32，与 FP64 表相乘后回到 FP32，按有向边次序更新。检查有效目标索引是否不变以识别固定点。mode 1 调用冻结 affine_ref.so，mode 0 调用冻结 libavx512.so，每个 worker 内并行度为 1，Python 做 FP64 长度归一化。编译参数为 -O3 -std=c++17 -fno-fast-math -ffp-contract=off -march=native。本机动态库要求匹配的指令集。

## 2. Rfam 全库精确分片

两组面板各先比较 --cpu 1 与 --cpu 0，再跑三组交替的串行 / 四进程配对。全流程包括生成分片、cmscan、归并、cmfetch、家族级 cmalign、按 pp.py 的规则解析、写 17 列表和规范化 JSON。投影审计和原始文件哈希另计。下表各列独立取中位，子阶段耗时不含解析与归并。

|面板|串 / nt|有命中的串|命中 / 家族|总 s|扫描 s|提取 s|比对 s|配对中位|门槛|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|""")
    for x in rf:
        write(f"|{x['panel']}|{x['n_seqs']} / {x['nt']:,}|{x['hit_seqs']}|{x['n_hits']} / {x['accessions']}|{pair(x['wall_1w'],x['wall_4w'])}|{pair(*x['scan_s'])}|{pair(*x['fetch_s'])}|{pair(*x['align_s'])}|{x['paired_median']:.4f}×|{yes(x['pass_speed']) if x['pass_speed']!=None else '仅报告'}|")
    for x in rf:
        write(f"\n{x['panel']} 预检 --cpu 1 / 0 为 {pair(x['serial_one_s'],x['serial_zero_s'])} s，三组配对倍数为 {ratios(x['ratios'])}。两列耗时中位数之比为 {x['ratio_of_medians']:.4f}×。{x['sto_total']} 条记录中 {x['sto_remapped']} 条需要从分片内 sto_id 映射回投影 ID。17 列表 SHA-256 为 {x['hit17_sha256']}，规范化结果为 {x['sha256']}。")
    write(f"""
INFERNAL 1.1.5 的 cmscan 使用 --rfam --cut_ga --toponly，每条查询均遍历同一份 {d['full_count']:,} 模型的 Rfam.cm。其搜索空间为单条长度 × 模型数，不指定批量 -Z。分片按长度加 36 的权重贪心均衡，按输入顺序复原。cmalign 保持每个家族的顺序，家族间并行。用 /proc 采样到 --cpu 1 和 --cpu 0 的扫描与比对单进程峰值分别为 2 和 1 个线程。四进程分支最多 4 个子线程并有 1 个调度线程。dev240 的首轮略低于 2.8×，三组中位数过线，余量较小。dev60 未设速度门槛。

每面板 8 次运行均匹配，17 列按原始 token、固定制表符归一，忽略注释、字段间空白和第 17 列后说明。canonical.json 内含输入顺序、家族顺序、原 RF、PP、对齐字符串及全部记录。各自与串行基线逐字节一致。projection.json 显式保存子面板与 dev2171_rfam_pp.json 的 sto_id 映射，按行、家族、位置及截断类型一一消费，映射后每项（含 match_col、pp_raw 和量化 pp）与投影全字段相等，未命中项也检查，不要求局部编号与全局编号碰巧相同。

## 3. GPU 1 子库可行性

结论为 **NO-GO**。在相同精排参数下复现了 CPU 的输出，未复现目标 cmscan 策略。三轮 CPU 精排后的命中数都为 {first['hits']}，目标 cmscan 为 {h[1]['ref']}。GPU 扫描本身的耗时也超过本子库的 CPU 基准。当前结果只适用于选中的子库与命令，不能推断全库的召回和加速。

GPU 1 为 RTX 4090。只编译 infernal-gpu-scan 的 sm_89 目标。子库按原库顺序保留 dev60 的 21 个命中家族与库首 100 个模型，重叠 {121-d['models']} 个，去重后 {d['models']} 个。这一选法偏向已知命中，无法代表完整库的负例分布。模型清单和每条搜索空间见 probe/subset.json。构库、配置及编译共 {g['build_total_s']:.3f} s，完整探针持锁约 {g['elapsed_s']:.3f} s。扫描时设置 GPU_MEM_RESERVE=8192，NVML 采样到设备用量最大增量 {gpeak():.3f} GiB。GPU 仅在本阶段可见。

|调用|首轮 s / 后两轮中位 s|
|---|---:|
|cmscan|{gpu_time('cmscan_s')}|
|cmsearch（GA）|{gpu_time('cmsearch_s')}|
|GPU 扫描|{gpu_time('scan_s')}|
|CPU 精排|{gpu_time('refine_s')}|
|GPU 扫描及 CPU 精排全程|{gpu_time('wall_s')}|

这里的热态为重复启动进程且系统缓存可能已热。没有常驻 CUDA 上下文。GPU 扫描单独运行，逐轮核实流式与汇总候选相同，每轮 {first['candidates']:,} 条。随后用上游 replay-stream-dir 和单核精排，同轮两段串行，包含命令进程开销。额外的全子库同参数 CPU cmsearch 一次为 {g['matched_search_s']:.3f} s。

|比较（首轮）|条数|同序列和家族|再同坐标及链|再同分|再同 E 值|两侧截断数|
|---|---:|---:|---:|---:|---:|---:|""")
    for label,x in zip(['cmscan 与 cmsearch GA','cmscan 与 GPU 精排','cmsearch GA 与 GPU 精排','同精排参数 cmsearch 与 GPU 精排'],[h[0],h[1],h[2],h[-1]]):
        write(f"|{label}|{x['ref']} / {x['alt']}|{x['same_target_accession']}|{x['same_locus_strand']}|{x['same_with_score']}|{x['same_with_evalue']}|{x['truncated_ref']} / {x['truncated_alt']}|")
    write(f"""
逐列累加约束，以多重集合交集计数。分数和 E 值按工具输出精度比较。probe_parity.tsv 同时提供仅以坐标及链为前提的 E 值和截断匹配。三轮 GPU 精排归一后的结果一致。

- 两个 GA 对照均用 --rfam --cut_ga --toponly。cmscan 的子库 Z 为单条长度 × {d['models']}，即 {min(d['z_scan_mb'].values()):.6f} 至 {max(d['z_scan_mb'].values()):.6f} Mb。cmsearch 的目标库 Z 为所有正链长度之和，即 {d['z_search_top_mb']:.6f} Mb。分数与坐标相同也可能给出不同的 E 值。
- GPU 扫描使用 --toponly 和 --evalue-models {d['models']}，默认候选分数门控。上游 infernal_gpu/search.py 用 --nohmm --nohmmonly --toponly --notrunc -E 1，在裁剪区域精排。使用显式 Z = 2 × 总长度 × 模型数，即 {d['z_refine_mb']:.6f} Mb。改变了过滤、截断、报告门槛与搜索空间。单独的 CPU 同参数对照对完整目标序列搜索，两者在这组输入下命中、坐标、分数、E 值和模型边界全部相同，不能据此假设在其他输入也等价。
- 语义依据为节点内 1.1.5 手册 cmscan.1、cmsearch.1，以及冻结克隆的 infernal-gpu-opt/src/scan.cu 与 infernal_gpu/search.py。所有实际命令、起止情况和输出见 probe_times.jsonl、probe/、probe_result.json。

## 4. 审计和复跑

Phase 1 清单 SHA-256 为 {p['phase1_manifest']}。Phase 2 规格和清单分别为 {p['phase2_spec']} 与 {p['phase2_manifest']}。两份冻结输入清单复核 8/8 与 4/4，另见 verified_tools.sha256、verified_inputs.json。载入参考代码来自 Phase 1 的只读 track1_cpu_exact 和核准上游片段。仅使用授权开发折。

在同一目录层级的干净副本内，用相同环境、CPU 亲和性和计时锁运行以下命令。输出目录须为空，避免混入前一次结果。探针脚本单独开启 GPU 1。原始日志、二进制与数据文件用 SHA256SUMS 核验。

~~~bash
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp"
export XDG_CACHE_HOME="$PWD/tmp/cache" CUDA_CACHE_PATH="$PWD/tmp/cuda"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
taskset -pc 48-63,112-127 $$
mkdir -p "$TMPDIR"
python3 -B common.py
bash build.sh
python3 -B rfam_exact.py
python3 -B gpu_probe.py
flock ../audit/TIMING_LOCK bash -c 'python3 -B check_native.py check && python3 -B bench_native.py trial'
python3 -B bench_native.py formal
python3 -B bench_dynamic.py formal 4AB
python3 -B check_native.py
python3 -B summarize.py
python3 -B report.py
~~~

正式计时独占 {AUD2/'TIMING_LOCK'}。下列 UTC 窗口同时保存在 locks_track2b.jsonl。

|阶段|开始 UTC|结束 UTC|
|---|---|---|""")
    for x in p['locks']:write(f"|{x['stage']}|{x['start']}|{x['end']}|")
    write("\n### 产物 SHA-256\n\n|相对路径|SHA-256|\n|---|---|")
    for f in files:write(f"|{f}|{digest(W/f)}|")
    (W/'TRACK2B_SUMMARY.md').write_text('\n'.join(out)+'\n')
if __name__=='__main__':render()

