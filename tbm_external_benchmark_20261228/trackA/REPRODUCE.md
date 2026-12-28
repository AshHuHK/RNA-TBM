# Track A 复现与审计

## 只读核验

在交付目录运行 `taskset -c 32-47,96-111 sha256sum -c --quiet SHA256SUMS`。清单覆盖本目录内全部常规文件，清单本身由 §237 的独立摘要锚定。每个 `bundles/<id>/bundle_manifest.json` 同时给出 47 个 NPZ 的文件摘要和预测 JSONL 的摘要。

跨进程的输出摘要由 `common_a.bundle_hash` 计算。对 `[predictions_jsonl_sha256,coord_files]` 排序键、无多余空格、UTF-8 JSON 编码后取 SHA-256。创建时间、标题、目录和性能日志不进入该值。重建核对每个有效槽的 FP32 坐标、单调映射、直接 C1′ 掩码、覆盖度、模板行、UID 和 PDB。盲选直接预测只占一个槽。精度评估由 AGY 解封后另行执行。

## 环境与写入范围

原运行位于 `/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_benchmark_20261228/trackA_ours_and_3d`。已封存目录应保留原状。重跑需在同节点经授权的空白同级工作目录中仅复制随附的 Python 文件，保持相邻 `../audit` 及上游冻结文件不变。`guard.py` 依据工作目录的绝对位置确定上游根目录。所有缓存、Infernal 临时文件、权重运行时缓存和输出限于新工作目录。共用锁仅由原始合同模块取得，锁的路径及记录格式保持不变。

以下命令在该空白目录执行。使用交付节点原有的系统 Python、Python 3.12 环境及其原生共享库。每次执行均需满足冻结的 CPU 亲和性和线程限制，保持 Python 断言开启。

```bash
set -eu
export CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda"
export CH=/inspire/ssd/project/sais-bio/public/xiangwenkai_zh/group_sync_20261222_4090/codex1
export REPLAY_FROZEN=1 PYTHONDONTWRITEBYTECODE=1
mkdir -p tmp/cuda tmp/mpl
run_track_a() {
  local mode_name="$1"
  shift
  P0_MODE="$mode_name" taskset -c 32-47,96-111 python3 -Bu "$@"
}
run_track_a sanity sanity.py
run_track_a export export_a.py
run_track_a v05 locked_child.py v05_pass1
run_track_a report verify_v05.py
run_track_a F offline_a.py
run_track_a F guard_check.py
P0_FRESH=1 run_track_a F guard_check.py
run_track_a F dispatch_a.py
run_track_a G tier_g.py
run_track_a report compare_a.py
run_track_a geometry control_geometry.py
run_track_a geometry control_packed.py
P0_FRESH=1 run_track_a F control_f.py pilot01
P0_FRESH=1 run_track_a F control_f.py 4cold_1 1cold_1
GPY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix1/bin/python
P0_MODE=F taskset -c 32-47,96-111 "$GPY" -Bu control_replay.py
export PYTHONHASHSEED=159 PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false MKL_DYNAMIC=FALSE TORCHINDUCTOR_COMPILE_THREADS=1
export MPLCONFIGDIR="$PWD/tmp/mpl" TORCH_HOME="$PWD/tmp/torch" XDG_CONFIG_HOME="$PWD/tmp"
P0_MODE=F P0_FRESH=1 taskset -c 32-47,96-111 "$GPY" -Bu ts_diagnostic.py
run_track_a report ts_diagnostic.py
P0_FRESH=1 run_track_a F group_f.py 1cold_2 4cold_2 4cold_3 1cold_3 4warm_1 1warm_1 1single_1
run_track_a report validate_a.py
P0_MODE=G taskset -c 32-47,96-111 "$GPY" -Bu tier_g.py --online-runtime
run_track_a report verify_delivery.py
run_track_a seal seal_a.py
```

整轮复现不需要任何真值。独立的 `control_replay.py` 将归档特征送入在线 Python 环境，`ts_diagnostic.py` 的 F 模式仅导出一批重新计算的二维数组，report 模式事后核验摘要和分数差。诊断不参与模型选择。归档运行的速度仅与该次回放绑定，二维差异核验不参与速度统计。原实验的各入口均独立获取 `TIMING_LOCK`，两条轨道排队时的实际先后顺序见 `locks_trackA.jsonl`。上面按依赖关系串行列出。原调度器启动 4 工与单工首批后，在下一批尚未取得锁、且无子进程时改为分组排队。其余各解释器在同一独占区间内串行启动，子区间见 `F_series_windows.jsonl`。原几何精简传输启动器在排队期间更正了止损时钟来源，实测用首次全池搜索取得锁的时间作为起点。冷启动包括进程创建、依赖导入、库和权重校验、输出写盘。进程退出时间及资源独立记录在 `*_resources.json` 中。各阶段从真实时钟读取，复现时不要求耗时、PID 和时间戳相同。

## 数值对照与版本选择

首次归档回放在系统 Python 3.11 与 MKL 下运行，在线版使用 Python 3.12 与 OpenBLAS。统一在后者回放 F 和 G 后，`canonical_runtime.py` 检查所有候选顺序、Top-4 模板、映射和坐标均与首次回放相同，再发布与在线环境一致的版本。保留 `runs/mk_controls/` 下的首轮输出及核验。原始计时行保持原样。归档回放的原始阶段 `archived_replay` 及 `shared_3d_replay` 对应 MKL，带 `_online_runtime` 后缀的阶段为同环境对照。实际摘要和目录对应表在 `runtime_bindings.json`，逐轮绑定在 `verified_performance.json`。历史盲记录只用于结果验收。

## 方法边界

- `sanity.py` 检查 17 项冻结输入、6 条开发样例、负例和全部合法行。`export_a.py` 在盲态校验归档预测及筛选结果后发布共享目录。PDB 为三位小数，GPU 检索与重建用未舍入 NPZ。所有 5 样本只供 T5b 置信度及一致性计算与复核。
- `guard.py` 在公共模块导入时给 Python 的 open 和 ctypes.dlopen 注册审计钩子。`guard_check.py` 仅生成模拟审计事件。F 的 T5b 来源限于 align3、omni、affine.so 和冻结系数。回放可读两类归档特征，现场版本进一步拒绝全部 T5 资产。PyTorch 解释器所在虚拟环境目录名包含 protenix1，该解释器仅提供通用依赖。F 不载入结构预测权重、预测坐标、几何分支或三维筛选。模板自带的坐标用于冻结的模板物理特征与统一重建。原生外部工具的 I/O 由固定参数和输入目录约束，Python 审计钩子不拦截原生二进制的系统调用。
- `offline_a.py` 将已存在的 T1 逐位和池化特征按 2,362 个唯一模板序列重排。账本明确区分既有模型、特征和索引与本次建库成本。该阶段不读取查询，不使用查询命中表。
- `fresh_a.py` 使用盲序列，在线运行 RiNALMo-Giga、ViennaRNA、TS14k 及 Infernal。RiNALMo 原生注意力与 FP16 输出，TS14k 时间切分检查点为第 10,000 步。每条查询显式清空 Vienna 和特征缓存。按批次执行 cmscan、命中家族的 cmfetch 和 cmsearch、cmalign。各外部命令单线程，4w 模式最多同时执行 4 个 cmsearch。每个批次独立生成并清理临时文件。映射、20 候选、medoid 和预冻结的 pure ridge 由 `algorithms.py` 绑定经摘要验证的原始函数。所有重建调用合同函数。
- 单工模式让 CUDA 模型常驻。4 工模式在整个热运行期间保留主机权重和模板库，每批单独建立 GPU 工作进程，再退出并启动 4 个 CPU 工作者。该模式将设备初始化、传输、进程通信及退出全部计入。两种模式均每批重新计算所有查询。正式冷启动 3 次，另启进程预热 1 次后连续计时 3 次。独立单键延迟含每条的库检索、全部特征计算、重建和单条写盘，先预热 1 条后完整遍历 47 条。单键延迟的批量回封只用于摘要核对。
- `tier_g.py` 使用已发布的预测结构、6,016 对筛选清单和归档序列特征，重新计算几何映射及混合候选。重排器与 DualGeom 共用一次回放，不分摊或推算单方法端到端时间。`compare_a.py` 是独立事后核验，仅读取签名的 T5b 盲预测来对比候选、排序与映射。
- `v05_fresh.py` 从冻结的预测脚本提取初始化及运行函数。使用原始 v0.5.0 SHA-256 允许列表和相同参数，设置设备内存上限，重定向输出并替换输入检查为本轮盲清单。按长度递增处理。第一条单列，余下 46 条报告热态分位数。一轮实测只有一个冷启动，无法估计独立冷启动的分位分布。
- `geometry_a.py` 与 `geometry_packed.py` 使用同一 GeometryV1 适配器、同一冻结 CUDA 动态库及 P4 × I3。尺度为 1/d₀²，稳定降序后按 PDB 和 UID 双去重取 4。前者传输整个紧凑模板库且只计算合法行，后者只传输对应的合法坐标行。均先剔除模板内缺失 C1′ 的位置再将路径恢复至原始编号，逐对检查边界和单调性。原始分数、紧凑路径以及最终输出摘要分别核验。检索时间以已有预测结构为输入，不能单独代表从序列起的完整三维流程。
