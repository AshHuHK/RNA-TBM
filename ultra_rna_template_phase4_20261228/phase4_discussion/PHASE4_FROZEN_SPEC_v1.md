# Ultra-RNA-Template Phase 4 冻结规格书（`PHASE4_FROZEN_SPEC_v1.md`）

> **三方收敛状态**：AGY × Codex #1（`§231`，`round1_p4_codex1.md`）× Codex #2（`§225`，`round1_p4_codex2.md`）**零阻塞共识**；用户已明确批准启动（`开始你最推荐的`）。
> **执行铁律**：严禁改动 Phase 1/2/3 冻结产物与任何上游数据集；新建隔离执行树 `phase4_exec/`；唯一排他计时锁 `phase4_exec/audit/TIMING_LOCK`；每轨 `≤4` 计算 worker、`≤6` 进程树总线程、`≤64 GiB` RSS、BLAS 单线程。

---

## 1. Track 4A（Codex #1，GPU 0 ≤16 GiB，CPU `32–47,96–111`）

**唯一写入目录**：`phase4_exec/track4a_gpu_classify/`

### 核心架构（`--backend cuda-exact`，仅限 `full_evidence` / `exact`）
1. **常驻显存资产（`<0.7 GiB`）**：仅限 7,695 允许池行的只读 `geom`（`580,821,616 B` FP64）+ 茎块/pairs/`valid`/`direct`（`~4 MB`）+ `int64` 相对偏移与摘要验签，绝不混用 8,199 几何库。
2. **UID 粒度上传 `sp` + CPU 原式收尾**：
   - CPU 按原单线程 OpenBLAS 逐 UID 计算精确 `pre_u`（保留 `h` 含 `cos` 至该键收尾），仅上传 **`sp`（60 键全量 `520,771,024 B`，较三波 `6.759 GB` 缩小 `12.98×`）** 至双槽连续锁页输入缓冲（`≥64 MiB`/槽）。
   - GPU 0 独立设备端入口复用 Phase 2 已认证 `mode=1` warp 递推与回溯逻辑（严禁调 `ua_run` 强制主机往返），在显存双槽工作区（单槽 `≤2 GiB`、双槽总计 `≤4 GiB`，超槽按完整链切块并复用 UID）内以 `--fmad=false`、禁 fast-math/FTZ、精确除法平方根依次完成：
     `GPU corridor`（使用 CPU 生成的 FP64 5 点 gauss）→ `R0 mode=1` → `有序 FP32/FP64 scatter`（严格按 `ii→kk` 再 `kk→ii`、CPU 预舍入 FP32 权重、禁 atomicAdd 与树归约）→ `R1 mode=1` → `valid 过滤有向边固定点判定` → `有序 scatter` → `R2 mode=1`。
   - GPU 仅回传最终 `pair_map`（`5,935,951 × int16 = 11,871,902 B`，范围校验后窄化）；CPU 用热态 `cos` 原式完成 `n_aligned / n_match / n_direct / n_usable / tier` 收尾（严格区分 `valid` 三坐标与 `direct` 第一坐标、`cos > -1.0f`、不借 NW `X→N`）。
   - `std_only`（`C2`）保持纯 CPU；显式请求 `std_only + cuda-exact` 必须报错。
3. **线程与进程安全**：先创建 CPU 生产者再初始化 GPU 0（禁止 fork 已初始化 CUDA 上下文）；实测 CUDA 驱动辅助线程数，严格守住整个进程树 `≤6` 线程（若驱动占 3 线程则采用 2 CPU 生产者 + 1 兼任第三路的 GPU 所有者；若线程预算允许可测 3+1；先跑通 1w 再测最大合规并发）；共享内存仅传槽号与偏移，禁经 Python Pipe 拷贝矩阵。
4. **交付适配器契约（供 AGY 集成进 `ultra_rtbm`）**：
   - `phase4_exec/track4a_gpu_classify/gpu_classify_adapter.py`：延迟加载，import 时严禁加载 CUDA/Torch；暴露 `probe_gpu_classify_available()` 与 `GPUClassifyEngine`（上下文管理器，绑定 7,695 资产摘要，支持 `classify_query` 及显式关闭释放显存）。

### Track 4A 量化硬验收门槛
- **零位差（硬止损）**：逐波审计 193,942 张矩阵（R0 `70,773` / R1 `69,152` / R2 `54,017`）活动集、分数、路径与停止原因 0 差；全量 60 键 37 数组（`9,754,681` 元素）+ 60 JSON + 180 文件对 Phase 1 `A` **0 位差**；空边、固定点、重复边、半整数、边界宽度、NaN、坏偏移与失败清理负测全过。
- **速度晋级门（对比同版同 pack 同默认 mmap 缓存的动态 4w CPU 基线，3 冷 + 1 预热 + 5 热交替配对）**：
  - 晋级 `auto` 默认候选须同时满足：**4w 热批配对中位 `≥ 1.25×`**、**`≥ 4/5` 胜**、**冷批中位与热键 P95（300 项线性分位）均不回退**；
  - 若 0 位差全过但未达 `1.25×`（或受限于 6 线程预算仅跑 1w/低并发），如实标注 **`EXPLICIT_EXPERIMENTAL_ONLY`**（可显式 `--backend cuda-exact` 调用，不切 `auto` 默认）。

---

## 2. Track 4B（Codex #2，CPU `48–63,112–127`，`CUDA_VISIBLE_DEVICES=""`）

**唯一写入目录**：`phase4_exec/track4b_rfam_and_pack/`

### 4B-1：`Rfam` 精确动态微批窃取调度（零位差）
1. **启动税校准**：在锁内先用固定短键集合做 `1 / 4 / 8 / 16` 条等工作量分批对比，实测真实进程边际开销并落盘 `rfam_overhead_calib.json`。
2. **预注册无先验 69 批双向动态队列**（严禁读取历史耗时、ID 答案或模型命中）：
   - 按长度降序、原输入位置升序稳定排序；
   - `≥100 nt` 长串全部拆为单条（`dev240` 44 条、`dev60` 16 条）：先派前 4 最长占满 4 槽，其余 `≥100 nt` 单条按降序列表**逆序出队**（避免 `s2800` 等中长串被推迟至第 31 位）；
   - `<100 nt` 短串保持长度降序、每 8 条合批补尾（`dev240` 共 69 批、`dev60` 共 22 批）；
   - 4 个原生 `--cpu 0 --noali --rfam --cut_ga --toponly` 进程动态补位，无批级 `-Z`，每批校验退出码与 `[ok]`，全部完成后按原输入查询序与键内原行序归并，再统一执行全局 `cmfetch + cmalign` 与 `sto_id` 投影。保留 `--schedule static|dynamic` 显式开关。
3. **4B-1 硬验收门槛（同场 3 对 AB/BA/AB，对比同版静态 4w `ultra-tbm rfam` CLI）**：
   - `dev60` & `dev240` 全部四件（`hit17.tsv`、`canonical.json`、`projection.json`、`dev2171_projection.json`，含 35 / 172 空键）**100% 逐字节一致** + 1w 等价检查 + 失败子进程取消与拒绝发布负测通过；
   - 默认启用门：**`dev240` 全程配对中位 `≥ 1.20×`**、**`≥ 2/3` 胜** 且 **`dev60` 中位回退 `≤ 5%`**（若 `dev60` 在 5%–10% 间仅标注开发折观察并可按面板策略选择）。

### 4B-2：`B2 pack` 零位差精确优化（默认保护独立断言与原 SVD）
1. **允许的 0 位差优化项（各自带开关、可独立消融）**：
   - 单键有限生命周期 UID `pre_u` 缓冲复用（`base/cos/center/pp`，键结束或异常立即释放，严禁写入 mmap，严禁破坏 `pack.py:rank` 对 `m3` 的独立 CPU 重放断言！）；
   - `nominate` 两档共用一次 stable `argsort` + tier 掩码迭代，保留原排名、PDB/UID 去重与满 20 拒绝原因；
   - `medoid` 仅做索引/同块缓冲区复用与省去末轮无人读取权重更新，**严禁替换 NumPy FP64 SVD、改分块 96 或改累加顺序**；
   - `features / fill` 仅做无损索引/常量与纯 Python 减负。
2. **4B-2 硬验收门槛**：
   - `full_evidence`（1w/4w）37 字段 `9,754,681` 元素 + 60 JSON + 180 文件对 `A` **0 位差**，`std_only` 9 字段 `540,380` 元素对 `S` **0 位差**，39 项对抗测试全过；
   - 默认启用门：**独立互斥剖析 `pack` 净耗时提速 `≥ 1.10×`（降低 ≥10%）** 且 **同场 1w/4w 热批中位与热键 P95 增幅均 `≤ 3%`**（未达标则保留原实现，绝不强合）。

---

## 3. AGY 集成与独立审计（`phase4_exec/audit/`）
- 冻结 `PHASE4_FROZEN_MANIFEST.json`（含 Phase 3 已集成 `ultra_rtbm` 与默认 `mmap_dev` 摘要）及唯一 `phase4_exec/audit/TIMING_LOCK`；
- 双轨完工后，AGY 合并已过门模块至 `phase4_exec/integrated_ultra_rtbm_v04/`（同步更新 `api._prepare` / `Session.fast` 支持已过门的 `cuda-exact` 共享 `mmap_dev`、`rfam --schedule` 及 `pack` 选项），在仓库外干净目录做离线安装复测（CPU-only 零 CUDA 导入 + 全部原有 20 项及新增 Phase 4 负测 + 端到端逐字节复核），审核全量 `SHA256SUMS` 与全锁窗零重叠，封存 `MASTER_PHASE4.sha256` 并推送更新至 `https://github.com/AshHuHK/RNA-TBM`。
