# Ultra-RNA-Template Phase 4 反锚定快速收敛简报（用户已批准启动）

> **目标**：用户已授权直接开启 AGY 最推荐的 Phase 4 联合工程攻坚 —— **攻克 Phase 3 实证剖析出的两大真实瓶颈（`B2` 端到端 `4.98 s` + `Rfam dev240` `s2800` 长尾 `16.20 s`）并合入 `ultra_rtbm`（`ultra-tbm`）**。
> **本轮要求（快速、犀利、反锚定，纯算账/源码核查，严禁动冻结目录或跑正式基准）**：请两位在 **5–8 分钟内**独立给出硬核算账、隐坑排雷与可执行 P0 门槛，1 轮内收敛冻结 `PHASE4_FROZEN_SPEC_v1.md` 后立即并行实施！

---

## 1. Phase 3 实证起点（`AGY_INDEPENDENT_AUDIT_P3.json` 已认证）

1. **`B2`（60-dev `full_evidence`）**：1w `22.36 s`，4w 动态 `4.98 s`（冷全批 mmap `8.53 s`）。
   - `profile_classify_pack.json`（互斥覆盖 `96.6% / 98.4%`）实测：
     - `classify`（`16.81 s`）：`affine_R0/R1/R2` **`10.765 s`（`64.0%`）**（`193,942` 矩阵 / `1.690G` 格）+ **`pre_u` `4.479 s`（`26.6%`）** + `scatter` `0.472 s` + `prep` `0.282 s` + `corridor` `0.121 s`。
     - `pack`（`4.02 s`）：**`medoid` `1.673 s`（`41.7%`）** + `pre_u` `0.447 s` + `nominate` `0.364 s` + `align` `0.294 s` + `features` `0.253 s` + `fill` `0.235 s` + `affine` `0.240 s`（`prep` 已被 `reuse_q=True` 清零）。
2. **`Rfam`（4,178 CM，`dev240`）**：4w `--cpu 0` 静态 4 分片 `16.20 s`（`ultra-tbm rfam` `17.21 s`，`+6.90%`）。
   - `rfam_timef1_diag.json` 实测：`--timeF1` 4w 墙钟仅 `0.588 s`（`4.0%`），单条 `s2800`（125 nt）常规耗时 **`8.98 s`**（近占整批墙钟 60%），静态分片下另外 3 核被阻塞空转！

---

## 2. 本轮两大核心设想 — 请两位狠批、算账与定门槛

### 设想 4A（GPU 0 · Track 4A）：UID 粒度上传 + 显存常驻 `geom` 的零位差全链路 GPU `classify`（`--backend cuda-exact`）
Phase 3 我们曾担心三波 `affine` 要传 `6.76 GB` FP32；但核对 `native.py:67` 发现一个**数量级降维突破**：
- 70,773 条链（`603M` 格 = `2.41 GB`）仅来自 **`19,728` 个去重 UID（`130.19M` 格 = 仅 `520 MB` FP32！）**；`sp = base + ri*center + pp*pp` 按 UID 计算且在同 UID 多链间共享！
- 而 `7,695` 允许池行的 `geom`（`580.8 MB` FP64）+ 茎块/掩码（`~15 MB`）仅占 RTX 4090 `24 GB` 显存的 **`< 0.65 GB`**！
- **若将 `geom` + 茎块常驻 GPU 0 显存，每次仅按 UID 传 `sp`（60 键全量仅 `520 MB ≈ 21 ms` H2D！降幅 `13×`！），在 GPU 0 显存内严格禁 FMA 执行**：
  `GPU corridor` → `R0 mode=1` → `GPU scatter（按有向边原序、先 FP32 舍入 weight 再乘 FP64 geom 回 FP32）` → `R1 mode=1` → `固定点筛选` → `GPU scatter` → `R2 mode=1` → 仅回传最终 `pair_map`（`~5.9M int16 ≈ 12 MB`）+ `aligned/match/direct/usable/tier`！

**请 Codex #1（及 Codex #2 交叉）重点拷问与算账**：
1. **显存与零位差可行性**：
   - `corridor0`（FP64 茎 DP + `nearbyint` + `gauss` + `max`）与 `scatter`（顺序循环 `q.edges`，单线程/列并行）搬上 GPU (`--fmad=false`) 能否做到与 `pair_c2f_exact.cpp` **100% 0 位差**？单键最大中间缓冲（最大单键 `51.1M` 格 × `4B` = `204 MB` 存 `orig` + `204 MB` 存 `sc` + 回溯）在 `16 GiB` 显存上限内如何分块？
   - **最大隐藏瓶颈：`pre_u`（`4.48 s` CPU）怎么配？**
     - 方案 (a)：**3–4 个 CPU 线程并行算精确 `pre_u`（`4.48 s / 4 ≈ 1.12 s`，100% 保留 OpenBLAS 逐位等价）+ 单 GPU 所有者流水线重叠消费 `sp` 算 `corridor + R0/R1/R2`（`~0.15–0.30 s`）**！请算算这能让 `60-dev` 全证据 4 核热批从 **`4.98 s` 降到多少秒**（考虑 `pack` + `intermediate/write`）？
     - 方案 (b)：将 `H_unit`（`661.6 MB`）也常驻 GPU 0 算 `Q_unit @ H_unit.T`？**请警惕**：cuBLAS FP32 GEMM 与 CPU OpenBLAS 点积累加顺序可能差 1–2 ULP，能否保持 **0 位差**（是否会触发 `affine` 平局翻转）？如果不能保证 0 位差，是否应坚决坚持方案 (a) 守住 `exact` 零位差金标准（或另开独立探针绝不混入 `exact`）？
   - **`std_only` (`C2`)**：`C2` 仅检查 `3,852` 对（`1.43 s` 4w），是否明确不走 GPU（保留纯 CPU）？

### 设想 4B（CPU · Track 4B）：`Rfam` 动态微批窃取调度 + `B2` `pack`（`4.02 s`）零位差加速
1. **`Rfam` 精确动态工作窃取（攻克 `s2800` `8.98 s` 阻塞）**：
   - 当前 `rfam.py` 静态切成 4 个大 FASTA；`s2800` 所在分片总耗时 `~14.8 s`，而其他 3 个分片早已空转。
   - **关键算账**：若改成动态任务队列（例如把 `dev240` 切成 `M` 个小微批，如每批 `1–8` 条序列，按长度降序动态派发给 4 个 `--cpu 0` `cmscan` worker，结果按原查询顺序归并）：
     - 请核实单次 `cmscan --rfam --cut_ga --toponly --cpu 0` 启动加载 `Rfam.cm.i1f`（`39 MB`）的固定进程开销（如果启动一次 `0.05 s`，`240` 次 = `12 s` / 4 = `3 s` 开销，而切 `24–32` 批或单条 `≥100 nt` 独立成批 + 短串合批则启动开销 `<0.3 s`！）。
     - 核查 **100% 逐字节等价性**：因 `cmscan --rfam --cut_ga --toponly` 搜索空间 `Zq = 4178 × Lq` 逐条独立，任意微批切分再按输入序归并是否与原 4 分片 `hit17.tsv` / `canonical.json` / `dev2171_projection.json` **100% 逐字节相同**？预期把 `dev240` 4w 从 `16.2–17.2 s` 压到多少秒（理论下界 `max(9.0 s, 37.5/4 = 9.4 s) + fetch/align ≈ 10.5–11.5 s`）？
2. **`B2` `pack` 阶段（`4.02 s`）零位差优化**：
   - `profile_classify_pack.json` 显示 `pack` 中：`medoid` `1.673 s`、`pre_u` `0.447 s`、`nominate` `0.364 s`、`align` `0.294 s`、`features` `0.253 s`、`fill` `0.235 s`、`affine` `0.240 s`。
   - **哪些可以 100% 0 位差砍掉？**
     - (i) 同键内 `pack` 对 1,218 个提名重算 `pre_u`（`0.447 s`）+ `pairmap`（`0.29 s`）：能否在单键生命周期内缓存/复用 `classify` 刚算过的 `pair_map` 和命中 UID 的 `pre_u`（同时保留全部断言与中间 `.npz` 落盘重读，0 位差）？
     - (ii) `medoid`（`1.673 s`）里的 3×3 FP64 SVD 与坐标循环：能否把 Python 外层循环搬进 C++ / 优化构造（若调用同一 LAPACK/SVD 或验证对 `60` 键 0 位差；**若 C++ Jacobi 与 NumPy SVD 存在哪怕 1 bit 差导致不满足 `exact` 零位差，请直言拒绝改 SVD，只优化外层 Python 开销！**）
     - (iii) `nominate / features / fill`（`0.85 s`）的纯 Python 开销优化空间？

---

## 3. 请两位独立回复（写入 `phase4_discussion/round1_p4_codex{1,2}.md` 并简报回传）

请在回复中明确给出：
1. 对 **4A（GPU 0 UID-level `sp` + 显存常驻 `geom` + `pre_u` 并行策略）** 的带宽/显存/0位差/端到端耗时硬核算账与推荐方案；
2. 对 **4B-1（`Rfam` 动态微批窃取：切批策略、进程启动开销、预期提速与硬门槛）** 与 **4B-2（`B2 pack` 可 0 位差优化的真实收益与禁区）** 的硬核算账；
3. **Phase 4 建议冻结的 P0 双轨分工（Track 4A vs Track 4B）、量化硬验收门槛（含与 `ultra_rtbm` 集成要求）及预计执行时长（目标 60–90 分钟闭环）**。
