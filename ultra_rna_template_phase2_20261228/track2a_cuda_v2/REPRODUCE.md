# Track 2A 复核与接口

环境为指定节点的 GPU 0，RTX 4090，CUDA 12.9，g++ 11.4，Python 3.11 与 NumPy 1.26.4。仅使用授权的 phase1_exec/audit 与 phase2_exec/audit 冻结包、阶段一的比对接口及 tbm_metrics.py 的纯数学裁判。标量原库来自 ../../phase1_exec/audit/affine_ref.so。用 `sha256sum -c SHA256SUMS` 可以离线核对交付。

## 接口

以本目录为 Python 模块路径。CUDA 与 CPU 计时分别使用独立进程。进程内为每个调用线程单独建立上下文，退出 with 时销毁。GPU 进程不 fork，禁止将裸指针跨进程或跨上下文复用。

```python
from ultra_affine_v2 import Runtime, matrices, sequence_batch
import numpy as np

with Runtime("pinned") as runner:
    b = sequence_batch("ACGNU", ["ACGNU", "AGCU", "ACGU"])
    (score, path, off), counters = runner.run(b, trace=True, copy=True)
    matrices_in = matrices([np.eye(9, dtype="f4"), np.ones((8, 5), dtype="f4")])
    runner.register(matrices_in)
    (score1, path1, off1), counters = runner.run(matrices_in, trace=True, copy=True)
    runner.register(None)
```

- `Runtime("page")` 复用普通主机页，`Runtime("pinned")` 使用 cudaHostAlloc 复用输出，`Runtime("cpu4")` 调用同一份原始标量库。GPU 未指定 copy 时返回借用视图。**必须在下一次 run、扩容或关闭前消费完毕**，过期视图不可读取。需要保留历史时传 copy=True，或写入调用方自行管理的稳定数组。锁页与普通页上下文都不缓存答案。输入应与工作区独立。
- `Runtime.register(batch)` 对调用方的主机源数组做可选注册，`register(None)` 解除，关闭时也会解除。注册期间保持对象地址与长度稳定，禁止同时调整底层数组。注册失败时允许显式用未注册路径重跑，验收中无静默回退。注册的是主机页，每次调用都会重新向设备传输。计时中的 mode 1 pinned 同时使用注册源与锁页输出，其他两模式只锁输出。
- 批量接口使用连续数组。mode 0、2 用 Batch，偏移按字符或坐标三元组计。mode 1 可直接用 MatrixBatch(scores, offsets, ns, ms, nq, name)。scores 为 FP32 行主序一维数组，offsets 为 int64 元素偏移，ns、ms 为 int32 真实长度。第 i 对的路径在 path[off[i]:off[i+1]]，以 −1 表示未匹配。返回原始终点分数。逐次调用的矩阵可以在主机生成后立刻组批。PairC2F 必须先完成本轮路径与修正再送下一轮。便捷函数 `nw` 另做与 M2 相同的长度归一化，`runner.align` 可接收评分矩阵列表。
- C 接口见 ultra_affine_v2.h，错误信息由 ua_error 返回。单批最多 1,000 万个描述符，查询长限 8192，字符和坐标模式模板长度限 768。模式 1 的模板长度超过 768 时调用与原式一致的主机标量代码并计入 fallbacks，拒绝超过 1,048,576 列或该回退单矩阵超过 int32 索引范围的请求。矩阵及历史偏移按 64 位计算。目标分块预算默认 5 GiB，单对超出目标预算但未超硬限仍可单独提交。设备工作区硬限 12 GiB，主机输出池及可选输入注册各限 2 GiB，超出总输出池或 int32 映射偏移时由调用方拆分。按请求释放上下文，不依赖 Python 垃圾收集。

## 几何引擎

```python
from rigid import Geometry, panels

with Geometry("gpu") as geometry:
    data, counters = geometry.search(next(panels()), copy=True)
    chosen_tm = data["best_tm"]
    template_order = data["order"]
```

- 仅用 Geometry.fit 和 Geometry.search。单个 search 输入为同长候选列表的 query-major 面板。每对给出原始相对偏移、紧凑长度及 FP32 scale。CPU4 与 GPU 使用同一 FP64 Jacobi 正交化和同一矩阵乘加顺序，独立 NumPy SVD 用于检查共同代码的系统误差。先用固定初始姿态构建对应，之后在原始点上逐轮重拟合，不递归累积变换。
- 输出 result 每对有 12 个 TM、12 个原始 FP32 DP 分数、最佳轮号 best、匹配数、最佳变换、16 个状态及旋转误差。best 从 0 起，姿态号为 best//3，迭代号为 best%3。pose[:3].T 是行向量旋转，pose[3] 是平移。前 4 个状态表示初值，其余 12 个表示各次重拟合。状态 0 正常，1 点数不足，2 零方差，3 近共线，4 反射修正不唯一，5 已修正反射。1–4 保留前一姿态。阈值为 1e−10 max(σ₁,1)，秩二允许，反射重根判断使用同一阈值。每轮都按有效路径求和再除以完整查询点数，精确同分保留更早轮。order 为按 TM 降序稳定排序的模板相对位置。
- 生产计时只回传最终路径、上述结果数组并在主机排序。audit=True 另回传全部 12 轮路径，仅用于逐项审计。输出的 paths、result 默认也借用上下文，copy=True 时复制。临时全路径在两侧逐项比对，并保存每轮字节摘要。保留了 CPU 与 GPU 的最佳路径、每轮分数、变换、状态和排名 NPZ。

## 原始实验与复算

初始两项在 dp_timings.jsonl 中，rep=0 因 3D 开发自测交叉整轮排除，原始值与事前说明 dp_overlap_note.txt 保留。dp_repeat_timings.jsonl 是同序完整替代轮。使用 1–6 六组，轮次奇数先 GPU、偶数先 CPU。几何测试以 geom_timings.jsonl 的 0–5 六组独立计算。每轮使用新进程。正式测试由 timing.sh 使用共享排他锁和继承的文件描述符 9 串行，精确 UTC 见 locks_track2a.jsonl。各自首轮热身后再取正式值。report_track2a.py 复核冻结定义、输出、桶、顺序、时间窗及结果摘要。复算表格并用 render.py 重新生成 TRACK2A_SUMMARY.md 不需要 GPU。

```bash
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" XDG_CACHE_HOME="$PWD/tmp"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
taskset -c 32-47,96-111 python3 -B report_track2a.py
taskset -c 32-47,96-111 python3 -B render.py
```

完整重跑使用获批的独立副本保留相对目录与冻结输入。计时程序以排他创建方式写入新日志，禁止覆盖本次原始记录。在只有源码与脚本的复本内，沿用以上环境，依次运行下列命令。事前约定的补轮按历史方案保留，以复现报告中的成对索引。不要在计时段并发自测。

```bash
mkdir -p "$TMPDIR"
(cd ../../phase1_exec/audit && sha256sum -c --quiet FROZEN_INPUTS.sha256)
(cd ../audit && sha256sum -c --quiet PHASE2_FROZEN_INPUTS.sha256)
taskset -c 32-47,96-111 bash build.sh
taskset -c 32-47,96-111 bash build_geom.sh
taskset -c 32-47,96-111 python3 -Bu dp_parity.py
taskset -c 32-47,96-111 python3 -Bu geom_parity.py cpu4
taskset -c 32-47,96-111 python3 -Bu geom_parity.py gpu
taskset -c 32-47,96-111 python3 -Bu geom_parity.py compare
taskset -c 32-47,96-111 bash timing.sh dp
taskset -c 32-47,96-111 bash timing.sh repeat
taskset -c 32-47,96-111 bash timing.sh geom
taskset -c 32-47,96-111 python3 -B report_track2a.py
taskset -c 32-47,96-111 python3 -B render.py
```
