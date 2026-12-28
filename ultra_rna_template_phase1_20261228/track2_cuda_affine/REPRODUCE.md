# Track 2 复核说明

这组文件实现仿射全局比对的 mode 0 和 mode 2。输入是已冻结的序列或已经压紧、居中的点集。分数是原始 FP32 终点值，映射是一维 int32 数组，缺口记为 −1，模板位置从 0 起。mode 2 的 scale 由调用者提供。这里没有旋转拟合、多起点搜索或下游重排。

## 直接使用

在本目录、获配的 CPU 和 GPU 上，从 Python 选择 `Runtime('gpu')`。复用同一个句柄能保留 CUDA 上下文。每次调用都新分配并释放工作区。接口不保存查询答案。

```python
from ultra_affine import Runtime, nw

gpu = Runtime("gpu")
scores, maps = nw("ACGNU", ["ACGNU", "AGCU", "ACGU"], trace=True, runtime=gpu)
```

`nw` 输入为一个规范化查询和有序目标列表。兼容 engine.nw 的 X→N 和除以两序列长度之和，返回 FP64 归一化分数及可选二维映射。建议一次把同查询的所有合规 UID 交给函数，再按原始行序展开。保持时间与禁用掩码、并列及分档策略不变。这个 Python 便捷入口的转换和分发没有计入下述原生批性能，接入时应另测整个调用链。不要在已初始化 CUDA 的进程中 fork 后继承句柄。

原生入口 `ua_gpu` 和 `ua_error` 见 ultra_affine.h，支持 ctypes。用连续 uint8 序列或 float32 [N,3] 坐标作为只读主机库，UaPair 的查询与模板偏移均以残基为单位。长度范围为 1 ≤ n ≤ 8192、1 ≤ m ≤ 768，坐标需有限，scale 需为正有限 FP32。用户负责按头文件分配输出，不能令输出与输入内存重叠。若路径缓冲的字节偏移超出 uint32、拼接映射长度超出 int32 或显存预算不足，应按对分批。调用失败时返回非零并可读 ua_error。未提供 mode 1。

## 递推与回溯

- 每个 warp 处理一对。每个 lane 连续处理 K 列，按模板长选 K∈{1,2,4,8,16,24}。第 i 行和第 j 列从零计，格点在步骤 i+⌊j/K⌋ 更新。前一 lane 在上一步已算出同一行左边界和水平缺口值，当前 lane 在寄存器中保留上一行 H、垂直缺口及左上角。末列后的填充只能收到真实列的信息，不能反向影响终点。
- 首边界为 −8−0.4×(长度−1)，初始不可达为 −1e12f。按原 FP32 运算顺序比较，延伸与开缺口同分时取延伸，终点同分依次优先对角、纵向、横向。坐标模式逐项求平方，按原顺序求和及除法。不使用融合乘加、快速近似除法、混合精度或分数量化。
- 只要分数时不分配历史矩阵。需要回溯时每格存 1 B，按波前索引分段写入。第二个核按原状态位沿路径回走，并按输入对序和原查询位置写回，因此主机回传无需再对结果进行排序。每次调用重新打包和分配，无跨次设备答案缓存。
- CPU 端 ref_batch.cpp 通过运行时相对路径链接未修改的 ../audit/affine_ref.so，直接调用同一标量函数。OpenMP 用动态调度，每块 8 对。单线程和四线程与 GPU 使用相同主机输入及输出定义。

## 只读检查与重跑

在本目录检查后，可只运行 `sha256sum -c SHA256SUMS`。下方重跑会重建本目录产物，如需保留原签名包，应在获批的独立复本中使用，并保持 ../audit 相对位置。既有结果不要求重跑。

```bash
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" XDG_CACHE_HOME="$PWD/tmp"
export PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
(cd ../audit && sha256sum --quiet -c FROZEN_INPUTS.sha256)
taskset -c 32-47,96-111 bash build.sh > build.log 2>&1
taskset -c 32-47,96-111 python3 -Bu parity.py > parity.log 2>&1
taskset -c 32-47,96-111 bash benchmark.sh 6 > benchmark.log 2>&1
taskset -c 32-47,96-111 python3 -B report.py
```

benchmark.sh 以文件描述符 9 持有 ../audit/TIMING_LOCK 的排他 flock。计时子进程检查已继承同一文件描述符。只运行脚本入口。timing_window.json 和 benchmark.log 给出 UTC 锁内起止。report.py 从原始逐次 JSONL 重新检查配对完整性、时间顺序、结果哈希、配额和逐位审计，生成 paired_results.tsv 及 verdict.json。复核须同时检验附件摘要，不能只读汇总表。

## 原始输出

mode0_outputs.npz 和 mode2_outputs.npz 向独立审计提供 scores、trace_scores、mapping、offsets、pairs。第 i 对的映射为 `mapping[offsets[i]:offsets[i+1]]`。pairs 依次存查询偏移、模板偏移、n、m、scale。序列库按原始 UID 数值升序拼接，查询按 dev60_manifest 原序，其内按 eligible_uids 原序。模式 2 的库先拼接 q_coords 再拼 tpl_coords，顺序为查询外层、模板内层。parity_track2.json 中的字段摘要按各数组原始连续字节计算，区分于 NPZ 容器摘要。

所有速度只比较上述算子。单查询计时与长短桶使用相同完整主机库，仍要上传整库。one_pair 单独压缩为所需两条记录，用来衡量小任务的启动代价。分桶按实际送入内核的查询长度，几何模式按压紧后点数。batch8 为原顺序上等距取 8 个查询，batch1 为最短查询。L512 为固定合成边界用例。

## 可选的 CPU 向量化对照

在上述相同目录及配额下运行 `taskset -c 32-47,96-111 bash avx512.sh > avx512.log 2>&1`。仅适用于具备 AVX-512 的本机。该脚本持同一把锁，先复核标量和 16 lane 两侧的分数与路径，再在每种 worker 配置及返回类型下进行一次预热（rep=-1）和六次 AB/BA 测量。avx512.cpp 仅实现 mode 0，接口 ua_avx 与 ref_batch.cpp 的 ua_cpu 相同。补测未改动原始 GPU 日志或门槛。
