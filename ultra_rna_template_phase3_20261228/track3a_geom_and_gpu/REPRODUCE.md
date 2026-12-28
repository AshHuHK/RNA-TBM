# Track 3A 独立复核

在本节点的授权复跑副本内执行。脚本假设当前目录为 `phase3_exec/track3a_geom_and_gpu`，同层有只读 `audit` 和既有共享锁，上两层有冻结的 `phase1_exec`、`phase2_exec`，再上一级含独立几何裁判。原交付保留全部日志。复跑用同层级下的空输出目录和相同上游路径，只复制本目录的 *.py 与 preflight.sh，沿用同一把锁。不要二次写入已封存的目录。所有计时和全量验证都由 locked.py 的父进程独占锁，直到子进程返回。按授权设定 CPU 和 GPU，先核对容器余量与卡上占用。

```bash
set -euo pipefail
taskset -pc 32-47,96-111 "$$"
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export OMP_THREAD_LIMIT=4 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda"
mkdir -p "$CUDA_CACHE_PATH"
cat /sys/fs/cgroup/{cpu.max,memory.current,memory.max}
nvidia-smi -i 0
python3 -Bu locked.py preflight_ok bash preflight.sh
python3 -Bu locked.py nested_fixed bash -ec 'python3 -Bu lease_canary.py cpu4 && python3 -Bu lease_canary.py cuda'
python3 -Bu locked.py boundary_fixed bash -ec 'python3 -Bu checks.py cpu4 && python3 -Bu checks.py cuda'
python3 -Bu locked.py parity_fixed bash -ec 'python3 -Bu parity.py cpu4 && python3 -Bu parity.py cuda && python3 -Bu parity.py compare'
python3 -Bu locked.py paired_fixed python3 -Bu bench.py paired
python3 -Bu locked.py extra_fixed python3 -Bu bench.py extra
python3 -Bu locked.py cold python3 -Bu cold_cli.py
python3 -Bu locked.py indices_portable bash -ec 'python3 -Bu index_checks.py && python3 -Bu portable.py'
python3 -B report_track3a.py
```

复核跨轨的 P0 计数时，在同级 Track 3B 已产生 `profile_classify_pack.json` 后执行 `python3 -B p0_attribution.py`。它仅核对已有的计数与覆盖率，适用于本次双轨 P0 尚在执行的快照。表内试验状态对应本次提交。用于原始交付的 `python3 -B seal.py` 在所有报告就绪后取得独占锁，先核验有效载荷，再追加签封记录并核验包含锁日志的全量清单。独立复跑的时刻、进程号及性能数值会有所变化。

## 适配器与打包

Python 3.11、NumPy 1.26.4、Linux x86-64 小端、CUDA 设备 0 为 sm_89。用 `lib_dir` 指向含冻结 `librigid_cpu.so` 与 `librigid_gpu.so` 的目录，或设 `ULTRA_RTBM_LIB_DIR`。未指定时先查模块旁及 lib 子目录，开发树兼容 Phase 2 相对路径。CPU 另需原始 `affine_ref.so` 可由动态加载器解析，随包分发时保留原 RUNPATH 对应布局或在启动前配置库目录。加载后检查映射文件 SHA。自动模式先探测 GPU，缺设备则记录原因，显式 CUDA 失败会抛出异常。CPU 路径无需 Torch 或 CUDA。

```python
from geom3d_adapter import GeometryEngine, prepare_panel

batch = prepare_panel(panel_path)
with GeometryEngine(backend="cpu4") as engine:
    with engine.search_borrowed(batch) as view:
        first_row = view.order[0].copy()
        source_ids = [view.provenance["tpl_rows"][j] for j in first_row[:8]]
        hashes = {k: view[k].sha256() for k in view}
    owned = engine.search_copy(batch.single(0))
```

`batch` 只包含校验过的输入。每次调用都重新计算。矩阵按 query-major 排列，`q_rows` / `tpl_rows` 还原原始行号。对查询 i 和模板 j，令 k = i × nt + j。用 `paths[cuts[k]:cuts[k+1]]` 读取查询紧凑坐标到模板紧凑坐标的零基映射，−1 为未配对。坐标行在各自原 NPZ 的 q_off[i]、tpl_off[j] 处起算，只有非负映射可以加模板起点。排序为每个查询按 best_tm 稳定降序，平局保留模板输入顺序。

借用期内禁止复用、扩容、关闭、跨线程操作。退出后必须用之前取得的独立副本。数组切片继续受租约约束，NumPy 转换产生独立快照。借用视图迭代返回 result、paths、cuts、best_tm、order，设置 audit=True 还会返回 history。search_copy 在同层另返回 provenance 与 timings_ms 两个字典。只借用时的查询耗时在结果就绪处截止，读取全部结果、哈希、转换为普通 ndarray 和落盘各有额外成本。

## 独立命令行

```bash
panel=../../phase1_exec/audit/frozen_inputs/mode2_panel_12x8199.npz
python3 -Bu locked.py example python3 -B search3d_cli.py "$panel" --backend cuda --out "$PWD/tmp/example"
```

目标目录必须尚不存在。程序把 geometry.npz 与 run_manifest.json 放在同父目录下的临时目录，文件 fsync 后重命名发布。冷测每轮使用独立进程与输出目录，记录父进程计时，结束后重新打开校验 NPZ，保留每轮清单并清理临时输出。未清理系统文件页缓存。统一包安装与 ultra-tbm 的 CLI 复核另由集成轨完成。

## 核验现有交付

```bash
flock -x ../audit/TIMING_LOCK sha256sum --quiet -c SHA256SUMS
sha256sum SHA256SUMS
```
