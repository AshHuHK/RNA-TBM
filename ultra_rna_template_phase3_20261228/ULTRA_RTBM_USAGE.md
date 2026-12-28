# ultra-rtbm 0.3.0

本包把指定开发折的 CPU 检索、Rfam 复核和单独的几何接口放在同一命令行下。安装包不携带数据、权重、可执行库或 GPU 运行库。检索与 Rfam 的适用域限定在已授权的冻结开发输入。几何插件另由 3A 提供。

## 安装与配置

需要 Python 3.10+、NumPy、setuptools 和 wheel。正式验收使用 Linux、Python 3.11、单线程 BLAS 和通过校验的本地原生库。请从 3B 目录开始，下例安装到新的私有目标目录。

```bash
export ULTRA_RTBM_MANIFEST="$(realpath ../audit/PHASE3_FROZEN_MANIFEST.json)"
export ULTRA_RTBM_GEOM3D_ADAPTER="$(realpath ../track3a_geom_and_gpu/geom3d_adapter.py)"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
site="$PWD/target"
python3 -m pip install --no-index --no-build-isolation --no-deps --no-compile --target "$site" ./pkg
export PYTHONPATH="$site"
export PATH="$site/bin:$PATH"
ultra-tbm inspect
```

各子命令接受 `--manifest` 与 `--out-dir`。清单绑定 Phase 3 版本，加载时会比对固定 SHA-256。每套资产可通过 `ULTRA_RTBM_PHASE1`、`ULTRA_RTBM_PHASE2`、`ULTRA_RTBM_M2`、`ULTRA_RTBM_TBM`、`ULTRA_RTBM_RF2NA` 重定位到相同内容的根目录。TBM 指向脚本目录，RF2NA 指向可执行文件目录。库文件始终按摘要验证。几何插件应来自信任的本地文件，也可安装在 `ultra_rtbm.geom3d_adapter`。加载插件会执行 Python 代码。几何库目录可通过 `--lib-dir` 或 `ULTRA_RTBM_LIB_DIR` 指定。

## 命令行

```bash
ultra-tbm search --contract full_evidence --mode exact --workers 4 --key 2LJJ_A
ultra-tbm search --contract std_only --mode exact --workers 1
ultra-tbm rfam --mode exact --workers 4 --panel dev60
ultra-tbm build-cache --cache-dir ./cache-new
ultra-tbm inspect --cache-dir ./cache-new --verify-cache
ultra-tbm search --contract full_evidence --cache-dir ./cache-new --no-reuse-q
ultra-tbm search3d --mode deterministic --backend cpu4 --panel "$PANEL_NPZ"
```

- `search` 仅允许 dev60 清单中的唯一键，可重复指定 `--key`。省略时取 60 键。日期、候选资格、Ri、PP 与先验保持冻结。输入缺失或摘要异常时失败。普通 FASTA 无法表达这份契约。
- `auto` 在 search 选择已验收的 cpu-exact 路径，依赖冻结的 AVX-512 后端。缺依赖会明确报错。使用 `--backend cpu-ref` 可显式指定 CPU 参考实现。仅 cpu-exact 支持缓存。标准档没有完整分类证据、高档候选或全档命中表。
- `rfam` 仅允许 dev60 或 dev240，后端为 infernal-cpu。生成 hit17.tsv、canonical.json、projection.json 与含空键的 dev2171_projection.json。早停诊断独立于该入口。
- `search3d` 接收已认证的坐标面板，返回独立的 GeometryV1。CPU4 显式请求不会探测 CUDA。CLI 额外保存 geometry.npz。该命令不触发检索、MSA 搜索或任何重排。
- 运行目录使用随机 run_id 唯一隔离，命令成功后输出 run_manifest.json 的路径。清单在所有结果通过检查后原子发布。消费者只读取已发布清单的运行。
- 缓存以只读数值表和有界的 int64 相对偏移表示。临时目录内全量验证，通过后原子发布。构建互斥，禁止覆盖。输入、布局、构表源码或 NumPy 版本变化时，需要指定新目录重建。载入时检查摘要和范围。缓存外的查询和 C 指针都只在内存中保留。

## Python 接口

```python
from ultra_rtbm import Config, RTBMEngine, full_files

with RTBMEngine(Config(workers=4, out_dir="results")) as engine:
    full = engine.search_full(["2LJJ_A"])
    paths = full_files(full)
    std = engine.search_std(["2LJJ_A"], export=True)
    ids = std.arrays["2LJJ_A"]["selected_rows"]
    print(full.run_id, paths, ids)
```

`search_full` 输出磁盘句柄，每个键两个 NPZ 与一个 JSON。`search_std` 默认返回独立数组，`export=True` 同时生成快照。运行清单中的 query_keys 保留请求顺序。请从单线程宿主启动 CPU 工作池，调用结束后关闭引擎。CPU 子进程使用 fork 与 Pipe，每池最多 4 个单线程 worker。

```python
with RTBMEngine(out_dir="geometry") as engine:
    owned = engine.search3d(panel, backend="cpu4")
    with engine.search3d_borrowed(panel, backend="cpu4") as view:
        copied = view["paths"].copy()
```

借用结果及其切片仅在上下文内有效。在租约内拒绝覆盖、扩容或关闭。需要延长生命周期时显式复制。外部交换应单独提供版本、查询摘要和列映射，当前包不会隐式读取其他模型的结果。


## 当前开发折的默认缓存

两份契约的默认门均已通过。使用 cpu-exact 且未显式选择目录时，从冻结清单相邻的 3B 发布目录查找 mmap_dev。存在时核对发布清单固定摘要、源资产、缓存键、载荷摘要与相对偏移。若已发布的目录损坏，调用会失败。迁移后没有该目录时按原始输入建内存表。用 --no-cache 或 RTBMEngine(use_default_cache=False) 可强制关闭。指定 --cache-dir 优先使用该目录并执行完整校验。cpu-ref 不自动使用缓存。
