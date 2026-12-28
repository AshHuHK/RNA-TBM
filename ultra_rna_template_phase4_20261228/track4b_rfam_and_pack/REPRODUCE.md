# Track 4B 复核与集成

本目录是一次执行的存档。Phase 1、2、3 和两条轨道的冻结文件均保持只读。所有正式跑分、重验和发布准备都由单一父进程持有 Phase 4 的同一把排他锁。4B 使用 CPU 48–63、112–127，BLAS 单线程，最多 4 个计算进程，CUDA 对本轨不可见。

## 只读验收

以下命令从 4B 目录执行，不改写日志或安装树。在有权写入审计快照的另一位置记录复验时间。封存后无需也不应重跑 `seal.py`。

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
taskset -pc 48-63,112-127 "$$" >/dev/null
A4="$(realpath ../audit)"
(
    flock -x 9
    sha256sum --quiet -c "$A4/PHASE4_FROZEN_INPUTS.sha256"
    sha256sum --quiet -c SHA256SUMS
    sha256sum SHA256SUMS
) 9<"$A4/TIMING_LOCK"
```

`SHA256SUMS` 是相对路径全清单，仅排除自身。`audit_windows.json` 是截至 4B 结束时两轨已经关闭的锁窗快照。另一轨后续操作应由总审计补齐。`logs/frozen25.log` 记录最早的 25 项输入校验。Phase 4 清单 SHA-256 为 `4e338c9526fa1f787a5691652c994d8000a32639f2f907785bd2ddeed94579b1`，规格 SHA-256 为 `78e7373dc6c36d5824e8c58b5c649ef29754afbe63682f09f2312904154da780`。

## 最小集成

`pkg/` 是基于 Phase 3 已集成包的私有 CPU 候选。为方便并入另一个工作副本，根目录另放两份同摘要模块与一份钩子补丁。`promote.py` 已在 `offline/patch-test/` 验证，应用补丁并复制模块后，所有包内 Python 源文件的文件名及 SHA-256 必须与 `pkg/ultra_rtbm/` 一致。源文件清单见 `source_identity.json`。

以下示例中的 `B` 指向本目录，`DEST` 指向获授权的 Phase 3 全新可写副本。若已合并另一轨，应逐段合并 `api.py`、`search.py`、`cli.py`，避免覆盖对方的后端注册、默认缓存与设备策略。

```bash
patch --dry-run --fuzz=0 -d "$DEST" -p1 -i "$B/track4b_hooks.patch"
patch --fuzz=0 -d "$DEST" -p1 -i "$B/track4b_hooks.patch"
cp "$B/rfam_dynamic_adapter.py" "$B/pack_opt_adapter.py" "$DEST/ultra_rtbm/"
cp "$B/pkg/tests/test_dynamic.py" "$B/pkg/tests/test_pack.py" "$DEST/tests/"
```

- `rfam --schedule static|dynamic` 和 `engine.rfam(panel, schedule=...)` 均支持显式回退。清单含实际调度、批数、扫描、归并与投影证据。`defaults.json` 记录四进程默认动态、单进程默认静态。
- `search --contract full_evidence --pack all` 启用全部五项，也是本次通过的 CPU 精确完整检索默认值。`--pack off` 走原版。`--pack uid,medoid` 等组合可逐项消融。Python 参数为 `RTBMEngine(pack_options=...)`。显式非空优化与 `std_only` 或 `cpu-ref` 冲突会报错。实际选项清单由 `run_manifest.json` 的 `pack_options` 给出。
- 不修改 `cache.py`、`native.py`、`geometry.py`、`reference.py` 与只读缓存。默认 mmap 绑定 Phase 3 资产清单，禁止以 Phase 4 执行清单替代资产清单。
- 其他后端若持有同一查询的活跃 CPU 缓冲，可在同一线程、同一引擎内使用以下接口。`uid_to_h` 必须属于实参 `q`，且来源可核验。不得跨键使用或保存分类结果。生命周期结束时生产者也要释放自己的字典引用。4B 未触碰 GPU，跨后端必须由集成方另行做全量验收。

```python
from ultra_rtbm.pack_opt_adapter import PackAdapter, parse

adapter = PackAdapter(e)
with adapter.query(parse(None), prepared=(q, uid_to_h)):
    evidence, standard, hits = e.finish(a, z, q)
```

## 实验重建

保留本次存档。完整重跑需要由统筹方另开授权的空执行树，按同一相对结构设置该轮清单、所有者目录和唯一计时锁。`windows.py` 强校验本轮清单摘要及唯一写入路径，新的冻结轮次需依据其签署清单更新该绑定。将存档中的顶层 Python 与 shell 脚本复制到获授权的空目录，将环境变量 `B` 指向本次存档，先应用上文 CPU 与线程设置。以下列出本次实验的依赖次序，供在同一结构中独立重建。禁止对已有的 JSONL 直接追加第二次实验。

```bash
W="$PWD"
P="$(realpath ../..)"
export ULTRA_RTBM_MANIFEST="$P/phase3_exec/audit/PHASE3_FROZEN_MANIFEST.json"
export PHASE4_MANIFEST="$P/phase4_exec/audit/PHASE4_FROZEN_MANIFEST.json"
export PYTHONPATH="$W:$W/pkg" TMPDIR="$W/tmp" PYTHONPYCACHEPREFIX="$W/tmp/pycache"
export XDG_CACHE_HOME="$W/tmp/cache" PIP_CACHE_DIR="$W/tmp/pip" CUDA_CACHE_PATH="$W/tmp/cuda"
export PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p logs tmp offline/empty
python3 -B windows.py frozen25 sha256sum -c ../audit/PHASE4_FROZEN_INPUTS.sha256 >logs/frozen25.log 2>&1
PYTHONPATH="$P/phase3_exec/integrated_ultra_rtbm" python3 -B calibrate.py >logs/calibration.log 2>&1
```

三个安装现场互不覆盖，分别为 `offline/site`（只接 Rfam 钩子）、`offline/measured`（两项均接入，显式控制）和 `offline/release`（根据实测选择默认值）。安装均离线，不请求外部包。CLI 从空目录启动。按以下顺序从存档 `B` 拷回原始测量用源码，避免把发布默认值带回对照臂。`wire_rfam.py` 和 `wire_pack.py` 也可分别复原两阶段钩子。

```bash
mkdir -p pkg
cp "$B/offline/site-source/pyproject.toml" "$B/offline/site-source/README.md" pkg/
cp -r "$B/offline/site/ultra_rtbm" "$B/pkg/tests" pkg/
python3 -B windows.py rfam_install bash install.sh
python3 -B rfam_bench.py >logs/rfam_bench.log 2>&1
cp "$B/offline/measured/ultra_rtbm/"*.py pkg/ultra_rtbm/
python3 -B windows.py pack_smoke python3 -B -m ultra_rtbm search --workers 1 --contract full_evidence --pack all --key 2LJJ_A --key 6Z1P_Aa --out-dir smoke
python3 -B pack_factorial.py >logs/factorial.log 2>&1
python3 -B windows.py measured_install bash install.sh measured
python3 -B windows.py tests bash tests.sh measured >logs/tests.log 2>&1
python3 -B windows.py adversarial env PYTHONPATH="$W/offline/measured" python3 -B adversarial.py
python3 -B pack_trials.py >logs/pack_trials.log 2>&1
python3 -B extra_check.py
python3 -B pack_audit.py
python3 -B promote.py
python3 -B windows.py release_install bash install.sh release
python3 -B windows.py release_tests bash tests.sh release >logs/release_tests.log 2>&1
PYTHONPATH="$W/offline/release" python3 -B release_check.py
python3 -B report.py
python3 -B seal.py
```

`rfam_bench.py` 在每一对中交换静态与动态次序，四进程为 AB、BA、AB。以新解释器启动至 CLI 成功退出为分母。每个面板另做一次单进程静态与动态全程对照。`pack_factorial.py` 为每键重建一次真实分类输入，每种配置独立重载，按 `(7*i + 13*j) mod 32` 轮转。剖析只计 `finish` 调用的嵌套互斥耗时。中间件压缩、读回、序列化与输出校验均包含在整批 API 复核中。

`pack_trials.py` 的冷批为全新 Python 解释器启动到完整 API 返回，各一对，未清空操作系统页缓存。热态为同池双会话，每臂预热一次，再依次 AB、BA、AB、BA、AB。整批从调用到完整清单落盘返回，键从进入 `reference.full` 到该键三件输出写完。按每臂 300 个键时间做线性插值 P95。冷批和预热均不进入热态判定。`pack_audit.py` 检查全部 30 批、5,160 个文件，并按每组逐字段检查 dtype、shape、原始字节。时间不保证跨节点复现，字节核验不容许任何差异。

