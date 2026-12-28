# 复核 Track 3B

## 只读复核

从本目录运行下列命令。大型校验在指定锁内进行。如果本目录已封存，复核者将锁窗记录写入自己获准的审计目录。3B 的历史锁日志保持原样。

```bash
export CUDA_VISIBLE_DEVICES=""
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export ULTRA_RTBM_MANIFEST="$(realpath ../audit/PHASE3_FROZEN_MANIFEST.json)"
export ULTRA_RTBM_GEOM3D_ADAPTER="$(realpath ../track3a_geom_and_gpu/geom3d_adapter.py)"
taskset -pc 48-63,112-127 "$$"
flock ../audit/TIMING_LOCK sha256sum --quiet --check SHA256SUMS
```

- 安装和调用说明在 pkg/README.md。正式测量版的模块摘要在 package_identity.json，发布版选择记录在 cache_policy.json。offline/site 是 `--target` 的运行副本，移动工程时请从 pkg 重装。
- 固定入口仅回放许可开发折。加载时要求冻结清单摘要一致，模板池只允许指定的 7,695 行。3A 适配器通过环境变量显式绑定。CPU-only 路径未导入 Torch 或 CUDA。坐标插件只有在请求几何查询时加载。
- 原始检索计时为 search_trials.jsonl，校验数据为 search_hashes.jsonl。每条记录的 run 对应 search_runs 下同名目录，P 和 M 的运行清单包含请求及实际后端、输入和输出摘要。原生直调 D 由测试程序记录摘要。
- 对照组的脚本来自 Phase 2 的 bench_native.py、native.py、rfam_exact.py 以及 Phase 1 的 ref_replay.py、geometry.py 和 std_only.py。bench/frozen.py 在载入前核验原始文件，去除旧目录创建、环境路径修改等导入副作用。四进程动态调度由同一分派器承担，与 Phase 2 bench_dynamic.py 的排序及按完成顺序补派一致。单进程和标准档按原权重静态分组。正式包中没有对照组的临时写入逻辑。
- 3B 的原生性能测试不修改任何冻结脚本。bench/derive.py 记录将冻结函数移入包内的源代码转换，仅供开发复核。直接使用包无需执行该脚本。
- 校验脚本 bench/preseal.py 对未压缩源资产、缓存全表、每批输出、运行清单、Rfam 输入分片和测试结果进行检查。bench/reduce.py 重核每个字段及统计。bench/report.py 从结果表生成报告。bench/seal.py 锁内校验全部负载，再将已结束的锁窗和最终文档纳入校验，清单自身除外。

## 从空执行树复现实验

下列流程说明执行次序。用于测量的包在 offline/source 下，复现时把其中的 pyproject.toml 和 ultra_rtbm 目录与当前 pkg/tests 置于新运行的 pkg 内。默认设置是在测量后根据门槛决定的，bench/cache_policy.py 使用已校验的测量版生成发布版。输出目录是一次性的，必须由获准的新运行创建，保留已封存的原始快照。复现需要相同的冻结目录结构、Python 与 NumPy 环境、AVX-512 原生库及 Infernal 工具。基准程序约定执行根的相邻目录为审计目录和 3A 目录，上两级为包含 phase1_exec 和 phase2_exec 的项目根。最终封存核验要求运行根匹配冻结唯一写入者。每次正式计时的锁由直接父进程持有，禁止外层重复 flock。

```bash
set -euo pipefail
mkdir -p logs tmp
export TMPDIR="$PWD/tmp" PYTHONPYCACHEPREFIX="$PWD/tmp/pycache"
export XDG_CACHE_HOME="$PWD/tmp/cache" CUDA_CACHE_PATH="$PWD/tmp/cuda"
export PIP_CACHE_DIR="$PWD/tmp/pip" PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1
export PYTHONPATH="$PWD/pkg:$PWD/bench"
python3 locked.py frozen24 sha256sum --check ../audit/PHASE3_FROZEN_INPUTS.sha256 >logs/frozen24.log
python3 locked.py timeF1 python3 -B bench/diagnose.py dev60 dev240 >logs/timeF1.log
python3 locked.py adversarial python3 -B bench/adversarial.py >logs/adversarial.log
python3 locked.py profile python3 -B bench/profile_stages.py >logs/profile.log
python3 locked.py cache_build python3 -B bench/cache_check.py >logs/cache_build.log
python3 locked.py install bash bench/install.sh >logs/install.log
python3 locked.py tests bash bench/tests.sh >logs/tests.log 2>&1
python3 locked.py integration python3 -B bench/installed_integration.py >logs/integration.log
python3 -B bench/rfam_pairs.py >logs/rfam_pairs.log
python3 -B bench/search_pairs.py p4B p4C p1B p1C m4B m4C s1B s1C >logs/search_pairs.log
python3 locked.py validation python3 -B bench/preseal.py >logs/validation.log
python3 locked.py reduction python3 -B bench/reduce.py >logs/reduction.log
python3 locked.py policy python3 -B bench/cache_policy.py >logs/policy.log 2>&1
python3 locked.py release_checks python3 -B bench/release_checks.py >logs/release_checks.log 2>&1
python3 -B bench/report.py
python3 -B bench/seal.py
```

冷启动包含校验、首次读入与建池。缓存首触页在读完全部文件摘要后进行，没有清理系统缓存。重度任务一次只有一轨运行。不同任务之间可穿插其他持锁人，保留的每组 AB/BA 次序见日志。计时包含系统及共享盘波动。冷热数据列的定义和判断标准详见 TRACK3B_SUMMARY.md。

