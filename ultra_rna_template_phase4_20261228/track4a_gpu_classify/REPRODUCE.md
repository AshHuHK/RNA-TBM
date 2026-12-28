# Track 4A 复核步骤

环境为冻结工作区、Linux x86-64、RTX 4090 sm_89、Python 3.11、NumPy 1.26.4。P3 集成包与缓存按 P4 清单定位，P3 引擎加载其原版默认缓存，同时检查缓存清单、文件、布局及行权限。使用原环境的动态加载路径。所有本轮需要生成的内容都在 Track 4A 目录内，含 tmp 和 CUDA 缓存。原交付已封存，以下复跑需在同层级的全新授权输出目录使用相同冻结目录和同一审计锁，仅复制手写源码。保留 `phase4_exec/audit` 的相对关系。不要覆盖已签封输出。

## 环境及构建

以下命令从新输出目录运行。每个计算命令使用独立启动，CPU 核集固定，父进程持锁直至全部计算子进程退出。构建时先用 extract.py 验证冻结版本，再提取 warp 递推和回溯，插入相同活动掩码。CPU oracle 直接从冻结 C++ 生成，增加逐点比较与停止记录。运行库的 SHA 在构建后另列。

```bash
set -euo pipefail
taskset -pc 32-47,96-111 "$$"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export PYTHONDONTWRITEBYTECODE=1 TMPDIR="$PWD/tmp" CUDA_CACHE_PATH="$PWD/tmp/cuda" XDG_CACHE_HOME="$PWD/tmp"
mkdir -p "$CUDA_CACHE_PATH"
export NVCC=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/evo2/bin/nvcc
cat /sys/fs/cgroup/{cpu.max,memory.current,memory.max}
nvidia-smi -i 0
python3 -Bu locked.py preflight bash preflight.sh
python3 -Bu locked.py gpu_build_v2 bash build_gpu.sh
python3 -Bu locked.py build_cpu bash build_cpu.sh
sha256sum libclassify4.so libfinish4.so > lib4.sha256
```

## 回归

```bash
python3 -Bu locked.py smoke audit.py smoke
python3 -Bu locked.py negatives negatives.py negatives
python3 -Bu locked.py audit_all audit.py audit_all
python3 -Bu locked.py dispatch_one dispatch_check.py dispatch_one 1
python3 -Bu locked.py dispatch_max dispatch_check.py dispatch_max 4
```

审计模式额外复制四组评分矩阵、三轮分数、路径和停止标签到主机，逐个检查所有活动链，含提前固定和无边路径。其 compute 字段含诊断传输及同步，禁止拿来估算推理性能。生产模式只回传最终 int16 索引，在 CPU 按原字符、cos 和 direct 掩码做计数。每个键保留独立 CPU pack、全部断言以及临时压缩重读。全部字节与冻结 A 比较，额外按字段核对形状、类型与内容。

## 成对计时

```bash
python3 -Bu bench.py paired_one_ok 1 >paired_one_ok.log 2>&1
python3 -Bu bench.py paired_max 4 >paired_max.log 2>&1
python3 -Bu locked.py package_check package_check.py package_check
python3 -Bu locked.py reduce report_track4a.py
```

package_check.py 在本轨 tmp 内用临时副本按包内相对路径载入，验证缺库、改库及错误缓存身份均被拒绝，并对三种输入形式逐字段检查返回值。该检查与报表归约均在计时后独立持锁完成。若需重建签封，先以新测结果更新 TRACK4A_SUMMARY.md，备齐 REPRODUCE.md，再用 `python3 -Bu seal.py` 检查输出、封存锁窗并验证全部摘要。

每个系列使用同一 P3 集成包、默认 mmap、动态 CPU 4w、reuse_q 开、原 pack。A 是 cpu-exact，B 是显式 cuda-exact。B 分别为 1 路以及最多 3 路。参数 4 为请求的并发上限，受驱动辅助线程限制，实际以清单和进程树为准。第一次取得设备上下文后同一 PID 不再 fork CPU 工作进程。

为防止 CUDA 与另一臂的 CPU 工作池同时占用线程，每侧一个独立解释器。父进程持有可继承锁 FD，用 execve 逐侧替换进程映像，PID 不变，所有计算子进程均已退出才切换。每个冷批在替换解释器前开始计时，至 API 完成输出、摘要、清单发布并返回。没有清理系统页缓存。热测在该侧新建的同一 Session 完整预热一次，再执行一次全批测量，预热原始值另存。冷组次序为 AB、BA、AB，热组为 AB、BA、AB、BA、AB。完整 run_id 与各键记录保留在 JSONL，P95 为热键 60×5 线性插值。每次额外对 A 的 180 文件比较均在计时外。

验证现有交付时，从本目录执行 `flock -x ../audit/TIMING_LOCK sha256sum --quiet -c SHA256SUMS`。不要在既有目录重复运行产生输出的命令。初版计时脚本和首次失败标签保留，复核只运行修正版。最终签封时对运行清单、原始输出、Phase 1 参考摘要和跨轨窗口再做独立检查。

## 接入说明

- 将 gpu_classify_adapter.py 与 lib4.sha256、libfinish4.so、libclassify4.so 一同打包。库也可放在模块旁的 lib 子目录或由 ULTRA_RTBM_CLASSIFY_LIB_DIR 指向，不含开发机绝对载入路径。动态库有冻结 ABI 限制，仅支持当前 sm_89 和该数值缓存。发布前另用受信任的总清单验证库摘要清单本身。
- 使用已按 P3 规则完成验签和绑定的 `cpu-exact` Session。进入单进程 `with GPUClassifyEngine(session) as g` 后，`q,z = g.classify_query(index)` 接受 0–59 的索引、冻结键名或同一对象，返回与 `native.classify` 一致的 q 和证据字典。可取 `g.last_stats` 查看最近一键。engine 禁止跨线程、跨进程或重入，显式 close 可重复调用。
- 多进程要在新的单线程 CPU 进程直接构造 `GPUDispatch(requested_workers,[session])`。它先启动至多两个 CPU 生产者，后创建 GPU 上下文。不能提前在父进程调用会实际初始化驱动的 `probe_gpu_classify_available()`，也不能在已运行 CUDA 的解释器新建 fork 池。GPU 所有者兼任调度与第三路 CPU。子进程不加载 CUDA，Pipe 只承载任务号、输出目录、控制信息与标量计数。矩阵和映射均走固定大小匿名共享区与显式槽号。每次退出都等待子进程并释放设备与锁页资源。
- `integration.py` 中 Engine4 供同版验收对照。通过 `search_full(backend="cuda-exact")` 显式调用。auto 仍按基线走 CPU，std_only + cuda-exact 和非 exact 模式直接报错。由 AGY 合包时把相同的分派逻辑移入 RTBMEngine，保留原样的 cache.py、reference.py、native.py、geometry.py 文件内容，避免改变 P3 缓存身份。跨后端切换时先关闭已有池，需要重新 fork 的调用使用新解释器。当前未使用另一轨正在开发的 pack 加速项。
