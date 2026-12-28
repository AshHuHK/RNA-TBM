# P1 Track A 复查与复跑

## 只核验已交付文件

在本目录运行下面的命令。第二项按 AGY 冻结清单只读校验 19 份输入。无需真值，也不要在已封存的目录内重跑。

~~~bash
set -euo pipefail
taskset -c 32-47,96-111 sha256sum --quiet --check SHA256SUMS
taskset -c 32-47,96-111 sha256sum --quiet --check ../p1_audit/P1_FROZEN_INPUTS.sha256
~~~

## 在新授权的空目录复跑

当前实验目录为 /inspire/ssd/project/sais-bio/public/xiangwenkai_zh/work_tbm_benchmark_20261228/p1_trackA_ours_and_3d。复跑需要同节点、相同只读上游树和同一父目录下获得写权限的空目录。将此处顶层 .py 文件及 REPRODUCE.md 复制到该目录后进入该目录。保持原目录及所有 P0 目录只读。下列次序可以串行重现各子任务，获取共享锁的先后和实测秒数可能变化。

~~~bash
set -euo pipefail
test -f guard.py
test ! -e SHA256SUMS
test ! -e locks_p1_trackA.jsonl
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
export OMP_THREAD_LIMIT=1 OMP_DYNAMIC=FALSE OMP_WAIT_POLICY=PASSIVE
export TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/tmp" XDG_CONFIG_HOME="$PWD/tmp"
export CUDA_CACHE_PATH="$PWD/tmp/cuda" MPLCONFIGDIR="$PWD/tmp/mpl" TORCH_HOME="$PWD/tmp/torch"
mkdir -p "$TMPDIR" "$CUDA_CACHE_PATH" "$MPLCONFIGDIR" "$TORCH_HOME"
export GPY=/inspire/ssd/project/sais-bio/public/xiangwenkai/anaconda3/envs/protenix1/bin/python
unset P0_FRESH P1_ABLATE
run_track_a() {
    taskset -c 32-47,96-111 /opt/conda/bin/python3 -Bu "$@"
}
run_track_a_replay() {
    PYTHONNOUSERSITE=1 PYTHONHASHSEED=159 taskset -c 32-47,96-111 "$GPY" -Bu "$@"
}
P0_MODE=export P1_PANEL=val39_cut2021 run_track_a export_val.py
P0_MODE=F P1_PANEL=post22 P0_FRESH=1 run_track_a negative_a.py
P0_MODE=F P1_PANEL=post22 run_track_a index_a.py
P0_MODE=geometry P1_PANEL=val39_cut2021 run_track_a extend_cpu.py
P0_MODE=F P1_PANEL=post22 run_track_a rfam_online.py
P0_MODE=F P1_PANEL=post22 run_track_a check_avx.py
P0_MODE=F P1_PANEL=val39_prior run_track_a build_prior.py
tags=(4cold_1 1cold_1 1cold_2 4cold_2 4cold_3 1cold_3 4warm_1 1warm_1)
P0_MODE=F P0_FRESH=1 P1_PANEL=post22 run_track_a group_f.py "${tags[@]}" 1single_1
P0_MODE=F P0_FRESH=1 P1_PANEL=val39_cut2021 run_track_a group_f.py "${tags[@]}"
P0_MODE=geometry P1_PANEL=val39_cut2021 run_track_a run_geometry.py
P0_MODE=geometry P1_PANEL=val39_prior run_track_a run_geometry.py
P0_MODE=F P0_FRESH=1 P1_PANEL=val39_prior run_track_a group_f.py 4cold_1
P0_MODE=F P0_FRESH=1 P1_ABLATE=1 P1_PANEL=post22 run_track_a_replay paired.py
P0_MODE=G P1_PANEL=val39_cut2021 run_track_a_replay rerank_g.py
P0_MODE=G P1_PANEL=val39_prior run_track_a_replay rerank_g.py
P0_MODE=report P1_PANEL=val39_cut2021 run_track_a audit_p1.py
P0_MODE=report run_track_a resources_p1.py
P0_MODE=report run_track_a report_p1.py
P0_MODE=seal run_track_a seal_p1.py
taskset -c 32-47,96-111 sha256sum --quiet --check SHA256SUMS
~~~

调度器从父目录解析 p1_audit/TIMING_LOCK。正式计时的父进程等到全部子进程退出才释放锁。未按指定亲和性、GPU 可见性与线程数启动时会中止。依赖原节点的 Python 3.11.9 和 GPY 指向的 Python 3.12.0、NumPy 1.26.4、PyTorch 2.7.0+cu126、ViennaRNA、Infernal、GCC 11.4.0、已冻结的阶段 1、2、4 共享库和模型。GPY 只提供解释器和程序库。几何输入统一使用已冻结的 T2 v0.5.0 预测。所有运行时缓存均在当前工作目录下。

## 复查要点

- guard.py 在载入模型代码前安装审计钩子。P0_MODE 沿用 P0 变量名，P1_PANEL 决定查询、模板、行号和权重。negative_a.py 发送模拟事件测试拒绝和放行逻辑，不打开禁止文件。Python 审计钩子的覆盖范围限于它接收的事件。外部程序由脚本以固定路径和参数调用。
- 启动独立进程的时间窗记录在 F_series_windows.jsonl 和 G_windows_P1.jsonl，F_windows_P1.jsonl 是前者的逐字节副本。每次新解释器执行一个 cold 批次或一个 warmup 加三个 warm 批次。1single_1 用首条预热一次后重算全部 47 条。秒数以 perf_counter 实测，时间窗以 UTC 记录。
- 各方法的第一个 4cold_1 产出正式 bundle。后续计时产物在 runs/。仅第一个冷批写完 bundle 并停止计时后留存 snapshot 文件，供固定候选消融及几何重排读取。在线 F 禁读这些快照。消融保留全部 940 个映射和原始顺序的摘要。
- audit_p1.py 调用 verify_bundles.py 与 timing_check.py，复核输入、合法行、候选、直接覆盖、坐标重建、分段计时与重复性。checked_*.json 中的 payload 是对二元列表按键排序且无空白的 JSON 再做 SHA-256。二元列表的内容依次为 predictions_jsonl_sha256 和 coord_files。比较复跑结果时用该值，bundle_manifest.json 自带创建时间。
- resources_p1.py 检查同轨进程时间窗、锁和资源，跨轨重叠由 AGY 在汇总时检查。seal_p1.py 在最后一次锁释放后补入锁账本的哈希，SHA256SUMS 不包含自身。秒数、进程号、心跳和创建时间随运行而变化。
