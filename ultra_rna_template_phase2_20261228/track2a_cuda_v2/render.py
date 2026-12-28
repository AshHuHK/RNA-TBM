"""Render the bilingual-symbol numerical tables directly from report_track2a outputs."""
from report_track2a import *

def rows(name):
    with (ROOT/name).open() as f:return list(csv.DictReader(f,delimiter='\t'))
def num(a):
    return f'{float(a):.3f}'
def line(*values):
    return '|'+ '|'.join(map(str,values))+'|'
def timecols(r,keys):
    return [num(r[k])for k in keys.split()]
def compact(x):
    return f'{x/2**20:.2f}'
def ratio(r):
    return f"{float(r['ratio']):.2f}×"
def main():
    a=read('parity_track2a.json')
    d=rows('dp_paired.tsv')
    life=rows('dp_lifecycle.tsv')
    geo=rows('geom_paired.tsv')
    cold,full=geo[:2]
    per=geo[2:]
    geom=a['geometry']
    peak=a['peaks']
    tests=[r for r in a['dp']['tests']if r['case']=='full']
    header='采用借用视图时，三项主测试均通过' if all(v=='PASS'for v in a['verdict'].values()) else '部分测试未通过'
    data=[]
    add=data.append
    add(f"""# Track 2A · 复用缓冲、评分矩阵与三维迭代

**{header}。** 本机冻结面板，2026-12-28 UTC。2A-1 和 2A-2 的主结果以可立即读取、下次调用前有效的视图为准。若调用方需要同时保留多批独立结果，mode 0 和 mode 2 带回溯未达到同一延迟门槛。三维为固定输入的计算几何测试，未测真实建库、整条预测管线或生物学精度。

## 1. 三种 DP 的正确性

|模式|查询数|比对数|格数|映射位置数|FP32 位差条数|int32 映射差数|
|---|---:|---:|---:|---:|---:|---:|""")
    for t in tests:
        add(line(t['mode'],t['queries'],t['pairs'],t['cells'],t['map_entries'],
                 sum(r['uint32_diff']for r in t['checks']),sum(r['int32_diff']for r in t['checks'])))
    add("""
普通页和锁页、仅分数和带路径分别比对冻结 affine_ref.so。额外覆盖 1,643 个字符样例、108 个几何样例、4 个 512 边界样例和 267 个矩阵样例。矩阵含相邻 ULP、±0、并列及各个长度分界。对 769/1025 列走显式 CPU 原式回退。真实 6,928 个矩阵全部走 GPU。另强制 2 MiB 目标分块并复核路径，6 个 NaN/Inf 负例、错误偏移、关闭后误调用均拒绝，检查独立副本和改变输入后重算。详见 dp_parity.json。

## 2. 主机缓冲与带宽

以下各表的时间均为 ms，列中时间是六次中位数。倍数是同轮 CPU4/GPU 的配对中位数。CPU4 为四线程直接调用冻结标量库。普通页、锁页均复用上下文和工作区。GPU 总时间从输入描述符检查和打包至同步、完整回传、返回分数与映射视图。每轮上传输入，没有设备答案缓存。H2D 是主机到设备，D2H 是设备到主机。纯核列为已上传数据的 CUDA 事件，分数和回溯两段之和，不含输入有效性检查。

|模式|输出|CPU4|普通页|锁页|锁页 P95|锁页 H2D|锁页纯核|锁页 D2H|锁页倍数|锁页独立副本|
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|""")
    for r in kv(d,backend='pinned',case='full'):
        p=kv(d,backend='page',mode=r['mode'],trace=r['trace'],case='full')[0]
        add(line(r['mode'],'带路径' if r['trace']=='True' else '仅分数',num(r['cpu4']),num(p['gpu']),
                 *timecols(r,'gpu gpu_p95 h2d kernel d2h'),ratio(r),num(r['own_copy'])))
    add("""
- **mode 0/2 在普通页复用时已达标。** 两者以 cudaHostAlloc 管理锁页输出。复制约 5.2/55.7 MiB 路径至新数组时延迟明显上升。独立副本列统计整次调用和拷贝的总耗时。调用方可逐批消费借用视图。没有根据差值直接推断主机缺页次数。
- **mode 1 的主要收益来自完整上传提速。** 73,312,540 个分数共 293,250,160 B。锁页配置另对稳定源数组一次 cudaHostRegister，每轮仍完整 H2D。普通页未达到 5× 门槛，锁页下两种输出均达标。若每次更换源数组，需重新计算注册、解除注册及构造矩阵的代价。
- 预设的带路径热批门为 mode 0 ≤6 ms 且 ≥40×，mode 2 ≤40 ms 且 ≥25×，mode 1 ≥5×。逐位容差为零。速度比未与上一阶段不同时间窗的数据混算。

### 冷启动与扩容

|模式|配置|创建上下文|注册输入|首批仅分数|首批含准备|首次带路径|其中扩容|销毁|
|---|---|---:|---:|---:|---:|---:|---:|---:|""")
    for r in life:
        add(line(r['mode'],r['backend'],num(r['create']),num(r['register']) if r['mode']=='1' and r['backend']=='pinned' else '—',
                 *timecols(r,'first first_with_setup first_path growth_alloc close')))
    add("""
每个进程先执行一次全量仅分数，再首次扩到全量回溯。两次均计入建池和扩容的实际成本，随后热批复用。首批含准备的时间为每轮先求和再取中位数。操作系统页缓存未清空，未计程序编译、解释器导入与读取冻结面板。释放包含注销已注册输入。

### 小批及模式 1 长度分桶

|模式|负载|对数|CPU4 带路径|锁页带路径|配对倍数|
|---|---|---:|---:|---:|---:|""")
    for r in kv(d,backend='pinned',trace='True'):
        if r['case']!='full':
            add(line(r['mode'],r['case'],r['pairs'],*timecols(r,'cpu4 gpu'),ratio(r)))
    add(f"""
one_pair 为单对，eight_pairs 为前八对。batch1 为最短查询对本面板全部适用目标。实测单对及八张矩阵由 CPU 占优，短矩阵组带路径的加速也低于 5×。B2 联测应保留原始分桶、分阶段依赖与小批回退。完整明细见 dp_paired.tsv 和 dp_lifecycle.tsv。

## 3. 四起点三轮的全库迭代

对 12 条查询各扫描 8,199 个紧凑点集，98,388 对包含自身。每对依次用恒等、等比例全长、前缀、后缀起点。每次由上一姿态变换原始查询，转回 FP32 做 mode 2，按路径在原始坐标上重拟合 FP64 正旋转。路径和按查询点数归一化，空位贡献为零。相等时保留较早轮。共执行 {geom['dp_calls']:,} 次 DP，{geom['dp_cells']:,} 格。工作区复用同一份历史，正式计时不跨 PCIe 回传所有中间路径。

|项目|CPU4 全批|GPU 全批|GPU P95|设备计算|GPU 均摊每查询|配对倍数|
|---|---:|---:|---:|---:|---:|---:|""")
    for r in [cold,full]:
        add(line('首次' if r['phase']=='first' else '热态',*timecols(r,'cpu4 gpu gpu_p95 kernel ms_per_query'),ratio(r)))
    add(f"""
GPU 首批连同首次上下文创建为 {num(cold['first_incl_setup'])} ms。热批包含初值、变换、DP、每轮回溯、Kabsch、计分、最佳路径和结果回传、稳定排序。热批实测 H2D {num(full['h2d'])} ms，D2H {num(full['d2h'])} ms。速度门为同算法 CPU4 配对 ≥20×。

|查询原行|有效点数|单独启动 CPU4|单独启动 GPU|GPU P95|配对倍数|
|---|---:|---:|---:|---:|---:|""")
    manifest=read('../../phase1_exec/audit/PHASE1_FROZEN_MANIFEST.json')['mode2_panel_totals']
    for r,k,L in zip(per,manifest['q_rows'],manifest['q_compact_lens']):
        add(line(k,L,*timecols(r,'cpu4 gpu gpu_p95'),ratio(r)))
    add(f"""
单独启动指同一已建上下文中的实际一次查询提交与同步，仍上传完整库。每条查询都与其自身 CPU4 同工作量对照。

### 误差和退化

- 全量对比 {geom['step_path_elements']:,} 个中间路径位置。映射差异 {sum(geom['step_path_positions_different'])}，各轮 DP 分数位差 {geom['dp_uint32_diffs']}，最佳姿态或轮次差异分别为 {geom['seed_choices_different']} 和 {geom['iteration_choices_different']}，完整排名差异 {geom['rank_positions_different']}，退化状态差异 {geom['guard_state_diffs']}。
- CPU 与 GPU 采用同一确定性 FP64 单侧 Jacobi 算法，非退化最大 |ΔTM| = {geom['max_non_degenerate_delta_tm']:.4g}，门槛 1e−5。数值一致性只适用于此次双端算法与面板。对独立 NumPy SVD 裁判 tbm_metrics.kabsch_fit，抽取 {geom['numpy']['n']} 个获胜路径，最大 |ΔTM| 为 {geom['numpy']['max_rms_rotation_translation_tm'][-1]:.3g}，RMSD 差为 {geom['numpy']['max_rms_rotation_translation_tm'][0]:.3g}。
- 行向量变换采用 P @ R + t。正交误差最大 {geom['max_orthogonal_error']:.3g}，行列式对 +1 的最大误差 {geom['max_determinant_error']:.3g}。全量初始化与重拟合分别有 {geom['seeds_statuses_gpu'][5]:,}、{geom['refit_statuses_gpu'][5]:,} 次校正反射，实际退化对数 {geom['degenerate_pairs_gpu']}。额外 171 组探针覆盖不足三点、零方差、共线、近共线、反射及平面点。7 组退化保留传入的非恒等姿态。步骤状态与探针结果见 geom_parity.json、geom_cpu4.json、geom_gpu.json。
- 单次迭代的 DP 分数含间隙和常数项，重拟合后的 TM 仅按路径距离求和。二者分别保存。此结果不支持对生物学准确率、可用模板比例或未知查询推理质量作推断。

## 4. 运行与审计

- RTX 4090，GPU 0，sm_89，CUDA 12.9，禁融合乘加与快速数学。CPU 32–47,96–111，4 计算线程的冻结标量函数。独立进程错峰。正式计时单进程记录最大 {peak['observed_threads']} 线程、RSS {peak['host_rss_kib']/1024:.2f} MiB。最大显式设备工作区 {compact(peak['peak_workspace_bytes'])} MiB，整卡已用最高采样 {compact(peak['max_card_bytes_sampled'])} MiB，含既有占用，非连续峰值监控。最大主机输出池 {compact(peak['max_output_pool_bytes'])} MiB，另有可选源矩阵注册。
- 第一次取得锁时碰到一次本组自身的三维开发抽查，首轮的负载隔离不能保证。全部 117 条 rep=0 记录原样保留，不参加门槛计算。事前记录见 dp_overlap_note.txt。补跑同顺序的整轮 rep=6，使用 1–6 六个完整独占配对。几何另测 0–5 六轮，无剔除。运行记录及 UTC 窗口见 locks_track2a.jsonl。""")
    for r in records('locks_track2a.jsonl'):
        add(f"- {r['name']} 从 {r['start']} 至 {r['end']}。")
    add("""
审计入口为 parity_track2a.json、report_track2a.py、REPRODUCE.md。三份原始时序文件和三个 TSV 保留全部明细。可直接用 Python 与 C 接口接入，调用方须遵守借用视图的生命周期。未修改冻结源或使用目标查询表。""")
    (ROOT/'TRACK2A_SUMMARY.md').write_text('\n'.join(data)+'\n')
if __name__=='__main__':main()
