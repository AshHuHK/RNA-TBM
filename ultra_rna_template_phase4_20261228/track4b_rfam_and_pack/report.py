"""Build the human report and compact machine-readable audit from the final evidence."""
from windows import *
from pack_audit import rows,compare
from collections import Counter
import statistics as st
import platform,numpy as np

def generate():
    inputs=(W/'logs/frozen25.log').read_text()
    assert inputs.count(': OK')==25
    assert digest(P/'phase4_discussion/PHASE4_FROZEN_SPEC_v1.md')=='78e7373dc6c36d5824e8c58b5c649ef29754afbe63682f09f2312904154da780'
    for log in ['tests','release_tests']:
        txt=(W/'logs'/f'{log}.log').read_text()
        assert 'Ran 31 tests' in txt and '\nOK\n' in txt and 'skipped=' not in txt
    assert read('adversarial.json')['count']==39
    calib=read('rfam_overhead_calib.json')
    results=rows('rfam_runs.jsonl')
    assert len(results)==16
    rf=read('rfam_metrics.json')
    pm=read('pack_metrics.json')
    prof=read('profile_pack_factorial.json')
    par=read('pack_parity.json')
    defs=read('defaults.json')
    release=read('release_checks.json')
    scan=read('audit_4w.json')
    assert scan['pack']==pm['workers']['4']
    assert prof['outputs_verified']==5760 and par['bad']==0
    assert pm['time_gate']==(defs['pack_cpu_exact']=='all')
    assert rf['passed']==(defs['rfam_4w']=='dynamic')
    assert len(release['cpu'])==2 and len(release['rfam'])==3
    assert all(compare(rows('pack_trials.jsonl'),n)==pm['workers'][str(n)]for n in [1,4])
    facts=rows('pack_factorial.jsonl')
    assert len(facts)==1920
    hashes={}
    for x in facts:
        assert x['hashes']==hashes.setdefault(x['key'],x['hashes'])
        assert x['mask']==(x['index']*7+x['order']*13)%32
        assert x['calls']['pairmap']==x['calls']['pre_u']==x['dp'][0]
        assert x['calls']['align']==3*x['calls']['pairmap']
        assert sum(x['exclusive_ns'].values())+x['residual_ns']==x['pack_ns']
    assert len(hashes)==60
    runtime=dict(python=platform.python_version(),numpy=np.__version__,kernel=platform.release(),
                 CPU=sorted(os.sched_getaffinity(0)),gpu_visible=os.environ['CUDA_VISIBLE_DEVICES'],
                 threads={k:os.environ[k]for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    meta=dict(frozen_inputs=25,source_manifest=digest(mf_path),audit_passed=True,runtime=runtime,
          pack=par,pack_factorial=dict(masks=32,keys=60,checks=5760,bad=0,independent_m3_per_mask=1218,
             cpu_align_per_mask=3654,totals_verified=True),cpu_timing=pm,
          rfam=dict(panels=rf,files_checked=64,bad=0,**scan['rfam']),
          adversarial=read('adversarial.json'),tests=dict(original=20,dynamic=6,pack=5,measured_passed=31,release_passed=31),
          defaults=defs,release=release)
    save('parity_track4b.json',meta)
    t=[]
    def add(*args):t.extend(args)
    p='通过' if pm["time_gate"] else '未通过'
    r='通过' if rf['passed'] else '未通过'
    decision='按已验证范围默认开启五项优化。' if pm['time_gate'] else '保留原版默认路径，五项优化仅显式启用。'
    add('# Track 4B 验收报告','',
        f"**Rfam 四进程默认门{r}。** dev240 配对中位加速 {rf['dev240']['speedup']:.4f}×，dev60 为 {rf['dev60']['speedup']:.4f}×。四进程默认使用 `{defs['rfam_4w']}`，单进程默认使用 `{defs['rfam_1w']}`。",'',
        f"**B2 pack 默认门{p}。** 全部五项合并，独立打包净时提速 {prof['ratio']:.4f}×，减少 {prof['reduction']:.2%}。{decision}两份 CPU 契约、全组合输出和对抗项全部通过。",'',
        '结论只覆盖冻结开发折的精确 CPU 路径。未测 GPU、未写共享缓存，未访问额外评估集。两项门槛各自判定，打包阶段收益不能直接当作全程收益。','',
        '## Rfam 调度','',
        '调度器只看长度和原位置。长度降序、同长输入序，≥100 nt 的前四条先发，余下长条逆序单发，短条每八条一批。dev240 为 44+25 批，dev60 为 16+6 批。每槽只运行一个单线程子进程，保留 `--cpu 0 --noali --rfam --cut_ga --toponly`，无批级 `-Z`。各批成功后按查询原序和键内行序归并，再统一执行 cmfetch、cmalign 与投影。','',
        '### 进程开销校准','',
        '固定 dev240 最短的 64 条，三种拆分与每批 16 条的基准使用完全相同的总工作量。四次轮换次序，16 组命中摘要相同。','',
        '|每批记录|子进程数|整轮中位秒|子进程累计中位秒|','|---:|---:|---:|---:|')
    for q in ('1','4','8','16'):
        c=calib['metrics'][q]
        add(f"|{q}|{c['n_processes']}|{c['wall_median_s']:.4f}|{c['sum_median_s']:.4f}|")
    add('',f"对每轮子进程累计时间与启动次数拟合斜率，取四轮中位，每额外启动一次约 {calib['median_slope_s']*1000:.2f} ms。含启动、文件系统、轮询和并发竞争。dev240 比静态多 65 次，均摊四槽的估计开销为 {calib['projected_65_extra_per_four_s']:.3f} s，未从实测时间中扣减。",'',
        '### 安装后 CLI 全程配对','',
        '|面板|四进程静态秒|四进程动态秒|逐对倍数|配对中位|胜场|单进程静态 / 动态秒|空键|','|---|---|---|---|---:|---:|---:|---:|')
    def show(x):return ' / '.join(f'{v:.3f}' for v in x)
    for k in ['dev240','dev60']:
        x=rf[k]
        single=[z['wall_s']for z in results if z['panel']==k and z['n']==1]
        add(f"|{k}|{show(x['static_s'])}|{show(x['dynamic_s'])}|{show(x['ratios'])}|{x['speedup']:.4f}×|{x['wins']}/3|{show(single)}|{x['empty']}|")
    add('',f"顺序为 AB、BA、AB，A 为静态。包含解释器、输入验签、扫描、归并、投影、落盘与退出。门槛为 dev240 ≥1.20× 且至少两胜，dev60 回退 ≤5%。按两臂中位数之比，dev240 与 dev60 另为 {rf['dev240']['ratio_of_medians']:.4f}× 和 {rf['dev60']['ratio_of_medians']:.4f}×。单进程没有可补位的空槽，两面板额外启动都增加耗时，故保留静态默认。显式 `--schedule dynamic` 仍可做单进程等价检查。",'',
        '每面板各 8 次，四件 `hit17.tsv`、`canonical.json`、`projection.json`、`dev2171_projection.json` 逐字节一致，空键全部保留。364 份动态日志和 364 份表都以成功标记结束。非零退出、日志截断和查询标识错配均触发取消，其他子进程回收，无成功清单。详见 `rfam_metrics.json`、`rfam_batches.tsv`、`logs/release_tests.log`。','',
        '## B2 打包净时与消融','',
        '对各键现场分类一次，以同一个 q 及该键活跃的 UID 数据为输入。每种组合独立读回压缩中间件，仅计 finish。轮转 32 个掩码，每个键每种开关一次。嵌套时间逐层扣除子调用，完整热批不带剖析包装。每一种均独立执行 1,218 次 m3 重放与 3,654 次 align。每键每组合的三件输出均匹配冻结 A。每个组合的原始时间和互斥项目见 `pack_factorial.jsonl` 与 `pack_factorial.tsv`。','',
        '|开关|单开净秒|全开去除此项净秒|16 对平均节省毫秒|','|---|---:|---:|---:|')
    for k in ['uid','nominate','medoid','features','fill']:
        z=prof['effects'][k]
        add(f"|{k}|{z['single_s']:.4f}|{z['all_except_s']:.4f}|{z['mean_saved_s']*1000:.2f}|")
    x,y=prof['summaries']['0'],prof['summaries']['31']
    add('',f"原版 {x['pack_s']:.6f} s，全开 {y['pack_s']:.6f} s。互斥项覆盖 {x['coverage']:.2%} / {y['coverage']:.2%}，其余 {x['residual_s']:.4f} / {y['residual_s']:.4f} s 计入净时。独立净时门同时要求 ≥1.10× 和节省 ≥10%。各因素存在交互，平均节省不直接相加。",'',
        '|互斥项目（累计秒）|原版|全开|','|---|---:|---:|')
    for k in ('pre_u','nominate','medoid','features','fill','align','pairmap'):
        add(f"|{k}|{x['net_s'][k]:.6f}|{y['net_s'][k]:.6f}|")
    add('','UID 数据只在单键使用，按 q 对象身份隔离，离开作用域即清除，包括异常。排序保留稳定平局、两档排名、PDB 与 UID 去重、满 20 后拒绝原因。medoid 保持 NumPy FP64 SVD、块长 96 及累加顺序。特征和填充仅消除等价索引与纯 Python 操作。测试刻意损坏首条提名的映射，确认独立重放断言仍拒绝该输入。','',
        '## 全程配对与守门指标','',
        '以下各列均按原版 / 全开排列。冷热批为秒，键 P95 为毫秒。每臂一次预热，五对热批按 AB、BA、AB、BA、AB，双会话共用同一工作池。增幅以全开除以原版再减一计算，热批比较两臂中位数，另列逐对增幅中位。键 P95 用每臂 300 项线性分位。冷批为每臂一次全新进程，不清理系统页缓存。','',
        '|进程|冷批|热批中位|热批增幅|配对增幅|键 P95|P95 增幅|门槛|','|---:|---:|---:|---:|---:|---:|---:|---|')
    for n in ['1','4']:
        z=pm['workers'][n]
        d=z['deltas']
        def both(k,scale=1):return show([z[v][k]*scale for v in ['off','all']])
        add(f"|{n}|{both('cold_s')}|{both('warm_median_s')}|{d['warm']:+.2%}|{d['paired']:+.2%}|{both('key_p95_s',1000)}|{d['key_p95']:+.2%}|{'通过' if z['passed'] else '未过'}|")
    peak=max(v['rss_peak_sum_kib']for v in rows('pack_trials.jsonl'))
    add('',f"两个并发度的热批、热键 P95 均须不超过 +3%。搜索进程及其工作进程的各自峰值 RSS 之和最大 {peak/2**20:.2f} GiB，含共享映射的重复计数。调度父进程不做模型计算。整批包含分类、压缩与读回、打包、输出、摘要和清单。单键计时覆盖进入 reference.full 至三件输出写完，沿用 Phase 3 分母。",'',
        '## 字节验收及可移交内容','',
        '|项目|核验范围|差异|','|---|---|---:|',
        '|full_evidence|1w 和 4w，每批 37 字段、9,754,681 元素、60 JSON、180 文件对 A，28 批|0|',
        '|std_only|1w 和 4w，每批 9 字段、540,380 元素、60 文件对 S，2 批|0|',
        '|五因素消融|32 × 60 × 3 份文件对 A|0|',
        '|Rfam|16 次 CLI × 4 件|0|',
        '|回归|39 项对抗，测量包和发布包各 20 项原测试、6 项调度、5 项打包|0|',
        '|默认路径复验|重新安装的 1w 和 4w 双契约 480 份文件，另有 3 组 Rfam 默认 CLI|0|','',
        '30 批文件逐个核对原始字节及 SHA-256。每个进程数、选项、契约的第一套对照另核验全部数组的字段名、dtype、shape 和原始字节，其余批次核对文件摘要及字节一致性。原始表见 `pack_trials.tsv`、`pack_keys.tsv`，逐文件明细见 `pack_hashes.jsonl`。生成的默认配置见 `defaults.json`，安装后的完整复核见 `release_checks.json`。','',
        '可直接移交 `rfam_dynamic_adapter.py`、`pack_opt_adapter.py` 和 `track4b_hooks.patch`。`REPRODUCE.md` 说明离线复现、选项、适配器作用域和最小集成办法。清单与上游缓存身份未改变。','',
        f"Python {runtime['python']}，NumPy {runtime['numpy']}。CPU 48–63、112–127，CUDA 不可见，BLAS 单线程，至多 4 个计算工作进程。输入验签 25/25，独占同一 Phase 4 计时锁。")
    (W/'TRACK4B_SUMMARY.md').write_text('\n'.join(t)+'\n')
    print('report written',defs,sorted(par['details']),flush=True)
if __name__=='__main__':
    with locked('report-and-summary'):generate()
