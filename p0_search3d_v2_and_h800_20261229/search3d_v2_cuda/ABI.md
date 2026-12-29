# search3d v2 · C ABI 1 与外部复核

入口为本目录的 `libsearch3d_v2_gpu.so`。头文件 `search3d_v2.h` 引用同目录的 `ultra_affine_v2.h`，只调用 s3_ 前缀的五个符号。面向 sm_89，动态库自带静态 CUDA runtime。设备选择用调用者的 CUDA_VISIBLE_DEVICES，库内只使用逻辑卡 0。Codex #2 请在自己目录编译或输出，设 CUDA_VISIBLE_DEVICES=1、PYTHONDONTWRITEBYTECODE=1 和自己的缓存目录，勿向本目录写入。可直接阅读 `abi_check.c` 的完整 C11 调用。实测五项结构大小依次为 20、96、280、704、128 字节。

## 数据布局

- 用 s3_create() 新建单调用者上下文。s3_destroy(ctx) 释放可复用的 GPU 工作区。s3_abi(sizes) 在 uint64_t[5] 中给出结构大小，版本返回 1。s3_run 成功返回 0，失败读取 s3_error() 并丢弃这次的所有输出。
- C 结构体原生对齐，CPU 侧输入输出由调用者持有。xyz 是有限 float32[bases,3]，orig 是 int32[bases]，可为空。每一段 orig 必须非负严格递增，表示紧缩点在原轴的位置。无缺失可传 NULL。模板或查询共享底层 bank 合法，每段偏移以点为单位。
- UaPair 的 query、target、n、m 为四个 int32，末尾为 float32 scale。q 在前，t 在后，长度取各自有效点数。标准值由 double 计算 1 / d0(n)^2 后转为 float32。上游先去掉非有限行。小于 3 点的轴明确报错。
- count 每次 1 到 1,000,000，超过可分多次。单次 bank 的输入偏移受 int32 ABI 约束。无 768 或 4096 序列长截断。实际可运行长度受输入、前沿、输出和单行带方向存储限制。溢出或无法容纳最小合法单元均须处理异常。
- flags 位 0 强制分块，位 1 精排，位 2 强制用前缀重算替代保存检查点。trace_limit 是字节数，0 表示使用上限 8 GiB 和剩余可用量的较小值。pose_group 为 1、2、4，只影响同时在途的粗排起点数。
- scores 为必需的 double[count] 粗排最佳值。stats 为必需的 S3Stats*。其他输出可空。精排输出须开启位 1。所有数组按输入对顺序返回。N 取所有 n 之和，winner 和 fine_winner 为 int32[N]，history 为 int32[12,N]，scored_pose 为 S3Pose[12,count]。按 n 前缀和切取每对。每个标量映射给出紧缩模板下标，空位为 -1。输出时用两侧 orig 还原。
- S3Result 保留冻结 280 字节布局。步号 s=3×初始姿态号+迭代号。dp[s] 为本次路径的 FP32 终点，tm[s] 为在该路径上重新拟合后以 FP64 计算的分数，scored_pose[s,i] 与 history[s,offset:offset+n] 成对。pose 的前三个向量存旋转矩阵的列向量，NumPy 表达式为 `q.astype('d') @ pose[:3].T + pose[3]`。status 的前 4 项对应起点，后 12 项对应各轮拟合。
- S3Fine.best 为 -1 时完整保留原赢家，其他值为 4×种子号+迭代号。values 的跳过哨兵是 -1，fit_status 对应 255。skip 的 0 为运行中，1 至 4 表示匹配点不够、零方差、秩低于 2 或反射歧义。拟合状态 5 为反射校正成功。skip 的 6、7、8 分别为跨缺失断点、缺少可用的不同偏移窗口、重复对应。种子 0 延续原赢家，11 使用原赢家路径上的连续匹配片段，其他非空种子为无空隙窗口。
- stats 的 device_used_bytes 是 cudaMemGetInfo 观察到的整卡已用最大值，包含背景占用。每次分配前后和结尾同步后测量。kernel 内无额外 malloc。arena_bytes 为上下文复用的工作区最大值，trace_bytes 只统计同时在途的方向区。总预算内另预留 128 MiB。具体字段见头文件。

## Python 最小交叉验证

```python
from search3d_v2 import Engine, pack, compact, restore
x, ix, _ = compact(query_xyz)
y, iy, _ = compact(template_xyz)
b = pack([(x, y, ix, iy)])
with Engine() as engine:
    d = engine.run(b, history=True, force_tiled=True, fine=True, pose_group=4)
assert d["stats"]["wide"] == 1
path = restore(d["winner"], ix, iy, len(query_xyz))
```

对 dev54 做独立召回核验时，读取 `dev54_search3d_v2_results.json` 顶层 queries，用 tid 和 legal_rows_sha256 对齐。G1 对应 64+64，G1_raw128 为原始前 128。top128 是原池行号，top128_tids 是等序模板标识。top4_rows 与 top4 对应，mapping 的两列均为原始零起始下标。exhaustive.rows 与 coarse_tm、fine_tm、best、skip 平行。stress_queries 单独列出三组合成压力测试。只读该文件即可，无需复跑或接触正式面板。
