# 编译、运行与长跑运维

## 1. 推荐环境

当前生产配置在以下机器上完成了编译、验证和测速：

- NVIDIA GeForce RTX 5090，CUDA 13.0，计算能力 `sm_120`；
- Linux x86-64；
- CMake 3.22 或更高；
- 支持 C++20 的 GCC/G++；
- 24 个分配给本任务的 CPU 逻辑线程。

Blackwell GPU 必须使用支持 `sm_120` 的 CUDA 工具链。Linux Release 构建命令是：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAST2POWER_CUDA_ARCHITECTURES=120
cmake --build build -j24
```

构建后至少先运行：

```bash
./build/cubic_form_bench --help
./build/check_tower_cache 1000000
python3 tools/validate_cubic_forms.py \
  --limit 2000000 \
  --high-k-limit 50000000
python3 tools/independent_exact_oracle.py
```

无 CUDA 的机器可以只构建正式 CPU validators：

```bash
python3 -m pip install -r requirements-validation.txt
cmake -S . -B build-cpu \
  -DFAST2POWER_BUILD_CUDA_SEARCH=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

若是首次拿到一台新机器，建议再选一个短区间运行
`--exact-backend compare`。该模式会分别执行 direct 和 rough 两条 exact
路径；结果不一致时程序报错且不推进 checkpoint。

## 2. 生产脚本

生产入口是根目录下的
[`run_1p1e12_to_1e16.sh`](../run_1p1e12_to_1e16.sh)。第一次使用先保证它可执行：

```bash
chmod +x run_1p1e12_to_1e16.sh
```

查看它将运行的命令而不实际启动：

```bash
./run_1p1e12_to_1e16.sh --dry-run
```

在前台启动：

```bash
./run_1p1e12_to_1e16.sh
```

脚本用 `tee -a`，所以输出会同时显示在当前终端并追加到固定日志。SSH
断开后仍要继续运行时：

```bash
nohup ./run_1p1e12_to_1e16.sh >/dev/null 2>&1 &
tail -f search-1p1e12-to-1e16.log
```

脚本用非阻塞 `flock` 锁住
`search-1p1e12-to-1e16.lock`；误启动第二份时它会立即退出，不会让两个
进程同时改写同一个 checkpoint。

## 3. 搜索范围与窗口

程序允许的最小起点是

```text
2^40 = 1,099,511,627,776
```

生产脚本使用较整齐的

```text
start = 1,100,000,000,000
end   = 10,000,000,000,000,000
```

也就是严格搜索半开区间 `[1.1e12,1e16)`。`--p-window` 接受任意正整数，
不要求是整数个 `G`。脚本选择 `10,000,000,000`，因而窗口恰好是
10G 且从起点整齐排列。

不要把整个 `[1.1e12,1e16)` 当成一个窗口。二次型内核以 `M` 行为并行
单位；窗口太宽会让少数线程在一行内串行走过数百万个 `A`，而容量分裂
还会重复父节点的计数。10G 窗口可复用同一份缓存和 CUDA 上下文，同时
避免这种长尾。

## 4. 启动阶段为什么会暂时没有进度

生产参数 `--tower-cache 100000000` 会先构建 5000 万个奇数模数的塔剩余
缓存，然后各上传一份给 rough 和 easy-chain GPU 过滤器。在当前服务器
上，这一步实测约为 **10.0--10.4 秒**。CUDA 上下文创建和首次动态分配
还会带来少量额外时间。

正常情况下不应等待数分钟。如果长期停留在
`Building CPU tower cache`，依次检查：

```bash
ps -o pid,etime,%cpu,rss,cmd -C cubic_form_bench
nvidia-smi
dmesg --ctime | tail -n 30
```

可能原因包括另一任务占满 CPU、内存压力、服务器冷启动或程序并非当前
Release 二进制。不要仅凭启动阶段没有进度行就删除 checkpoint。

## 5. 多久输出一行

脚本设置：

```text
--checkpoint-seconds 10
--progress-seconds 30
```

因此稳定运行时大约每 30 秒显示一条进度。`progress-seconds` 是最短
墙钟间隔，不强制在一个 GPU leaf 的中间打断；一条 leaf 恰好跨过时限
时，输出会略晚。发现因数时会无视常规间隔立即输出和保存。

checkpoint 约每 10 秒提交一次，同样只会在一个已经完成 CPU exact
验证的批次边界上推进。checkpoint 频率与进度显示频率相互独立。

## 6. 进度字段

典型进度行包含：

```text
p-durable=... (...%), active=[...,...), M-next=...,
raw=..., work=..., CPU=..., rough-fallback=...,
factors=..., rate=... Ginterval/s, ETA=...
```

字段含义如下。

| 字段 | 含义 |
|---|---|
| `p-durable` | 已经持久化完成的连续数值前缀右端点；小于它的区间在 crash 后无需重算 |
| `active=[x,y)` | 当前正在处理的数值窗口；它可能领先于 durable 游标 |
| `M-next` | 刚完成并被打印的 CPU batch 之后的下一 `M` 行；它不一定已经达到下一次 10 秒 durable commit |
| `raw` | 该 leaf 通过 form、Adam、3-primary 及 `q<=q-limit` 全部 GPU 前端投影后的候选数 |
| `work` | host 复制及可选去重后交给 exact backend 的候选数；生产关闭去重，通常等于 `raw` |
| `raw/work/CPU` 中的 `CPU` | 经过 rough 与 easy-chain 后最终需要 CPU exact completion 的候选数 |
| `rough-fallback` | rough/easy 整条预筛流水线保守下放给 CPU 的数量；不是错误或漏检 |
| 后面的 `CPU=... ms` | CPU worker pool 完成该批 exact verification 的墙钟耗时 |
| `factors` | 当前完成批次实际找到的因数数；累计值也会在最终统计中给出 |
| `rate` | 已完成整数区间长度除以墙钟时间，单位十亿整数/秒 |
| `ETA` | 按当前累计/近期进度估出的剩余墙钟时间 |

这里的 `active` 比 `p-durable` 超前是正常的。程序允许 GPU 准备下一
leaf，同时 CPU 验证上一 leaf；只有 CPU 批次完成后内部 committed 游标
才有资格前移，并在到达 checkpoint 周期后成为 durable。进度行只显示
整窗口粒度的 `p-durable`，不单列 durable checkpoint 内部的 `M` 游标；
需要它时直接查看 checkpoint 文件。

## 7. leaf 是什么

一个 p-window 会按 `--window-tiles` 先切成若干连续 `M` 行块。若某块
生成候选数超过 `--value-capacity`，程序再按 `M` 行把它二分，直到每一
块都能放进工作区。最终真正执行完整 GPU/CPU 流水线的终端块称为 leaf。

leaf 大小影响的是调度粒度，而不是搜索集合：

- 太小：kernel launch、host/device 复制、checkpoint 判定等固定开销增大；
- 太大：单行串行长尾、容量超限后的父节点重计数和 CPU/GPU 重叠变差；
- 只要单个 `M` 行本身不超过容量，递归分裂不会漏掉任何行。

生产配置的 `--window-tiles 3 --value-capacity 128000000` 是在 RTX 5090
上测得的折中。不要只凭单个内核速度调整它，应比较完整 exact
端到端的 `Ginterval/s`。

## 8. checkpoint、停止与恢复

checkpoint 文件是：

```text
search-1p1e12-to-1e16.checkpoint
```

它记录影响搜索覆盖集合/游标的完整配置，以及下一个未完成的
`(p-window,M-row)` 游标。CPU 线程数、chunk、进度/持久化显示周期和
`stop-on-factor` 等不改变覆盖集合的运维参数不属于 checkpoint 格式。
写入顺序是：

1. 等上一 CPU exact 批次完成；
2. 若有因数，先追加并同步 `factors.txt`；
3. 写临时 checkpoint 并同步；
4. 原子替换正式 checkpoint；
5. 同步父目录。

因此异常退出最多重算 checkpoint 后面的少量工作，不会跳过尚未验证的
候选。恢复时必须使用完全相同的范围和影响集合/游标的配置；不匹配时
程序会拒绝读取，而不是猜测。

查看进程：

```bash
pgrep -af cubic_form_bench
```

需要停止时，对实际的 `cubic_form_bench` PID 发送 `TERM`：

```bash
kill -TERM PID
```

然后确认进程退出并查看日志末尾：

```bash
tail -n 30 search-1p1e12-to-1e16.log
```

程序没有把 `TERM` 当作“完成当前 leaf 后退出”的特殊协议；它会依靠最近
一次已提交的 checkpoint 恢复。重新执行同一脚本即可续跑。不要同时手动
修改 checkpoint。即使中断，
安全性也不依赖收到信号后再保存；最后一次已经原子提交的 durable 游标
才是恢复依据。

## 9. 找到因数后会发生什么

每个因数会同时：

- 以 `FOUND FACTOR: <p>` 写到终端；
- 通过 `tee` 进入 `search-1p1e12-to-1e16.log`；
- 单独追加到根目录 `factors.txt`。

程序对 `factors.txt` 执行 flush、文件同步及父目录同步，再允许
checkpoint 越过该批次。生产脚本带 `--stop-on-factor`，所以第一个发现
因数的批次持久化后会成功退出。可用：

```bash
cat factors.txt
grep -n "FOUND FACTOR:" search-1p1e12-to-1e16.log
```

进行确认。

## 10. 内存上界与是否会无限增长

生产配置在实际候选分布下实测约为：

- GPU 已用显存约 **4097 MiB**；
- host RSS 约 **0.38--0.45 GiB**；
- host RSS 与 GPU 合计观测峰值约 **4.65 GiB**。

核心固定工作区由 `--value-capacity 128000000` 控制。仅主 Workspace
就包含三份 8 字节数组和一份 1 字节标记：

```text
values + projected_values + work_indices + failed
= 25 bytes * 128,000,000
= 3.20 GB（十进制）
```

另外还有：

- `M` 行计数、offset 和 CUB scan 临时空间；
- rough/easy-chain 的候选、状态和输出动态缓冲；
- `tower-cache 100000000` 的 5000 万个 `uint32`，host 约 200 MB，
  rough 与 easy-chain 各有一份 GPU cache，合计再约 400 MB；
- 很小的 tail prime、tower residue、FJ base 和 CPU worker 数据。

这些数组按“见过的最大批次”扩容后复用，不会为每个 p-window 再保存一
份。已完成窗口的候选也不会留在内存中。因此内存会在开头/首次大 leaf
时上升到平台值，但**不会随运行天数或已完成窗口数无限增长**。

4.65 GiB 是观测峰值，不是代码写死的硬上限。rough/easy 和 host
vectors 会按当批 survivor 数扩容；虽然输入仍受 128M capacity 约束，
病态地让远多于正常比例的候选一路存活时，进程可能明显超过观测值，甚至
在分配失败时报错。当前没有专门的 70 GB guard。生产分布和大量短测都
远低于 70 GB，用户已选择忽略这种极小概率的异常分布。

会持续增长的是磁盘上的日志；`factors.txt` 只有发现因数才增长。按每
约 30 秒一行，数日运行的日志仍很小。当前 4.65 GiB 的实测峰值距离
70 GB 限制有一个数量级以上的观测余量，且内存不随窗口累计；这不是对
任意人工构造输入的 70 GB 形式化保证。

## 11. 常用只读监控

```bash
tail -f search-1p1e12-to-1e16.log
cat search-1p1e12-to-1e16.checkpoint
ps -o pid,etime,%cpu,%mem,rss,cmd -C cubic_form_bench
nvidia-smi \
  --query-gpu=timestamp,utilization.gpu,memory.used,power.draw,temperature.gpu \
  --format=csv
```

这些命令不会改变搜索状态。若要另跑基准或 `compare` 验证，不要与生产
进程共享同一块 GPU；并发运行会让两边的测速失真，也可能触发显存不足。
