# RTX 5090 测速与调参

## 1. 指标和测试机器

本文记录 2026-07-27 的短程实验。机器为：

- NVIDIA GeForce RTX 5090，CUDA 13.0，`sm_120`；
- 双路 Intel Xeon Platinum 8470Q；
- 容器 CPU quota 为 25 cores；
- 生产绑定 GPU-local NUMA 节点的逻辑 CPU `0-23`。

`Ginterval/s` 的定义是：

\[
\frac{\text{已穷举的整数区间长度}}{\text{墙钟秒数}\times10^9}.
\]

它不是“每秒生成的二次型表示数”，也不是“每秒检查的素数数”。这个
指标最适合比较零漏检程序，因为搜索到更大的素数时，单位整数区间内的
素数密度和候选结构已自然包含在端到端耗时中。

## 2. 最终生产速度

最终 128M capacity、10G p-window、3 tiles 的可执行文件，在每个数量级
连续跑 10 个窗口，得到：

| 区间位置 | 窗口复用后的吞吐 |
|---|---:|
| `1e13` | 26.618 Ginterval/s |
| `1e14` | 27.145 Ginterval/s |
| `1e15` | 24.646 Ginterval/s |
| `9.99e15` | 22.819 Ginterval/s |

按这些点分段积分，`[1.1e12,1e16)` 约需 418,325 秒，即 **4.84 天**。
若保守地把全程都按最慢的高端速度计算，则约 **5.07 天**。实际规划可
采用 **4.9--5.2 天**，不含服务器抢占、停机和热降频。

正式长跑初段曾显示约 27.6 Ginterval/s，与短测数量级一致；单条进度的
瞬时速率会受 leaf 结构和 GPU 调度波动影响，应看多个窗口而不是挑最高
的一行。

## 3. q-limit

在约 `9e15`、区间长度 `3e9`、64M capacity、两 sizing leaves、24 CPU
workers、CPU chunk 8 下：

| 配置 | 三次均值 |
|---|---:|
| `q-limit=5000` | 17.763 Ginterval/s |
| `q-limit=10000` | 17.937 Ginterval/s |
| `q-limit=10000`，不绑定 host CPU | 17.858 Ginterval/s |

`q-limit=10000` 的三次原始结果为 17.886、17.981、17.944 Ginterval/s。
增加 tail 投影会多做 GPU 模幂，但减少 rough/easy/CPU 的下游工作；在
这台机器上 10000 略好于 5000。继续增大并不保证更快，因为小素数带来
的边际候选削减会下降。

## 4. window、capacity 和 leaf

旧的 64M/two-leaf 配置随区间大小的速度：

| 区间位置 | 平均吞吐 |
|---|---:|
| `1e13` | 22.591 Ginterval/s |
| `1e14` | 22.077 Ginterval/s |
| `1e15` | 20.200 Ginterval/s |
| `9.99e15` | 17.898 Ginterval/s |

在高端进一步联合调整 packed capacity 与窗口：

| Packed capacity | p-window | 高端吞吐 | host RSS + GPU 峰值 |
|---:|---:|---:|---:|
| 64M | `4e9` | 17.990 Ginterval/s | 3,105 MiB |
| 128M | `1e10` | 19.929 Ginterval/s | 4,654 MiB |
| 256M | `2e10` | 19.805 Ginterval/s | 7,876 MiB |
| 512M | `4e10` | 19.964 Ginterval/s | 14,346 MiB |

512M 在这组样本中只比 128M 快约 0.18%，内存却约为三倍；所以生产选
128M。最终流水线又消除了频繁持久化等开销，才得到上一节 22.8--27.1
Ginterval/s 的窗口复用结果；不要把不同阶段的表格误当成同一个二进制
的直接 A/B。

固定其他参数时，1、2、4、8 个 sizing leaves 曾分别得到约：

```text
16.60, 17.36, 16.48, 14.72 Ginterval/s
```

leaf 越多并非越快。每次分割都有 count/scan/launch 固定成本；leaf 太
少又可能产生很长的单行串行尾部。最终的 `--window-tiles 3` 会随窗口
端点动态缩放，在高端形成约 1300 万 `M` 行的 tile。

把整个 `[1.1e12,1e16)` 设为一个窗口是反例：线程以 `M` 行并行，一个
超宽窗口让每个 `M` 线程串行枚举巨量 `A`，容量递归还反复重算父节点。
旧实验约 **10.7 小时**才出现第一条进度，不适合长跑。

## 5. CPU 是否还是瓶颈

在约 `9.99e15` 的典型 `3e9` 批次：

```text
前端最终候选          约 1,220,000
送入 easy-chain       约   582,000
easy-chain 证书拒绝   约   574,000
CPU exact fallback    约     8,000
```

因此最终版本的 CPU 不再是主瓶颈。CPU 的任务是：

1. 对 GPU 未能完整认证的 `p-1` cofactor 做确定性素性测试；
2. 用试除和 Pollard--Rho 完全分解；
3. 对每个尚未覆盖的完整素数幂 `q^e` 算 `tower_mod(q^e)` 和投影；
4. 确认候选 `p` 为素数，并持久化真正因数。

24 个持久 worker、动态 chunk 8 足够吸收当前约几千到几万个 fallback。
主要耗时在 GPU 的 form 生成、完整 prime-power 投影、rough/easy-chain
及其 host/device 搬运。单看 CPU 利用率较低不是浪费 CPU，也不是提高
线程数就能线性提速的信号。

## 6. tower cache

`--tower-cache 100000000`：

- 一次构建约 10.0--10.4 秒；
- host 存储 5000 万个奇数模数 residue，约 200 MB；
- rough 与 easy-chain GPU 过滤器各上传一份；
- 整个多窗口进程只构建一次。

减小它会省启动时间和数百 MB，但使更多 Carmichael 链无法在 GPU 完整
证明，从而增加 CPU fallback；增大它则可能收益很小且增加显存。对数日
长跑，10 秒启动成本可忽略，当前 100M 是合理点。

## 7. checkpoint 与日志参数

早期每 leaf 持久化的测试有约 2--3% 开销。生产使用：

```text
--checkpoint-seconds 10
--progress-seconds 30
```

这样 durable 丢失窗口最多通常只有十余秒工作，而 fsync 不再每个很小
leaf 触发。显示更频繁不会提高安全性，只会增加 `iostream`/`tee` 开销；
显示更稀疏也不会让 checkpoint 变稀疏。

## 8. CPU 与 NUMA 调参

生产脚本用：

```bash
taskset -c 0-23
```

把协调线程、CUDA host 工作和 CPU verifier 绑定到 GPU-local NUMA
节点。短测相对不绑定约快 0.4%，差异不大但稳定。不要把
`--cpu-threads` 设成机器报告的全部逻辑核而忽略容器 quota；过量线程会
增加调度和缓存抖动。

`--cpu-chunk 8` 是 worker 从共享游标一次领取的候选数。更小会增加原子
争用，更大会造成慢 cofactor 集中在某个线程的尾部。只有 CPU fallback
重新成为显著瓶颈时，这个参数才值得重测。

## 9. 怎样做可信的 A/B 测速

1. 不要与正式长跑同时占用同一 GPU。
2. 使用相同区间位置、长度、cache warm-up 和 exact backend。
3. 至少重复三次，忽略第一次 CUDA/context 冷启动，或把冷启动单独列出。
4. 比较端到端 `Ginterval/s`，同时记录 final CPU count、GPU 利用率、
   功耗和显存。
5. 新的拒绝优化必须先用 `--exact-backend compare` 和独立验证器证明
   没有 unsafe rejection。
6. 高端区间比低端更能揭示长 `M` 行、分解和内存容量问题。

示例短测命令应使用独立 checkpoint 文件，或不使用 checkpoint：

```bash
taskset -c 0-23 ./build/cubic_form_bench \
  --start 9999000000000000 \
  --end   9999010000000000 \
  --exact \
  --exact-backend rough \
  --q-limit 10000 \
  --cpu-threads 24 \
  --cpu-chunk 8 \
  --tower-cache 100000000 \
  --p-window 10000000000 \
  --window-tiles 3 \
  --value-capacity 128000000
```

在新版本发布前，再把同一短区间改为 `--exact-backend compare` 做正确性
门槛；compare 的速度不是生产速度。

## 10. 怎样判断一个优化值得保留

对于 exact 模式，直接比较完整整数区间吞吐即可。对于允许漏检的模式，
不能只看

```text
区间速度 × (1 - 漏选率)
```

因为跳过小素数区间后，到更大区间的因数先验概率还会下降。漏检率低于
约 1% 时可近似当作 exact 的性能变体；显著漏检的 easy-only 只有在它
相对 exact 得到很大倍数时才有意义。本轮优化最后使 exact 流水线本身
达到约 23--27 Ginterval/s，因此生产更倾向零漏检，而不是用明显漏检
换取不足一个数量级的提升。
