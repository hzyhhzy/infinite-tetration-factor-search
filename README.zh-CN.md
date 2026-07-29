# infinite-tetration-factor-search

> **语言 / Language：[English](README.md) · 简体中文**

> **AI 生成与支持范围说明：** 除仓库中明确标注来源的第三方材料外，本项目
> 原创部分的数学推导和程序代码 100% 由 **ChatGPT 5.6 sol** 完成。作者本人
> 没有参与数学推导或程序代码的编写与独立审查，也不具备这些方面的专业知识。
> 如果你发现了具体的数学推导错误、算法错误或实现缺陷，欢迎提交 issue。
> 至于代码细节、编译运行、使用方法等一般问题，请优先让 Codex 或其他能够
> 阅读代码的 AI 直接分析本仓库；作者本人无法就这些内容提供可靠的技术答复。

## 问题背景与当前进度

本项目作者 **hzy** 最初在 MathOverflow 提出了
[这个问题](https://mathoverflow.net/questions/479419/is-2-uparrow-uparrow-infty-3-divisible-by-a-prime-number)：
是否存在素数整除 \(2\uparrow\uparrow\infty+3\)？

- 2024-09-23，hzy 报告已检查所有小于 \(3\times10^{10}\) 的素数，
  没有发现因数。
- 该问题在 2024-10-26 的更新中记录：**Adam P. Goucher** 使用更快的
  [CPADS 实现](https://gitlab.com/hatsya/open-source/cpads/-/blob/master/test/cpu/powermod.cpp)
  把搜索推进到 \(10^{13}\)。
- 2026-07-27 至 2026-07-30，本仓库的零漏检程序从 `1.1e12` 开始长跑，
  与此前结果保留重叠覆盖，并把区间推进到 `6e15`，仍未发现因数。

**当前对外取整进度（2026-07-30）：尚未在
\(6\times10^{15}\) 以下发现素因数。** 实际保存的 checkpoint 略微超过
这一位置，但公开里程碑保守地向下取整为 \(6\times10^{15}\)。
[原始日志、原子 checkpoint、哈希和运行清单](runs/2026-07-27--2026-07-30-rtx5090/README.md)
已经收入仓库。长跑目前处于停止状态，可以从归档游标恢复。

### 从 \(6\times10^{15}\) 继续搜索的启发式命中概率

以下以“已经检查到 \(A=6\times10^{15}\) 且没有因数”为条件。最朴素的
随机剩余类模型假设每个素数 \(p\) 以约 \(1/p\) 的概率成为因数，并把
不同素数近似看作独立。由 Mertens 估计：

\[
\lambda(A,B)\approx\sum_{A<p\le B}\frac1p
\approx\log\log B-\log\log A,
\qquad
P(A,B)\approx1-e^{-\lambda}
=1-\frac{\log A}{\log B}.
\]

| 搜索上界 \(B\) | 从当前边界起的累计新区间 | 至少发现一个因数的概率 |
|---:|---:|---:|
| \(10^{16}\) | \((6\times10^{15},10^{16}]\) | **1.39%** |
| \(10^{17}\) | \((6\times10^{15},10^{17}]\) | **7.19%** |
| \(10^{18}\) | \((6\times10^{15},10^{18}]\) | **12.34%** |
| \(10^{19}\) | \((6\times10^{15},10^{19}]\) | **16.96%** |

**这只是朴素的条件启发式，不是统计置信度、数学下界或发现保证。**
未知的算术相关性可能把有效强度从 \(1/p\) 改成 \(C/p\)，此时

\[
P_C(A,B)\approx1-\left(\frac{\log A}{\log B}\right)^C,
\]

而目前没有可靠理论给出 \(C\)。MathOverflow 原讨论也只把 \(1/p\)
作为最简单的启发式。当前程序要求 `end < 2^62`，因此 \(10^{19}\) 一行
只是超出当前 64 位实现搜索范围的数学估算。

`infinite-tetration-factor-search` 是一个支持断点续跑的 CUDA 穷举程序，
用于寻找满足

\[
2\uparrow\uparrow\infty\equiv-3\pmod p
\]

的素数 \(p\)，也就是 \(p\mid(2\uparrow\uparrow\infty+3)\)。

生产路径对指定的有限区间是**零漏检**的：GPU 只有在一个必要条件已经被
完整计算并证明失败时才丢弃候选；分解失败、有界 GPU 算法未完成、容量或
深度不足等所有不确定情况都会回退 CPU exact completion。本项目只证明
某个有限区间已经被穷举，不声称全局不存在素因数。

## 搜索对象

令

\[
T_1=2,\qquad T_{h+1}=2^{T_h}.
\]

对每个固定模数 \(m\)，\(T_h\bmod m\) 最终稳定。把这个兼容剩余类写成
\(T=2\uparrow\uparrow\infty\pmod m\)。程序搜索半开区间
`[start,end)`，并且只有在最终确认

\[
2^{\,T\bmod(p-1)}\equiv-3\pmod p
\]

后才报告因数。

命令行强制：

```text
2^40 <= start < end < 2^62
```

从而保证二次型和区间相关的 64 位整数运算不溢出。

## 数学思路

对任意 \(d\mid p-1\)，记 \(t_d=T\bmod d\)。真因数必须满足

\[
\left((-3)\,2^{-t_d}\right)^{(p-1)/d}\equiv1\pmod p.
\]

当 \(p\) 为素数且检查了 `p-1` 的每个完整素数幂分量
\(d_i=q_i^{e_i}\) 后，这些投影也是充分的：误差元素的阶同时整除所有
\((p-1)/d_i\)，而这些数的最大公因数是 1。

候选生成还利用两个严格必要条件：

- 所有目标素数都有规范表示 \(4p=L^2+27M^2\)；
- 三次与四次互反律把 \((L,M)\) 限制在六个剩余类中，随后程序仍会执行
  完整的 2-primary 投影。

任意模数下的稳定塔通过奇数部分的 Carmichael 链递归计算，再与最终为零
的 2-primary 部分做 CRT 合并。完整推导见
[数学原理与完整性证明](docs/MATHEMATICS.zh-CN.md)，问题来源见
[MathOverflow 原问题](https://mathoverflow.net/questions/479419/is-2-uparrow-uparrow-infty-3-divisible-by-a-prime-number)。

## 零漏检流水线

```text
连续 p 数值窗口
  -> 4p=L^2+27M^2 cubic/quartic 二次型枚举
  -> 小 form wheel
  -> 完整 2-primary 投影
  -> 完整 3-primary 投影
  -> 5 <= q <= 10000 的完整 q-primary 投影
  -> 零漏 GPU rough-divisor 过滤
  -> GPU 有界 easy Carmichael-chain 证书
  -> CPU 完全分解剩余 cofactor
  -> 确定性 64 位素性测试
  -> 因数持久化及 checkpoint 提交
```

rough/easy-chain 只有在精确 divisor projection 已经完成且失败时才 reject。
概率素性路由、Pollard--Rho 失败、深度/容量上限和其他不确定状态全部回退
CPU。容量超限只会把连续 `M` 行拆成更小 leaf，不会跳过任何一行。

## 环境要求

CUDA 搜索需要：

- 64 位 Linux 或 Windows；
- 支持 C++20 的编译器；
- CMake 3.22 或更高；
- 支持目标 GPU 的 CUDA toolkit；
- RTX 5090 / Blackwell（`sm_120`）建议使用 CUDA 13。

Python 验证需要 Python 3.10+；独立 exact oracle 还需要 SymPy。

## 编译

CMake 3.24 或更高版本默认使用本机 GPU architecture：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

使用旧 CMake 或进行可复现的交叉构建时，应显式指定 architecture：

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAST2POWER_CUDA_ARCHITECTURES=120
cmake --build build -j24
```

Windows + Visual Studio：

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DFAST2POWER_CUDA_ARCHITECTURES=120
cmake --build build --config Release
```

单配置 Linux 的生产程序是 `build/cubic_form_bench`；Visual Studio 下是
`build/Release/cubic_form_bench.exe`。

### 只构建 CPU 验证器

没有 CUDA 的机器也可以构建并运行正式 CPU validators：

```bash
python3 -m pip install -r requirements-validation.txt
cmake -S . -B build-cpu \
  -DFAST2POWER_BUILD_CUDA_SEARCH=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

使用 Visual Studio generator 时，构建命令需加 `--config Release`，
`ctest` 命令需加 `-C Release`。

## 正确性验证

标准验证门槛：

```bash
./build/check_tower_cache 1000000
python3 tools/validate_cubic_forms.py \
  --limit 5000000 \
  --high-k-limit 200000000
python3 tools/independent_exact_oracle.py \
  --probe build/independent_exact_probe
```

Visual Studio 请使用 `build/Release/` 下的可执行文件。

在新二进制上长跑前，还应在短区间比较 direct 与 rough 两条 exact 路径：

```bash
./build/cubic_form_bench \
  --start 1099511627776 \
  --end   1099512627776 \
  --exact \
  --exact-backend compare \
  --q-limit 10000 \
  --tower-cache 1000000 \
  --cpu-threads 8
```

审计快照已经覆盖：

- 100 万以内 cached/uncached tower residue：0 mismatch；
- 49,495 个独立重算的边界素数：投影 0 差异；
- 1,552 个最终 survivor：CPU exact 与任意精度 oracle 完全相同；
- 低端和接近 \(10^{16}\) 的 direct/rough exact comparison：PASS；
- 强制递归 capacity split：无 missing 或 duplicate。

详见[完整正确性审计](docs/CORRECTNESS_AUDIT.zh-CN.md)。

## 生产长跑

附带脚本按数值递增顺序穷举：

```text
[1,100,000,000,000, 10,000,000,000,000,000)
```

它使用 10G 数值窗口，是针对 RTX 5090、24 个 CPU 线程服务器调好的 preset：

```bash
chmod +x run_1p1e12_to_1e16.sh
./run_1p1e12_to_1e16.sh --dry-run
./run_1p1e12_to_1e16.sh
```

SSH 断开后继续运行：

```bash
nohup ./run_1p1e12_to_1e16.sh >/dev/null 2>&1 &
tail -f search-1p1e12-to-1e16.log
```

脚本会：

- 将任务绑定到 CPU `0-23`；
- 同时把进度显示在终端并追加到固定日志；
- 大约每 10 秒持久化 checkpoint；
- 大约每 30 秒显示一行进度；
- 用 `flock` 阻止两个实例同时写入；
- 找到因数后追加到 `factors.txt` 并同步落盘，然后由于
  `--stop-on-factor` 成功退出。

用完全相同的命令重启，会从第一个未提交的 `(p-window,M-row)` 游标恢复。
Linux 生产路径先持久化因数，再用文件同步和原子替换提交 checkpoint。

## 性能与内存

RTX 5090 服务器上的连续窗口实测：

| 区间位置 | 吞吐 |
|---|---:|
| `1e13` | 26.618 Ginterval/s |
| `1e14` | 27.145 Ginterval/s |
| `1e15` | 24.646 Ginterval/s |
| `9.99e15` | 22.819 Ginterval/s |

归档的 67 小时生产长跑把对外里程碑推进到 \(6\times10^{15}\)，其 durable
连续数值前缀的平均吞吐为 24.9703 Ginterval/s。

预计 `[1.1e12,1e16)` 墙钟时间约为 4.9--5.2 天，不包括停机和热降频。

生产候选分布下，host RSS 与 GPU 显存合计观测峰值约为 4.65 GiB。内存
会复用，不会随已经完成的窗口数无限增长。但 4.65 GiB 不是硬上限：
异常大的 survivor batch 可能分配更多内存，代码也没有专门的 70 GB
guard。

详细数据见 [BENCHMARKS.md](BENCHMARKS.md)。

## 目录结构

```text
src/                         正式 CUDA/CPU 实现
include/                     公共接口及 FJ64 表
tools/check_tower_cache.cpp  tower cache 回归测试
tools/validate_cubic_forms.py
                              独立 form/character 验证器
tools/independent_exact_*    任意精度 oracle 与 C++ 适配器
docs/                        中文数学、运维和审计文档
runs/                        经整理的原始运行证据与清单
run_1p1e12_to_1e16.sh        已调优的可恢复生产 preset
```

实验 benchmark、旧 linear-wheel 搜索器、编译产物、实时或未经整理的运行
状态、参考仓库和服务器凭据均未放入本发布目录。经整理的日志与 checkpoint
保存在 `runs/` 下，并附有保持原始字节的哈希。

## 详细文档

- [数学原理与完整性证明](docs/MATHEMATICS.zh-CN.md)
- [流水线与代码地图](docs/PIPELINE_AND_CODE.zh-CN.md)
- [编译、运行与长跑运维](docs/BUILD_RUN_OPERATIONS.zh-CN.md)
- [RTX 5090 测速与调参](docs/BENCHMARKS_TUNING.zh-CN.md)
- [正确性审计](docs/CORRECTNESS_AUDIT.zh-CN.md)
- [英文测速记录](BENCHMARKS.md)
- [穷举到 \(6\times10^{15}\) 的运行归档](runs/2026-07-27--2026-07-30-rtx5090/README.md)

## 第三方代码与许可证

`include/fast2power/internal/fj64.inc` 包含从 Adam P. Goucher 的 MIT 许可
CPADS 实现复制的 Forišek--Jančina 哈希 Miller--Rabin base table。详见
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

本项目原创代码采用 [MIT License](LICENSE)。第三方材料仍分别适用
`THIRD_PARTY_NOTICES.md` 中标明的声明与许可证。
