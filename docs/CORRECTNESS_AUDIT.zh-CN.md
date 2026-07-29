# 2026-07-27 数学与实现正确性审计

## 1. 结论

本轮复核**没有发现需要停止当前长跑的严重问题**。生产命令

```text
cubic_form_bench --exact --exact-backend rough
```

在允许的 `[start,end)` 范围内是零主动漏检路径：

- 每个 GPU reject 都带有一个已经完整算出的必要条件失败证书；
- 分解失败、深度/容量不足、概率素性路由不确定等状态全部回退 CPU；
- CPU 对剩余 `p-1` cofactor 完全分解并覆盖所有完整素数幂分量；
- 对素数候选，所有分量投影的交集与原同余
  \(2^T\equiv-3\pmod p\) 等价；
- checkpoint 只跨过已经完成 CPU exact 验证的数据。

因此审计时没有停止当时正在运行的搜索。该生产长跑后来由用户于
2026-07-30 主动停止；日志和 checkpoint 已归档到
[`runs/2026-07-27--2026-07-30-rtx5090`](../runs/2026-07-27--2026-07-30-rtx5090/README.md)。

## 2. 审计的源码快照

核心文件 SHA-256：

```text
src/cubic_form_bench.cu
B94F58C0474137E5429040D0C11410D9791E02B10F77B26C0A87DC519A6DF8FB

src/number_theory.cpp
9721D513977784C45F31022A77F7F68D2F59C1116858A2A9C5D7D1C4DD069B19

src/cuda_rough_filter.cu
284181B968D9C949B9E6F4425C12270CCF0DD09BF8DD2FAF65D44C4A3F371B00

src/cuda_easy_chain.cu
47B6D12A0F23DDD106D4248775BC8F9EA59270BB4549A0F19BA8F5ADC791DA04

run_1p1e12_to_1e16.sh
C4428C30F479C9B181DA8BB1362BAD16F892A830241EF0820E0669B8D576248E
```

以后修改核心文件后，本报告的结论不能自动继承；至少应重跑第 7 节的
门槛并记录新的 commit/hash。

## 3. 数学审计清单

### 稳定塔

- 对每个固定模数，有限塔剩余最终稳定；
- 对 \(m=2^a u\)、`u` 奇，2-primary 部分最终为 0；
- 奇数部分用 \(\lambda(u)\) 递归，cache 用 \(\varphi(u)\) 仍精确；
- CRT 逐位 lift 保持奇数剩余且清除要求的低位；
- 递归模数严格下降，不存在数学上的无限递归。

### projection 充分性

对 `p-1` 的每个完整素数幂 \(d_i=q_i^{e_i}\) 检查

\[
\left((-3)2^{-T\bmod d_i}\right)^{(p-1)/d_i}=1.
\]

若全部通过，误差元素的阶同时整除所有 \((p-1)/d_i\)，而这些数的最大
公因数是 1，所以误差元素为 1。该论证要求 `p` 为素数；生产路径最后
执行确定性 64 位素性测试。

### cubic/quartic form

- 目标符号是 \(T+3\)，即 \(T\equiv-3\pmod p\)；
- 由 2-primary 得 \(p\equiv1\pmod3\)；
- 由 \(T\bmod3=1\) 得 12 必须是 cubic residue；
- `positive_a_residues()` 精确覆盖六个有符号模 12 类；
- `quartic_form_keep()` 是在 cubic 前置条件下的联合模 24 表；
- 对 `v2(p-1)>2`，完整 Adam 2-primary 投影仍在表筛之后执行。

### 边界

- 外层 `M` 上界是安全包络，内层 `A` 上下界严格对应半开
  `[start,end)`；至多多访问空行，不会多输出或漏输出候选；
- device/host 的浮点平方根估计都用整数除法循环校正；
- `M=0`、`A=0` 不可能给出允许范围内的目标素数；
- wheel 只可能误删等于 7、13、19、31 的素数，而程序强制
  `start>=2^40`；
- 程序强制 `end<2^62`，使 `4p`、`A^2`、`27M^2` 等 64 位运算安全。

## 4. CUDA 数据流审计

- count kernel 与 generate kernel 使用同一个 `FormSequence/FormStream`
  和相同 filter；
- CUB exclusive scan 给每个 `M` 行不重叠输出段；
- warp ballot compaction 的 lane-0 offset 是每个 32 行组的正确基址；
- capacity overflow 只把连续 `M` 行区间二分，没有丢行、重叠或跳跃；
- fixed component 与 runtime tail 均使用完整 `q^e`，不是只检查 `q`；
- cofactor strip 只剥离已经由前端证明过的分量；
- rough 只有在真实 divisor 的精确 projection 失败时 reject；
- easy-chain 只有在完整素性/分解/Carmichael 链/投影证书完成时 reject；
- 所有 bounded 操作的失败状态都是 fallback，而不是 reject。

## 5. CPU、素性与分解审计

- CPU worker pool 动态领取 chunk，没有候选被“无人领取”；
- 剩余 cofactor 经试除、确定性 64 位素性测试和 Pollard--Rho 完全分解；
- 重复素因子最后按完整 \(q^e\) 补做 projection；
- Forišek--Jančina 哈希 Miller--Rabin 表的前提是
  \(\gcd(n,210)=1\)，调用前已筛掉 2、3、5、7（实际还筛到 37）；
- CPADS 中额外筛到 53 只是性能选择，不是该素性定理的正确性前提；
- 最终因数集合在批次内排序去重，重复 form 表示不会产生错误。

Forišek--Jančina 的机器字素性算法原文见
[*Fast Primality Testing for Integers That Fit into a Machine
Word*](https://ceur-ws.org/Vol-1326/020-Forisek.pdf)。

## 6. checkpoint 与故障一致性

- GPU 可以领先准备下一个 leaf，但 durable cursor 不会越过 in-flight
  CPU batch；
- Linux 生产路径中 factor 先写 `factors.txt` 并 fsync，再推进
  checkpoint；
- Linux checkpoint 先写临时文件、fsync、原子 rename，再同步父目录；
  Windows 使用 `MoveFileEx(...,MOVEFILE_WRITE_THROUGH)`，父目录 sync
  分支是 no-op；
- checkpoint 包含范围、p-window、q-limit、projection 数、backend、
  cache/capacity 等影响结果的配置，恢复不匹配会报错；
- 进程在任意非提交点崩溃最多造成重算，不会造成静默跳过。

## 7. 已通过的独立验证

| 验证 | 结果 |
|---|---|
| `check_tower_cache 1000000` cached/uncached 对拍 | 0 mismatch |
| 独立 form validator 到 `2,000,000` | representation/cubic/quartic/generator 全部 0 failure |
| 扩大 form validator 到 `5,000,000` | 174,190 个 split primes，全部 0 mismatch |
| 专查 `v2(p-1)>=10` 到 `200,000,000` | 4 个目标样本，0 failure |
| `[2^40,2^40+10^6)` direct vs rough exact（旧 `q<=2000` gate） | generated/Adam/q2000 = 19,797 / 4,026 / 688，factor sets 相同 |
| `[10^16-10^6,10^16)` GPU vs 独立逐整数 CPU projection | 最终 398 个候选完全相同 |
| `[10^16-10^8,10^16)` direct vs rough exact | direct 40,704、rough CPU 252，factor sets 相同 |
| 高端长度 10G easy-chain reject validator | 1,913,609 个拒绝，unsafe=0、duplicate=0、accounting exact |
| 正常恢复、损坏/配置不匹配 checkpoint | 正常恢复；坏文件和不匹配配置拒绝 |
| capacity 递归 split 与中途终止恢复 | 无 missing/duplicate，恢复从 durable cursor 开始 |

最后一轮还使用了不调用生产判定代码的 Python/SymPy 任意精度 oracle：

- 在三个边界区间逐素数比较 49,495 个 \(p\equiv1\pmod6\)，base、
  3-primary 和 `q<=10000` 投影逐值 0 差异；
- 1,552 个最终 survivor 的 tower residue、classic exact 和 incremental
  exact 与独立原始同余判定全部相同；
- `[2^40,2^40+10^6)` 的生产 `Adam/q10000=4026/577`，独立值相同；
- 实际 10G 窗口边界 `1.11e12` 附近的 1M 区间为 `3935/577`，左右两个
  半区分别为 `1962/302` 和 `1973/275`，严格可加；
- `[10^16-10^6,10^16)` 为 `3013/398`，与独立值相同；
- 2,069 个结构化塔模数（最大约 \(9.904\times10^{15}\)）和 5,037 个
  素性边界/随机/伪素数样本均 0 差异；
- 把 1M 低端区间的 capacity 强制降到 1000，触发 28 个 exact leaves，
  计数和 direct/rough 结果仍相同；
- 半开边界 `[p-1,p)`、`[p,p+1)`、`[p+1,p+2)` 分别产生 0、1、0 个
  指定边界候选；高 `A` 与最大 `M` 两类平方根边界均通过。

为此保留了
[`tools/independent_exact_probe.cpp`](../tools/independent_exact_probe.cpp)
作为生产 CPU 函数的窄命令行适配器；真正的预期值由 Python 任意精度
oracle 生成，而不是由该适配器自我比较。它是
`independent_exact_probe` 这个正式验证 target，不属于生产搜索器。

默认可复现 smoke：

```bash
python3 -m pip install sympy
python3 tools/independent_exact_oracle.py
```

它默认检查 `[2^40,2^40+10000)`，实测
`primes/split/base/q10000/exact=372/189/61/6/0`，并验证 3,128 个 form
表示以及模数 1..64 的实际有限高度塔，结果为 `RESULT: PASS`。

复现 1M 低端审计及逐值 C++ 对拍：

```bash
cmake --build build --config Release \
  --target independent_exact_probe -j24
python3 tools/independent_exact_oracle.py \
  --start 1099511627776 \
  --span 1000000 \
  --q-limit 10000 \
  --probe build/independent_exact_probe
```

Visual Studio 多配置构建把最后一个路径改成
`build/Release/independent_exact_probe.exe`。三个历史边界样本的总计
49,495 个 split primes 和 1,552 个 survivor，可分别用：

```bash
python3 tools/independent_exact_oracle.py \
  --start 1099511627776 --span 1000000 --q-limit 10000
python3 tools/independent_exact_oracle.py \
  --start 1109999500000 --span 1000000 --q-limit 10000
python3 tools/independent_exact_oracle.py \
  --start 9999999999000000 --span 1000000 --q-limit 10000
```

form 表的大范围独立验证仍使用：

```bash
python3 tools/validate_cubic_forms.py \
  --limit 5000000 --high-k-limit 200000000
```

## 8. 非阻断问题

这些问题不影响当前生产配置，但在公开 API 前值得处理：

1. `is_exact_factor*` 的名字没有表达其调用契约。它要求调用者已经完成
   前端 2-primary 和声明为 covered 的投影，并传入相应剥离后的
   cofactor。生产路径满足契约；孤立调用这个内部函数则不能自动推断
   “全局 exact”。建议改名或引入 coverage certificate 类型。
2. rough kernel 的 block 数计算先把候选数转成 `int`。只有手动把
   `value-capacity` 设到超过 `INT_MAX` 才可能 launch 失败；生产 128M
   不受影响，而且失败会报 CUDA error，不会静默漏检。
3. 一处旧注释称 3 仍留在 cofactor；当前 cubic/3-primary 前端已经完整
   覆盖并剥离 3。实现正确，应只修注释。
4. form wheel 依赖 CLI 的 `start>=2^40` 前置检查；若以后把 generator
   抽成独立库用于小区间，应显式处理 wheel primes。

## 9. 审计边界

本报告证明的是“实现与所述数学判据一致，并通过有针对性的交叉验证”，
不是形式化验证。它不能排除 GPU、ECC、编译器、文件系统或服务器硬件的
任意故障。若结果需要达到可发表级别，建议：

- 保存源 commit、编译器/CUDA/CMake 版本和二进制 hash；
- 在第二台机器上对最终 survivor/factor 记录独立复算；
- 对每个已完成大区间保留 checkpoint、日志 hash 和运行配置；
- 发布前重新跑 direct/rough compare 及 form/tower validators。

截至审计快照，长跑尚未找到因数；后续运行把对外取整的搜索前沿推进到
\(6\times10^{15}\)，仍未发现因数。该表述只是带日期的有限计算状态，
不是全局数学结论；原始证据见
[`runs/2026-07-27--2026-07-30-rtx5090`](../runs/2026-07-27--2026-07-30-rtx5090/README.md)。
