# 流水线与代码地图

## 1. 生产流水线

生产入口是 `cubic_form_bench --exact --exact-backend rough`。数据依次经过：

```text
数值 p 窗口
  -> 4p=L^2+27M^2 的 cubic/quartic 形式枚举
  -> 7*13*19*31 wheel
  -> 完整 2-primary（Adam）
  -> 完整 3-primary
  -> q=5..43 的完整 prime-power 投影
  -> q=47..10000 的动态 tail 投影
  -> 剥离已经证明过的 p-1 分量
  -> GPU rough divisor filter
  -> GPU bounded easy Carmichael chain
  -> CPU 完全分解剩余 cofactor 并完成所有投影
  -> 确定性 64 位素性测试
  -> 因数持久化
```

前五组 GPU 数学筛选处理的是“候选 `p`”；rough/easy-chain 处理的是未覆盖的
`p-1` cofactor。CPU 最终阶段只接收 GPU 没有完整证明为失败的值。

## 2. 每个阶段在做什么

### 2.1 二次型枚举

`src/cubic_form_bench.cu` 中：

- `positive_a_residues()`：生成 cubic 条件的模 12 流。
- `quartic_form_keep()`：在 `v2(p-1)>=2` 时应用联合 cubic/quartic 模 24 表。
- `FormSequence`：固定 `M` 后，以 `A += 12` 递增，同时增量更新
  `p=(A^2+27M^2)/4` 和 wheel 剩余类。
- `FormStream`：合并一个 `M` 行的两个允许 `A mod 12` 流。
- `form_count_kernel()` 与 `form_generate_kernel()`：使用完全相同的生成器，
  第一遍计数，CUB exclusive scan 后第二遍紧凑写入。

当 `generated > value_capacity` 时，`run_tile()` 严格按连续 `M` 行二分。
这只会重算父节点的计数，不会跳过行。

### 2.2 Adam 2-primary

`adam_two_primary_projection()` 计算

```text
(-3)^((p-1)/2^v2(p-1)) mod p
```

并要求结果为 1。内核使用 64 位 Montgomery REDC；固定底数 `-3` 的
left-to-right 幂运算把“平方”和“乘 -3”融合到一次约简中。

### 2.3 3-primary、固定 component 与 tail

- `run_three_primary_stage()`：只对 `9 | p-1` 的候选补完完整
  \(3^{v_3(p-1)}\)；只有一个因子 3 时 cubic 条件已经覆盖。
- `run_component_pipeline()`：处理 `5,7,...,43`。
- `run_runtime_tail_band_pipeline()`：把 `47..q-limit` 的素数每 32 个组成
  一个 band。pack 阶段记录一个候选需要哪些 component；dense 阶段只做
  必需的模幂，再把 bypass 与通过值紧凑合并。

每个 component 使用预先计算的 `tower_mod(q^e)`，检验

```text
(-3 * 2^(-tower_mod(q^e)))^((p-1)/q^e) == 1 mod p
```

并处理 `p-1` 中完整的 `q^e`，不是只处理一个因子 `q`。

### 2.4 GPU rough filter

`src/cuda_rough_filter.cu`：

- 若 cofactor 已在 tower cache 中，直接做精确除数投影。
- 否则先用 base-2 strong probable-prime 只做路由。
- 对明显为合数的 rough cofactor，尝试有界 Pollard--Brent，若找到真除数且
  该除数在 cache 中，就做精确投影。

只有“某个真实除数的精确投影已经算完且失败”才返回 reject。下列情况全部
回退：

- probable-prime 通过；
- Pollard--Rho 没找到因子；
- 找到因子但没有可用的精确 tower residue；
- 输入、容量或其他状态不确定。

### 2.5 GPU easy-chain

`src/cuda_easy_chain.cu` 对 rough filter 标成 base-2 probable-prime 的
cofactor 尝试：

1. 完成确定性 64 位素性测试；
2. 有界分解其 Carmichael 链；
3. 计算精确 `tower_mod(cofactor)`；
4. 做除数投影。

链深、因子栈和 Pollard--Rho 次数都有性能上限，但这些上限只决定是否
fallback。深度、容量或分解失败不会被当成数学失败。

即使 easy-chain 得到 `CertifiedPass`，候选仍交给 CPU，因为“这个 cofactor
分量通过”不代表其他未覆盖分量也通过。

### 2.6 CPU exact completion

`src/number_theory.cpp` 中
`matches_tower_congruence_incremental_hint()`：

- 对剩余 cofactor 做完整试除、确定性素性测试和 Pollard--Rho 分解；
- 每发现一个新素因子 `q` 就先做便宜的 `q` 投影，以便提前失败；
- 若 `q` 重复，最后补做完整 `q^e` 投影；
- 所有未被前端覆盖的分量都通过后，再由
  `is_exact_factor_incremental_hint()` 检验候选 `p` 的素性。

重要的 API 前置条件：

> 这个函数接收的是“前端已经完成若干分量投影并把它们从 cofactor 中剥离”
> 的候选。脱离生产流水线、随意传入一个已剥离 cofactor，并不能单靠函数名
> 推断它是独立 exact API。

生产调用传入固定 component 数量、`q-limit` 和由
`strip_gpu_covered_cofactor_kernel()` 生成的 cofactor，满足此前置条件。
后续公开 API 最好把它重命名，或封装成带 coverage certificate 的类型。

## 3. 并行与重叠

- GPU 的每个 thread 负责一个 `M` 行，行内串行遍历两个 `A mod 12` 流。
- 固定和 tail component 使用 warp ballot/compact，避免为 bypass 值做模幂。
- CPU 有一个持久化 worker pool，默认 24 线程、动态 chunk 8。
- 协调线程保持一个 CPU batch 在途；GPU 准备下一 leaf 时，CPU 验证上一
  leaf。
- checkpoint 只在前一个 CPU batch 完成后推进，所以异步重叠不会使游标
  越过尚未验证的数据。

## 4. 源码文件

| 文件 | 作用 |
|---|---|
| `src/cubic_form_bench.cu` | 生产 CLI、二次型枚举、全部前端投影、窗口、CPU pipeline、checkpoint、factor 持久化 |
| `src/number_theory.cpp` | Montgomery/模幂、确定性素性、Pollard--Rho、Carmichael、tower cache、CPU exact completion |
| `src/cuda_rough_filter.cu` | lossless rough divisor 预筛 |
| `src/cuda_easy_chain.cu` | GPU 有界素性、分解和 Carmichael chain certificate |
| `include/fast2power.hpp` | CPU/GPU 公共接口和数据结构 |
| `include/fast2power_easy_chain.hpp` | easy-chain 结果状态与接口 |
| `include/fast2power/internal/fj64.inc` | Forišek--Jančina 64 位哈希 Miller--Rabin base 表 |
| `tools/validate_cubic_forms.py` | 不共享 CUDA 生成逻辑的二次型/character 穷举验证器 |
| `tools/check_tower_cache.cpp` | cached/uncached tower residue 回归测试 |
| `tools/independent_exact_probe.cpp` | 独立 Python/SymPy oracle 对拍所用的窄 CPU CLI 验证适配器 |
| `tools/independent_exact_oracle.py` | 任意精度塔模、SymPy 素性/分解、原始同余与 form 的可复现独立 oracle |

## 5. CMake targets

主要 targets：

```text
cubic_form_bench       当前生产搜索器
fast2power_core        CPU 数论、塔模、素性和分解静态库
check_tower_cache      tower cache 验证
independent_exact_probe 独立 oracle 的 CPU 验证适配器
```

为了与已经审计并正在生产运行的源代码、脚本和文档保持逐字节一致，首个
发布版本继续保留历史 target 名称 `cubic_form_bench`。仓库未包含早期
linear-wheel 搜索器或实验 benchmark target。
