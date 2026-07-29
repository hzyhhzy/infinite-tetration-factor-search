# 数学原理与完整性证明

## 1. 搜索对象

令

\[
T_1=2,\qquad T_{h+1}=2^{T_h}.
\]

对每个正整数模数 \(m\)，序列 \(T_h\bmod m\) 最终稳定。把这个稳定剩余类
记为

\[
T\bmod m=(2\uparrow\uparrow\infty)\bmod m.
\]

本项目寻找素数 \(p\) 使

\[
T\equiv-3\pmod p,
\]

即 \(p\mid T+3\)。由于指数塔的稳定关系，

\[
T\bmod p=2^{\,T\bmod(p-1)}\bmod p
\]

对奇素数 \(p\) 成立。

## 2. 怎样严格计算 `tower_mod(m)`

写

\[
m=2^a u,\qquad u\ \text{为奇数}.
\]

足够高的二进制指数塔含有任意高次的因子 2，所以

\[
T\equiv0\pmod {2^a}.
\]

在奇数模数 \(u\) 上，2 可逆，故可用 Carmichael 函数降幂：

\[
T\bmod u
 =2^{\,T\bmod\lambda(u)}\bmod u.
\]

因为 \(u>1\) 时 \(\lambda(u)<u\)，递归会终止。最后用中国剩余定理把
`mod u` 的结果和 `mod 2^a` 的零合并。代码中的逐位提升

```cpp
for (int bit = 0; bit < power_of_two; ++bit) {
    result += odd * (result & (u64(1) << bit));
}
```

逐位清除低 \(a\) 个二进制位，同时保持 `result mod odd` 不变，因此正是
所需的 CRT 提升。

`initialize_tower_cache()` 对小奇数模数使用 \(\varphi(u)\) 而不是
\(\lambda(u)\)。这仍然严格成立，因为 \(\lambda(u)\mid\varphi(u)\)，而且
`phi_odd < u`，所以按奇数从小到大构造缓存时依赖项已经完成。

对奇素数幂，

\[
\lambda(q^e)=q^{e-1}(q-1),
\]

代码在 CPU 和 GPU easy-chain 中使用的就是这个式子。

## 3. 除数投影引理

设 \(p\) 是奇素数，\(n=p-1\)，目标剩余类 \(x=-3\)。对任意 \(d\mid n\)，
令

\[
t_d=T\bmod d.
\]

若 \(x=2^T\pmod p\)，则 \(T-t_d\) 是 \(d\) 的倍数，因此

\[
\boxed{
  \left(x\,2^{-t_d}\right)^{n/d}\equiv1\pmod p
}
\tag{1}
\]

是严格必要条件。所有 GPU 投影都只是式 (1) 对某个已知除数 \(d\) 的实现；
所以完整算出式 (1) 为假时，可以零风险剔除候选。

这个判定在取全体完整素数幂分量后也是充分的。设

\[
n=\prod_i q_i^{e_i},\qquad d_i=q_i^{e_i},
\]

并令 \(Z=x\,2^{-T}\pmod p\)。若每个 \(d_i\) 的投影都通过，则

\[
\operatorname{ord}_p(Z)\mid\frac{n}{d_i}
\quad\text{对所有 }i.
\]

而

\[
\gcd_i\left(\frac{n}{d_i}\right)=1,
\]

所以 \(\operatorname{ord}_p(Z)=1\)，即 \(Z=1\)，从而
\(x=2^T\pmod p\)。因此：

> 对素数 \(p\)，覆盖 \(p-1\) 的所有完整素数幂分量后，投影的交集与
> 原始指数塔同余完全等价。

程序最后还执行确定性的 64 位素性测试，所以通过全部阶段的输出才会被称为
因数。

## 4. 2-primary 与 3-primary 的特殊结构

写

\[
p-1=2^k r,\qquad r\ \text{为奇数}.
\]

因为 \(T\equiv0\pmod {2^k}\)，式 (1) 对 \(d=2^k\) 化为

\[
(-3)^r\equiv1\pmod p.
\tag{2}
\]

这正是代码中的 `adam_two_primary_projection()`，也是 MathOverflow
评论中 Adam P. Goucher 提出的筛法。它同时表示 \(-3\) 必须是平方、
四次方、八次方，直到 \(2^k\) 次幂剩余。

特别地，\(-3\) 必须是平方。对 \(p>3\)，二次互反给出

\[
\left(\frac{-3}{p}\right)=1
\iff p\equiv1\pmod3.
\]

所以所有可能的目标素数都满足 \(p\equiv1\pmod6\)。

另一方面

\[
T\equiv1\pmod3.
\]

因此若 \(2^T=-3\pmod p\)，则

\[
-\frac32=2^{T-1}
\]

必须是立方剩余。因为 \(12/(-3/2)=-8=(-2)^3\)，这等价于

\[
12^{(p-1)/3}\equiv1\pmod p.
\tag{3}
\]

式 (3) 是二次型枚举的 cubic 条件。后续 GPU 还会对
\(3^{v_3(p-1)}\) 做完整投影；当 \(v_3(p-1)=1\) 时，它已经被 cubic
条件覆盖。

## 5. 为什么枚举 \(4p=L^2+27M^2\)

每个 \(p\equiv1\pmod3\) 的素数都有唯一的规范表示

\[
4p=L^2+27M^2,\qquad L\equiv1\pmod3,
\tag{4}
\]

其中改变 \(M\) 的正负不产生新素数。程序枚举 \(A=|L|>0\) 和 \(M>0\)，
再根据 \(A\bmod3\) 恢复满足 \(L\equiv1\pmod3\) 的符号。

由 Eisenstein 整数中的三次互反律及其补充律，式 (3) 等价于规范有符号
\((L,M)\) 落入以下六个模 12 类：

\[
(7,1),(7,11),(1,5),(1,7),(4,6),(10,0)\pmod{12}.
\tag{5}
\]

`positive_a_residues()` 正好把式 (5) 的两个 \(L\) 符号转换成每个
`M mod 12` 对应的两个正 \(A\) 流。因此它不是启发式抽样，而是式 (3)
的完整参数化。

经典 cubic/quartic residuacity 的相关原始参考可见 Emma Lehmer 的
[*Criteria for cubic and quartic
residuacity*](https://www.cambridge.org/core/services/aop-cambridge-core/content/view/EB9037DB2ABA2614CF2AEAA411EF11DA/S0025579300001303a.pdf/div-class-title-criteria-for-cubic-and-quartic-residuacity-div.pdf)。

## 6. 模 24 的 quartic 表

当 \(k=v_2(p-1)\ge2\) 时，\(T\equiv0\pmod4\)，所以 \(-3\) 必须是四次
幂剩余。程序已处在 cubic 流中，因此 `quartic_form_keep()` 使用的是
“cubic 且 quartic”的联合表：

\[
(L,M)\equiv
(1,5),(1,19),(10,12),(13,7),(13,17),(22,0)
\pmod{24}.
\tag{6}
\]

这个表也可直接由二次互反推出。由式 (4)，

\[
\left(\frac{L}{3M}\right)^2\equiv-3\pmod p.
\]

当 \(p\equiv1\pmod4\) 时，\(-3\) 是四次幂当且仅当
\(L/(3M)\) 是平方。若 \(L,M\) 为奇数，二次互反把该 Legendre 符号
化为 \((3/L)\)，得到式 (6) 中四个奇类。若二者为偶数，写
\(L=2l,M=2m\)，同样化简并保留 2-adic 因子，得到
\((10,12)\) 和 \((22,0)\)。原 cubic 类 \((4,6)\) 在这里恒有
\(p\equiv3\pmod4\)，不会进入 \(k\ge2\) 分支。

对 \(k>2\)，模 24 表只完成必要的四次幂筛选；随后式 (2) 仍会一次完成
全部 \(2^k\)-primary 条件。

## 7. 数值区间为什么完整

对半开区间 \([P_0,P_1)\)，程序取

\[
1\le M\le
\left\lfloor\sqrt{\frac{4P_1-2}{27}}\right\rfloor
\]

并在每个 \(M\) 行中取

\[
\left\lceil
\sqrt{\max(1,4P_0-27M^2)}
\right\rceil
\le A\le
\left\lfloor
\sqrt{4P_1-1-27M^2}
\right\rfloor.
\]

外层 \(M\) 上界是一个安全的整数包络，极端情况下只会多出一个随后被
判空的行；内层端点中的 `-1` 利用分子必为 4 的倍数，严格保证
\(p<P_1\)，下界保证 \(p\ge P_0\)。在式 (5)
允许的每个剩余类中以步长 12 遍历 \(A\)，恰好覆盖所有可能的规范表示。

`M=0` 会使 \(4p=A^2\)，对搜索范围内的素数不可能；`A=0` 同样只会给出
退化合数，所以从 1 开始不会漏掉素数。

容量超限时只把一个连续 \(M\) 行区间二分成左右两半，再分别完整执行；
这改变批次大小但不改变数学集合。

## 8. wheel 为什么安全

二次型流使用

```text
7 * 13 * 19 * 31 = 53,599
```

的小 wheel，剔除能被这些素数整除的候选。若候选本身是素数，只有
`p` 等于 wheel 素数时才会被误剔除。程序强制

```text
start >= 2^40
```

所以生产范围远大于这些数，wheel 在允许范围内不会漏掉目标素数。

## 9. “zero-loss exact”的准确含义

完整生产路径覆盖：

1. \(2^{v_2(p-1)}\)；
2. 完整 \(3^{v_3(p-1)}\)；
3. 完整的 \(q^{v_q(p-1)}\)，先对 \(5\le q\le43\)，再对
   \(47\le q\le10000\)；
4. CPU 完全分解剩余 cofactor，并覆盖其中每个完整素数幂；
5. 确定性验证 \(p\) 为素数。

因此对 `[start,end)` 内的每个素数，结果只有两种：

- 某个严格必要投影失败，已证明它不是目标因数；
- 所有分量通过，等价于原始指数塔同余，再由素性测试确认。

`rough` 和 `easy-chain` 只是把第 4 步中容易证明的失败提前到 GPU。它们
遇到任何不确定状态都会回退，不能改变上述集合。
