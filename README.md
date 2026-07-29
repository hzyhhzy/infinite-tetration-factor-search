# infinite-tetration-factor-search

> **Language / 语言: English · [简体中文](README.zh-CN.md)**

> **AI authorship and support scope:** Except for explicitly attributed
> third-party material, 100% of this project's original mathematical
> derivations and program code were produced by **ChatGPT 5.6 sol**. The
> repository author did not participate in writing or independently reviewing
> the mathematics or code and does not claim expertise in either. If you find
> a concrete error in the mathematical reasoning, algorithm, or implementation,
> please open an issue. For code walkthroughs, build or usage questions, and
> other routine details, please ask Codex or another code-capable AI to inspect
> the repository directly; the author cannot provide reliable technical
> support on those topics.

## Background and current status

The project author, **hzy**, originally asked the
[MathOverflow question](https://mathoverflow.net/questions/479419/is-2-uparrow-uparrow-infty-3-divisible-by-a-prime-number):
does any prime divide \(2\uparrow\uparrow\infty+3\)?

- On 2024-09-23, hzy reported checking every prime below
  \(3\times10^{10}\) without finding a factor.
- In the question's 2024-10-26 update, **Adam P. Goucher** was credited with
  extending the search to \(10^{13}\) using his much faster
  [CPADS implementation](https://gitlab.com/hatsya/open-source/cpads/-/blob/master/test/cpu/powermod.cpp).
- From 2026-07-27 through 2026-07-30, the zero-loss search in this repository
  covered `[1.1e12,6e15)`, deliberately overlapping the earlier result, and
  found no factor.

**Current rounded status (2026-07-30): no prime factor is known below
\(6\times10^{15}\).** The preserved checkpoint is actually slightly farther
ahead, but the public milestone is rounded down to \(6\times10^{15}\). The
[raw log, atomic checkpoint, hashes, and run manifest](runs/2026-07-27--2026-07-30-rtx5090/README.md)
are included in this repository. The run is currently stopped and can be
resumed.

### Heuristic chance beyond \(6\times10^{15}\)

Condition on the search through \(A=6\times10^{15}\) having found no factor.
The simplest random-residue heuristic assigns each prime \(p\) an independent
factor probability of approximately \(1/p\). Mertens' estimate then gives

\[
\lambda(A,B)\approx\sum_{A<p\le B}\frac1p
\approx\log\log B-\log\log A,
\qquad
P(A,B)\approx1-e^{-\lambda}
=1-\frac{\log A}{\log B}.
\]

| Search upper bound \(B\) | New cumulative interval | Chance of at least one factor |
|---:|---:|---:|
| \(10^{16}\) | \((6\times10^{15},10^{16}]\) | **1.39%** |
| \(10^{17}\) | \((6\times10^{15},10^{17}]\) | **7.19%** |
| \(10^{18}\) | \((6\times10^{15},10^{18}]\) | **12.34%** |
| \(10^{19}\) | \((6\times10^{15},10^{19}]\) | **16.96%** |

**This is a naive conditional heuristic, not a confidence bound or a
mathematical lower bound.** Unknown arithmetic correlations may change the
effective intensity from \(1/p\) to \(C/p\), giving

\[
P_C(A,B)\approx1-\left(\frac{\log A}{\log B}\right)^C,
\]

and no reliable value of \(C\) is known. The original MathOverflow discussion
also presents the \(1/p\) model only as the simplest heuristic. The current
executable requires `end < 2^62`, so the \(10^{19}\) row is a mathematical
estimate beyond this implementation's present 64-bit search range.

`infinite-tetration-factor-search` is a CUDA-accelerated, resumable exhaustive
search for primes \(p\) satisfying

\[
2\uparrow\uparrow\infty\equiv-3\pmod p,
\]

or equivalently \(p\mid(2\uparrow\uparrow\infty+3)\).

The production path is **zero-loss over the finite interval requested by the
user**: every GPU rejection is a completed necessary-condition proof, and
every uncertain factorisation or bounded GPU operation falls back to exact CPU
completion. This repository does not claim that no factor exists globally.

## Scope

Let

\[
T_1=2,\qquad T_{h+1}=2^{T_h}.
\]

For every fixed modulus \(m\), \(T_h\bmod m\) eventually stabilises. We write
that compatible residue as \(T=2\uparrow\uparrow\infty\pmod m\). The search
tests prime candidates in a half-open interval `[start,end)` and reports a
factor only after verifying

\[
2^{\,T\bmod(p-1)}\equiv-3\pmod p.
\]

The command-line program enforces

```text
2^40 <= start < end < 2^62
```

so its 64-bit form and interval arithmetic remain in range.

## Mathematical idea

For a divisor \(d\mid p-1\), put \(t_d=T\bmod d\). A genuine factor must pass

\[
\left((-3)\,2^{-t_d}\right)^{(p-1)/d}\equiv1\pmod p.
\]

Checking every full prime-power component \(d_i=q_i^{e_i}\) of \(p-1\) is
also sufficient for prime \(p\): the error element has order dividing every
\((p-1)/d_i\), whose gcd is 1.

The candidate generator uses two additional exact necessary conditions:

- every target prime has a canonical representation
  \(4p=L^2+27M^2\);
- cubic and quartic reciprocity restrict \((L,M)\) to six residue classes,
  after which the full \(2\)-primary projection is still checked.

The stable tower modulo an arbitrary integer is calculated recursively through
the odd Carmichael chain and combined with its eventually-zero 2-primary part
by CRT. See
[the detailed mathematical proof](docs/MATHEMATICS.zh-CN.md) and the
[original MathOverflow question](https://mathoverflow.net/questions/479419/is-2-uparrow-uparrow-infty-3-divisible-by-a-prime-number).

## Zero-loss pipeline

```text
consecutive p window
  -> 4p = L^2 + 27M^2 cubic/quartic form enumeration
  -> small form wheel
  -> full 2-primary projection
  -> full 3-primary projection
  -> full q-primary projections for 5 <= q <= 10000
  -> lossless GPU rough-divisor filter
  -> bounded GPU easy Carmichael-chain certificates
  -> complete CPU factorisation of the remaining cofactor
  -> deterministic 64-bit primality test
  -> durable factor output and checkpoint commit
```

The rough and easy-chain stages reject only when an exact divisor projection
has been completed and failed. Probable-prime routes, Pollard--Rho failures,
depth/capacity limits, and all other uncertain states are returned to the CPU.
Capacity overflow divides a consecutive range of \(M\) rows into smaller
leaves; it never drops a row.

## Requirements

For the CUDA search:

- a 64-bit Linux or Windows host;
- a C++20 compiler;
- CMake 3.22 or newer;
- a CUDA toolkit supporting the target GPU;
- CUDA 13 is recommended for an RTX 5090 / Blackwell (`sm_120`).

Python validation uses Python 3.10+; the independent exact oracle additionally
uses SymPy.

## Build

On CMake 3.24 or newer, the GPU architecture defaults to `native`:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

With older CMake, or for a reproducible cross-build, specify it explicitly:

```bash
cmake -S . -B build \
  -DCMAKE_BUILD_TYPE=Release \
  -DFAST2POWER_CUDA_ARCHITECTURES=120
cmake --build build -j24
```

Windows with Visual Studio:

```powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 `
  -DFAST2POWER_CUDA_ARCHITECTURES=120
cmake --build build --config Release
```

The production executable is `build/cubic_form_bench` on a single-config
Linux build and `build/Release/cubic_form_bench.exe` with Visual Studio.

### CPU-only validation build

A machine without CUDA can build and run the standard CPU validators:

```bash
python3 -m pip install -r requirements-validation.txt
cmake -S . -B build-cpu \
  -DFAST2POWER_BUILD_CUDA_SEARCH=OFF \
  -DCMAKE_BUILD_TYPE=Release
cmake --build build-cpu -j
ctest --test-dir build-cpu --output-on-failure
```

With a Visual Studio generator, append `--config Release` to the build command
and `-C Release` to the `ctest` command.

## Validation

The normal correctness gate is:

```bash
./build/check_tower_cache 1000000
python3 tools/validate_cubic_forms.py \
  --limit 5000000 \
  --high-k-limit 200000000
python3 tools/independent_exact_oracle.py \
  --probe build/independent_exact_probe
```

For Visual Studio, use the executables under `build/Release/`.

Before a long run on a new binary, also compare both exact backends on a short
interval:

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

The audit snapshot includes:

- cached versus uncached tower residues: 0 mismatches below 1,000,000;
- 49,495 independently recomputed boundary primes: 0 projection mismatches;
- 1,552 final survivors: exact CPU and arbitrary-precision oracle agree;
- low and near-\(10^{16}\) direct-versus-rough exact comparisons: pass;
- forced recursive capacity splitting: no missing or duplicate candidates.

See [the complete audit](docs/CORRECTNESS_AUDIT.zh-CN.md).

## Production run

The included script exhausts

```text
[1,100,000,000,000, 10,000,000,000,000,000)
```

in increasing 10-billion-wide numeric windows. It is a tuned preset for an
RTX 5090 server with 24 CPU threads:

```bash
chmod +x run_1p1e12_to_1e16.sh
./run_1p1e12_to_1e16.sh --dry-run
./run_1p1e12_to_1e16.sh
```

For a detached SSH session:

```bash
nohup ./run_1p1e12_to_1e16.sh >/dev/null 2>&1 &
tail -f search-1p1e12-to-1e16.log
```

The script:

- binds work to CPUs `0-23`;
- shows progress in the terminal and appends it to the fixed log;
- commits a durable checkpoint approximately every 10 seconds;
- prints progress approximately every 30 seconds;
- uses `flock` to prevent two writers;
- appends a discovered factor to `factors.txt`, syncs it, and exits because
  `--stop-on-factor` is enabled.

Running the identical command again resumes at the first uncommitted
`(p-window,M-row)` cursor. Linux production commits factor data before the
checkpoint and uses file sync plus atomic replacement.

## Performance and memory

On the tuned RTX 5090 server, consecutive-window measurements were:

| Interval location | Throughput |
|---|---:|
| `1e13` | 26.618 Ginterval/s |
| `1e14` | 27.145 Ginterval/s |
| `1e15` | 24.646 Ginterval/s |
| `9.99e15` | 22.819 Ginterval/s |

The archived 67-hour production run through the rounded \(6\times10^{15}\)
milestone averaged 24.9703 Ginterval/s over its durable numeric prefix.

The estimated wall time for `[1.1e12,1e16)` is approximately 4.9--5.2 days,
excluding downtime and throttling.

The production candidate distribution used about 4.65 GiB of host RSS plus
GPU memory at its observed peak. Memory is reused and does not grow with the
number of completed windows. This is an observation, not a hard 4.65 GiB
limit: exceptionally large survivor batches may allocate more, and there is
no explicit 70 GB guard.

Full measurements and tuning notes are in [BENCHMARKS.md](BENCHMARKS.md).

## Repository layout

```text
src/                         production CUDA/CPU implementation
include/                     shared interfaces and FJ64 table
tools/check_tower_cache.cpp  cached/uncached tower regression
tools/validate_cubic_forms.py
                              independent form and character validator
tools/independent_exact_*    arbitrary-precision oracle and C++ adapter
docs/                        detailed Chinese theory/operations/audit
runs/                        curated raw run evidence and manifests
run_1p1e12_to_1e16.sh        tuned resumable production preset
```

Experimental benchmarks, the legacy linear-wheel searcher, build products,
live or unstructured run state, reference repositories, and server credentials
are intentionally absent. Curated logs and checkpoints are retained under
`runs/` with byte-stable hashes.

## Documentation

- [中文数学证明](docs/MATHEMATICS.zh-CN.md)
- [中文流水线与代码地图](docs/PIPELINE_AND_CODE.zh-CN.md)
- [中文编译、运行与长跑运维](docs/BUILD_RUN_OPERATIONS.zh-CN.md)
- [中文测速与调参](docs/BENCHMARKS_TUNING.zh-CN.md)
- [中文正确性审计](docs/CORRECTNESS_AUDIT.zh-CN.md)
- [English benchmark record](BENCHMARKS.md)
- [Archived run to \(6\times10^{15}\)](runs/2026-07-27--2026-07-30-rtx5090/README.md)

## Third-party code and license

`include/fast2power/internal/fj64.inc` contains the Forišek--Jančina hashed
Miller--Rabin base table copied from Adam P. Goucher's MIT-licensed CPADS
implementation. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

The original project code is released under the
[MIT License](LICENSE). Third-party material remains subject to the notices
and licenses identified in `THIRD_PARTY_NOTICES.md`.
