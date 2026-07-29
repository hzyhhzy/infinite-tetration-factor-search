# RTX 5090 validation and benchmark record

Date: 2026-07-27

Hardware used for the final short tests:

- NVIDIA GeForce RTX 5090, CUDA 13.0, `sm_120`
- dual Intel Xeon Platinum 8470Q host
- container CPU quota: 25 cores
- production affinity: logical CPUs `0-23` on the GPU-local NUMA node

`Ginterval/s` means billions of integers in the searched numeric interval per
second.  It is not a count of generated form representations or primes.
No multi-day search was started while collecting these results.

## Recommended exhaustive command

From the repository root after a Linux build:

```bash
taskset -c 0-23 ./build/cubic_form_bench \
  --start 1100000000000 \
  --end 10000000000000000 \
  --exact \
  --exact-backend rough \
  --q-limit 10000 \
  --cpu-threads 24 \
  --cpu-chunk 8 \
  --tower-cache 100000000 \
  --p-window 10000000000 \
  --window-tiles 3 \
  --value-capacity 128000000 \
  --checkpoint-seconds 10 \
  --progress-seconds 30 \
  --stop-on-factor \
  --checkpoint search-1p1e12-to-1e16.checkpoint
```

The p windows are processed in increasing order inside one process, so the
100-million tower cache and all GPU/CPU contexts are built only once.  Three
dynamic `M` sizing tiles are used per p window.  If a packed leaf nevertheless
exceeds capacity, it is recursively split and every `M` row remains covered.
Restarting the identical command resumes at the first `(p window, M row)`
cursor not durably committed.

Do not pass the whole `[1.1e12,1e16)` span as one p window.  The form kernels
parallelize over `M`; an ultra-wide span makes each of a handful of terminal
`M` threads walk millions of `L` values serially, while recursive sizing
recounts their parents.  The old monolithic command needed roughly 10.7 hours
before its first progress line and was not a viable exhaustive run.

## Throughput tuning

All rows below use a length-`3e9` interval, the lossless rough plus easy-chain
backend, two sizing leaves, a 64-million value capacity, 24 CPU workers, and
CPU work chunks of 8.  The one-time 100-million tower-cache build took about
10.0--10.4 seconds and is excluded.

| Test | Mean throughput |
|---|---:|
| `q-limit=5000`, three runs near `9e15` | 17.763 Ginterval/s |
| `q-limit=10000`, three runs near `9e15` | 17.937 Ginterval/s |
| `q-limit=10000`, unbound host threads | 17.858 Ginterval/s |

The three individual `q-limit=10000` runs were 17.886, 17.981, and
17.944 Ginterval/s.  NUMA-local binding improved the mean by about 0.4%.
One, two, four, and eight sizing leaves gave approximately 16.60, 17.36,
16.48, and 14.72 Ginterval/s respectively.

Larger production windows were then tested with about three leaves:

| Packed capacity | p window | High-end throughput | Peak host RSS + GPU |
|---:|---:|---:|---:|
| 64M | `4e9` | 17.990 Ginterval/s | 3,105 MiB |
| 128M | `1e10` | 19.929 Ginterval/s | 4,654 MiB |
| 256M | `2e10` | 19.805 Ginterval/s | 7,876 MiB |
| 512M | `4e10` | 19.964 Ginterval/s | 14,346 MiB |

The 128M configuration is recommended: 512M was only 0.18% faster in this
sample while using about three times as much GPU memory.  Dynamic
`--window-tiles 3` gives the same approximately 13-million-row high-end tiles
and scales them down at lower endpoints.

The original 64M/two-leaf speed varied with the magnitude of the interval:

| Interval location | Mean throughput |
|---|---:|
| `1e13` | 22.591 Ginterval/s |
| `1e14` | 22.077 Ginterval/s |
| `1e15` | 20.200 Ginterval/s |
| `9.99e15` | 17.898 Ginterval/s |

At the high end, a typical length-`3e9` batch had about 1.22 million final
front-end candidates.  Rough filtering sent about 582 thousand candidates to
the easy-chain; the easy-chain rejected about 574 thousand with complete
certificates, leaving only about 8,000 for exact CPU fallback.  CPU completion
is therefore no longer the main bottleneck.  GPU rough/easy work and the
associated host transfers dominate.

## Estimated time from `1.1e12` to `1e16`

The final 128M, 10-billion-window, three-tile executable was measured over ten
consecutive windows per point, so its cache and dynamic GPU buffers were
reused just as in production:

| Interval location | Windowed throughput |
|---|---:|
| `1e13` | 26.618 Ginterval/s |
| `1e14` | 27.145 Ginterval/s |
| `1e15` | 24.646 Ginterval/s |
| `9.99e15` | 22.819 Ginterval/s |

Piecewise integration, using the `1e13` rate for the short initial
`1.1e12..1e13` segment, gives about 418,325 seconds or **4.84 days**.
Treating the entire range as if it ran at the slowest measured high-end rate
gives about **5.07 days**.  A practical planning range is therefore about
**4.9--5.2 days** before server downtime or thermal throttling.

The old every-leaf durable benchmark paid 2--3% overhead.  Production now
checkpoints every 10 seconds rather than several times per second, so its
persistence overhead should be materially smaller; the first actual long run
will provide the definitive figure.

Thermal throttling, server pre-emption, and downtime are not included.

## Correctness gates

- Tower cache: all odd moduli below 1,000,000 matched the uncached
  implementation; the unsafe maximum odd 32-bit cache limit is rejected.
- Small form range `[2^40, 2^40+1e6)`: generated/Adam/`q<=2000` counts were
  19,797 / 4,026 / 688.  Direct exact completion checked all 688; rough plus
  easy-chain needed one CPU fallback and produced the same factor set.
- Upper boundary `[1e16-1e6, 1e16)`: the independent CPU projection test and
  the CUDA `q<=10000` pipeline agreed on the exact 398-value final set.
- High exact comparison `[1e16-1e8, 1e16)`: direct completion checked 40,704
  candidates.  Rough plus easy-chain checked 252 on the CPU, and the final
  factor sets agreed.
- A length-`1e10` high-range production validator independently recomputed
  1,913,609 easy-chain certified rejections.  Unsafe rejections: zero;
  duplicate outputs: zero; input/output accounting: exact.
- Checkpoints use a temporary file, file sync, atomic rename, and parent
  directory sync.  Normal resume, truncated/mismatched checkpoint rejection,
  recursive leaf splitting, and process termination during the temporary-file
  window were exercised successfully.

All optimized rejection stages are necessary-condition tests.  A failed
factorisation, capacity limit, composite rough cofactor, or uncertain
certificate always falls back to the CPU.  The recommended mode is therefore
zero-loss; the speed figures do not rely on the optional non-exhaustive
easy-only mode.
