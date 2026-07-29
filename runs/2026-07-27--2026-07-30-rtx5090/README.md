# Exhaustive run archive: 2026-07-27 to 2026-07-30

> **Rounded public milestone:** no prime divisor of
> \(2\uparrow\uparrow\infty+3\) was found in
> \([1.1\times10^{12},6\times10^{15})\) by this run.

This directory preserves the raw evidence from a production, zero-loss search
on an NVIDIA GeForce RTX 5090 with 24 CPU worker threads. The run began at
2026-07-27 08:10:28 UTC+8 and was manually interrupted after approximately
67 hours. It did not stop because of a factor.

中文摘要：这次零漏检长跑从 \(1.1\times10^{12}\) 开始，连续完整覆盖已超过
\(6\times10^{15}\)，且没有发现素因数。进程于 2026-07-30 被手动停止；
原始日志和可恢复 checkpoint 均保存在本目录。

## Result

| Field | Value |
|---|---:|
| Planned interval | `[1,100,000,000,000, 10,000,000,000,000,000)` |
| Conservatively reported coverage | `[1,100,000,000,000, 6,000,000,000,000,000)` |
| Exact durable prefix in checkpoint | `[1,100,000,000,000, 6,025,580,000,000,000)` |
| Current partial window | `[6,025,580,000,000,000, 6,025,590,000,000,000)` |
| Next durable `M` row | `19,918,501` (maximum row `29,877,750`) |
| Factors found | **0** |
| Approximate elapsed time | `67:01:06` |
| Safe-prefix average throughput | `24.9703 Ginterval/s` |
| Termination | Manually interrupted; resumable |

The checkpoint cursor is authoritative. Every candidate in the exact durable
prefix has completed the CPU exact stage. Rows `1` through `19,918,500` of the
current \(p\)-window are also durable, but partial \(M\)-row work is not an
additional continuous numeric \(p\)-prefix; it is therefore excluded from the
headline coverage claim.

The last displayed progress line trails the checkpoint because progress was
printed every 30 seconds while the checkpoint was committed about every
10 seconds. The process did not exit normally, so the log has no final
completion summary or stop footer.

## Preserved evidence

- [`raw/search-1p1e12-to-1e16.log`](raw/search-1p1e12-to-1e16.log) is the
  complete, unmodified 1,876,185-byte terminal log.
- [`raw/search-1p1e12-to-1e16.checkpoint`](raw/search-1p1e12-to-1e16.checkpoint)
  is the unmodified atomic checkpoint and next resume cursor.
- [`manifest.json`](manifest.json) records the parsed cursor, configuration,
  timestamps, and original hashes in machine-readable form.
- [`SHA256SUMS`](SHA256SUMS) verifies this archive.

No `factors.txt` existed because no factor was found. The remote zero-byte
`.lock` file was not retained: it was only a `flock` anchor, and lock ownership
exists in the running kernel rather than in the file contents.

## Integrity and limitations

The raw files are marked `-text` in `.gitattributes`, preventing Git from
changing line endings and invalidating their hashes. The log contains no
password, SSH endpoint, token, or private key. It does retain the original
absolute working paths and command line as operational provenance.

This archive supports a finite computational result, not a proof that
\(2\uparrow\uparrow\infty+3\) has no prime divisor. Coverage below
\(1.1\times10^{12}\) comes from the earlier searches described in the
repository's main README, not from this run.

To resume, copy the archived checkpoint to the repository root under its
original name and run the identical production preset. Configuration-affecting
parameters must match; the program deliberately rejects incompatible
checkpoints.
