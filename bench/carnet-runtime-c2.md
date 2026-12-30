# Forge runtime results, November 20, cycle two

This historical note covers the carnet application and related compiler work. See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for the release comparisons.

The compiler baseline is `90eea56`. The final compiler commit is `9811f54`. Measurements below compare cargo best, baseline Forge and the final Forge build, in that order. A dash means no qualifying measurement was obtained.

## Carnet

Wall times below use each scenario's minimum median across completed processes. Linux runners used eight Tokio workers. The Mac trials included 2, 6, 8, 12 and 16 workers on the shared host. The values marked [*] use the grouped measurements described below. An application budget overrun still supplies valid timing data when all seven checks finish. A sync timeout or process crash supplies no complete-run timing. The French scenario names were shortened for the table. File sizes are bytes of the uninstrumented benchmark.

| Scenario | Mac arm64 | Mac x64 (Rosetta) | Linux arm64 | Linux x64 (translated) | Windows x64 (Wine) |
|---|---:|---:|---:|---:|---:|
| Open page (ms) | 31.24 / 28.99 / 28.48 | 57.71 / 71.26 / 56.32 | 30.87 / 25.82 / 25.92 | 29.65 / 38.54 / 37.28 | - / - / - |
| Type (us) | 4.42 / 3.62 / 3.46 | 5.38 / 6.67 / 5.67 | 2.71 / 2.83 / 2.79 | 3.38 / 3.83 / 3.79 | - / - / - |
| Sync (ms) | 9140.28 / 10291.88 / 9171.84 | 13238.81 / 14713.85 / 12092.28 | 8036.62 / 9844.72 / 6843.07 | 8851.81 / 9520.61 / 10623.42 | - / - / - |
| Compact (ms) | 44.23 / 40.73 / 39.61 | 90.64 / 60.43 / 55.32 | 18.31 / 21.47 / 19.04 | 26.43 / 27.90 / 29.00 | - / - / - |
| Open design (ms) | 70.95 / 75.08 / 69.75 | 115.23 / 128.57 / 123.87 | 52.53 / 69.49 / 48.63 | 69.02 / 72.77 / 78.37 | - / - / - |
| Import updates (ms) | 437.20 / 422.79 / 380.08 | 446.65 / 655.47 / 586.62 | 354.38 / 356.75 / 340.65 | 470.09 / 617.67 / 626.87 | - / - / - |
| Edit design (us) | 18.58 / 17.83 / 16.42 | 30.67 / 36.33 / 33.12 | 12.46 / 13.88 / 12.08 | 17.46 / 18.83 / 20.71 | - / - / - |
| Complete runs | 7 / 7 / 7 | 2 / 2 / 3 | 4 / 5 / 3 | 5 / 5 / 5 | 0 / 0 / 0 |
| File bytes | 13,156,064 / 13,276,832 / 13,276,832 | 14,059,808 / 16,235,520 / 16,227,320 | 14,038,040 / 14,690,520 / 14,541,064 | 14,851,720 / 17,635,712 / 17,310,192 | 16,321,430 / 23,969,911 / 23,958,647 |

[*] A separate five-scenario run supplied this wall time. The native instrumented executable read a monotonic clock through its sampling hook. Rosetta grouped executables, where available, used the benchmark's original wall clock.

Native Mac instruction counts came from `proc_pid_rusage` around the original measured intervals. The CPU-only run measured page open, typing and the three design scenarios together. It used the original workload and checks for each scenario. The complete-process probe also included Tokio sync and compaction. Each cell is the lowest available median in millions of instructions.

| Scenario | Retired instructions, M, best / baseline / final |
|---|---:|
| Open page | 404.008892 / 407.149956 / 406.420810 |
| Type | 0.057238 / 0.057432 / 0.056843 |
| Sync | 125458.290536 / 130441.741571 / 126607.407388 |
| Compact | 372.907583 / 385.497512 / 385.986975 |
| Open design | 770.110888 / 799.504181 / 798.410892 |
| Import updates | 5152.523013 / 5058.605125 / 5057.620983 |
| Edit design | 0.213502 / 0.207385 / 0.204554 |

For completed seven-scenario Mac instruction probes, the whole process took 134.881 Gcycles (2 complete) / 130.920 Gcycles (2 complete) / 127.151 Gcycles (2 complete). Uninstrumented whole-process results in the same order were 125.634 Gcycles (5 complete) / 127.301 Gcycles (4 complete) / 123.803 Gcycles (4 complete). The supplied run-perf harness contributed 2 / 3 / 3 complete runs to the native wall-time table. The supplied cyc.sh harness was also invoked. cyc.sh accepts partial processes and takes its instruction field from the last attempt. Its raw three-attempt minima were 127.017 / 128.463 / 126.051 Gcycles. Only the separately checked complete-process figures above support runtime comparisons.

Docker returned EPERM for hardware instruction counters on both Linux architectures. Wine faulted before emitting scenario rows for the baseline and final Forge executables and for the LLVM reference. Native results remain open. The run-perf wall clock and the process-wide instruction count include different work. Only the complete process is eligible for a whole-benchmark cycle comparison.

## Code and correctness

- The x86 backend folds either input of a comparison, emits a byte memory test for a narrow mask, and folds adjacent single-use vector loads into Win64 AVX2 operands. These rules preserve flags, operand order and memory ordering.
- The Linux glibc backend bypasses std allocator wrappers for layouts whose alignment and nonzero size select exactly the same libc call. Rust's allocator handles the remaining layouts. AArch64 now pairs adjacent scalar F32 loads and stores.
- A guarded counted byte-append loop becomes one bulk copy when capacity, source length and alias conditions permit it. Truncation, growth and destructive forward overlap retain the scalar path.
- The touched crates passed their tests, including 281 optimizer tests. All 98 release end-to-end checks passed on Rosetta and on each Linux architecture. Both Macs and Linux arm64 matched all 24 Rust fixtures at O0 and O3. Linux x86-64 matched 23 at both levels. Its reference standard library lacks `AtomicI128` and `AtomicU128`. The stock Linux comparator also needs +crc for the ARM inline-assembly fixture, which passed with that flag. Under Wine, 23 of 24 matched at both levels. The LLVM reference panicked in simd_f16_x86 while Forge printed the expected zero result. Two transient LLVM link failures passed on retry. The committed backend passed 40 Linux arm64 unwind comparisons. Linux x86-64 passed 40 unwind comparisons. A release rebuild from the committed source reproduced both native Mac workload executables byte for byte.

## Remaining leads
1. Profile Loro replay and KV merging inside the 1,000-update sync. The baseline and reference both timed out on Mac during this round. Measure received updates and CPU work alongside wall time.
2. Profile the remaining instruction difference in 10,000-node design open. The sampling run found `Document::apply`, the postcard node visitor, `sanitize_node` and `SsTable::get` on this path.
