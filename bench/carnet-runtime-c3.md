# Carnet runtime, cycle 3

Measured November 21, 2026. The baseline is Forge at `d84df10`. The final compiler includes `0b3bd68`, `fa95f5a`, `d68a621` and `a90f405`. Each triplet reads **cargo best / Forge baseline / Forge final**. Lower is better. A dash marks an unavailable measurement.

The final binary beat cargo best on **21 of 45** measured platform/workload combinations. The interleaved small workloads account for 7 wins. Carnet wall-time wins were Windows x64 3/7, Mac arm64 2/7, Mac x64 (Rosetta) 2/7, Linux arm64 2/7, Linux x64 (emulated) 5/7. For these 15 application binaries (three workloads on five platforms), file size and executable text stayed equal to or below the Forge baseline. Two files also beat cargo best in size, the arm64 Mac and Linux synbench binaries.

## Windows priorities

On the native Windows PC, samples from the typing workload put 491 baseline instruction pointers in the UTF-8 character counter, 274 in the CRC update and 159 in payload validation. The sampler followed the main thread and attributed addresses inside the executable to symbols. The CRC loop contained eight scalar feedback steps per byte. The final compiler uses two loads from one 64-byte table. Apple Silicon already has a hardware CRC instruction, which now consumes the original byte directly.

Across the three final Windows rounds, Forge beat cargo best on page open, design open and remote import. Typing moved from 7.80 to 7.40 µs, while local edit moved from 43.00 to 43.70 µs. The earlier Windows priority measurement reported 7.9 and 45.1 µs on those two scenarios.

The other changes preserve the Rust fence ordering when lowering atomic fences and use locked immediate instructions on x86. For a reference-count test that immediately consumes the old count, x86 branches on the flags produced by the locked update. In the Windows diagnostic, the Arc clone path shrank from 37 to 12 bytes.

## Application workloads

Realworld and synbench use shuffled, interleaved runs, 17 per binary on Mac/Linux and 21 on Windows. Mac uses the minimum process cycles from `time -l`. Windows uses the minimum from `QueryProcessCycleTime`. Linux uses minimum user plus system CPU time. All executable sizes in this report are whole linked file bytes. Retired instructions on Rosetta count host instructions including translation.

| Platform | Workload | Unit | Minimum best / baseline / final | Bytes best / baseline / final |
|---|---|---|---|---|
| Windows x64 | realworld | Mcycles | 110.64 / 112.04 / 111.59 | 1,778,006 / 2,265,597 / 2,259,857 |
| Windows x64 | synbench | Mcycles | 3,503.58 / 2,677.65 / 2,665.08 | 1,223,886 / 1,721,106 / 1,720,594 |
| Mac arm64 | realworld | Mcycles | 35.78 / 32.89 / 32.76 | 1,564,544 / 1,672,544 / 1,672,544 |
| Mac arm64 | synbench | Mcycles | 1,361.47 / 1,004.62 / 1,019.10 | 1,079,120 / 1,070,784 / 1,070,784 |
| Mac x64 (Rosetta) | realworld | Mcycles | 94.90 / 103.98 / 103.96 | 1,734,416 / 1,950,864 / 1,946,760 |
| Mac x64 (Rosetta) | synbench | Mcycles | 3,177.29 / 2,639.01 / 2,679.07 | 1,120,600 / 1,175,968 / 1,175,968 |
| Linux arm64 | realworld | CPU ms | 10.49 / 9.60 / 9.91 | 1,925,240 / 1,997,560 / 1,997,560 |
| Linux arm64 | synbench | CPU ms | 404.04 / 339.97 / 334.88 | 1,221,072 / 1,214,416 / 1,214,416 |
| Linux x64 (emulated) | realworld | CPU ms | 53.26 / 56.88 / 58.60 | 1,989,472 / 2,257,664 / 2,253,568 |
| Linux x64 (emulated) | synbench | CPU ms | 640.74 / 552.37 / 545.07 | 1,212,152 / 1,278,064 / 1,278,064 |

## Seven carnet scenarios

Each cell gives the smallest complete per-process median. Each binary runs the original seven scenarios, with its original assertions. Order is shuffled within each of three rounds. The extra x86 counter runs began with final / baseline / best as each executable became available and shuffled the later rounds. The x86 Mac and Linux counter tables include every completed process from both three-round sweeps. Sync includes scheduling and networking. The machines were shared and these windows overlap independent builds. Small wall-time differences can change sign across rounds. Rosetta and emulated Linux had sync timeouts. Their complete-run counts appear beneath the scenarios.

| Scenario | Windows x64 | Mac arm64 | Mac x64 (Rosetta) | Linux arm64 | Linux x64 (emulated) |
|---|---|---|---|---|---|
| Open page (ms) | 78.96 / 79.23 / 75.54 | 35.59 / 28.39 / 28.63 | 218.18 / 83.44 / 94.55 | 42.27 / 44.30 / 44.17 | 57.12 / 53.65 / 55.56 |
| Type (µs) | 6.30 / 7.80 / 7.40 | 4.46 / 3.67 / 3.38 | 7.38 / 7.42 / 7.38 | 3.75 / 3.50 / 3.38 | 4.67 / 5.21 / 4.54 |
| Sync (ms) | 16,661.85 / 18,522.10 / 17,938.59 | 8,152.66 / 8,041.30 / 10,209.23 | 36,187.46 / 26,849.70 / 23,078.45 | 14,537.46 / 12,842.01 / 17,553.62 | 22,435.39 / 24,581.76 / 21,434.02 |
| Compact (ms) | 78.55 / 84.30 / 80.23 | 35.30 / 37.40 / 46.19 | 102.24 / 104.20 / 108.06 | 38.71 / 50.63 / 51.80 | 109.03 / 179.53 / 146.58 |
| Open design (ms) | 170.30 / 168.93 / 162.03 | 67.48 / 87.46 / 84.84 | 156.81 / 182.91 / 165.59 | 85.95 / 73.54 / 81.89 | 105.65 / 115.48 / 113.69 |
| Import updates (ms) | 1,287.64 / 1,104.40 / 1,156.15 | 363.23 / 451.27 / 480.01 | 650.09 / 960.36 / 774.32 | 527.40 / 552.10 / 634.82 | 1,050.69 / 1,025.09 / 982.21 |
| Local edit (µs) | 38.60 / 43.00 / 43.70 | 15.67 / 19.42 / 19.58 | 42.29 / 46.79 / 43.75 | 18.83 / 18.67 / 19.04 | 30.83 / 28.75 / 28.79 |
| Complete runs | 3 / 3 / 3 | 3 / 3 / 3 | 2 / 3 / 2 | 3 / 3 / 3 | 1 / 3 / 3 |
| File bytes | 16,716,389 / 20,026,260 / 19,783,341 | 13,156,064 / 13,172,208 / 13,172,208 | 14,059,808 / 16,118,576 / 15,880,496 | 14,223,800 / 14,524,424 / 14,524,424 | 15,124,096 / 17,441,520 / 17,194,888 |

### Per-scenario process counters

Mac reports millions of retired instructions from `proc_pid_rusage`. Windows reports millions of process cycles from `QueryProcessCycleTime`. Linux reports process CPU milliseconds from `CLOCK_PROCESS_CPUTIME_ID`. The probe takes the two counter readings around the original timed region and permits up to 180 seconds for sync. Linux perf events returned EPERM on both architectures. Windows thread profiling returned zero hardware counters, so retired-instruction measurements are available only on Mac.

| Scenario | Windows x64 | Mac arm64 | Mac x64 (Rosetta) | Linux arm64 | Linux x64 (emulated) |
|---|---|---|---|---|---|
| Open page | 243.7407 / 258.0862 / 242.4354 | 404.5576 / 407.3066 / 405.8754 | 964.0347 / 1,017.5471 / 992.8176 | 44.5478 / 45.1569 / 41.4295 | 51.6771 / 59.0408 / 55.5389 |
| Type | 0.0764 / 0.0751 / 0.0862 | 0.0574 / 0.0578 / 0.0577 | 0.1099 / 0.1182 / 0.1130 | 0.0040 / 0.0045 / 0.0038 | 0.0050 / 0.0055 / 0.0053 |
| Sync | 68,696.6985 / 78,422.3225 / 76,701.8044 | 127,911.9706 / 129,234.4514 / 132,038.3672 | 248,346.8528 / 280,479.0484 / 282,353.9913 | 20,579.9150 / 17,450.9523 / 21,210.8705 | 25,799.7372 / 24,941.5436 / 28,169.8616 |
| Compact | 271.8787 / 302.3508 / 294.8891 | 375.3629 / 383.8373 / 382.4510 | 841.0624 / 889.2397 / 880.8547 | 32.3389 / 32.5244 / 48.3423 | 70.2401 / 52.4705 / 52.0360 |
| Open design | 547.6808 / 565.2947 / 546.6814 | 769.5298 / 798.9046 / 798.0634 | 1,772.8611 / 1,844.1184 / 1,875.7801 | 85.8616 / 79.8081 / 80.9779 | 103.2020 / 93.1187 / 109.9471 |
| Import updates | 3,997.4420 / 3,603.0887 / 3,546.7804 | 5,157.1357 / 5,063.4915 / 5,058.0190 | 9,140.6407 / 9,243.1664 / 9,245.2561 | 599.3536 / 584.3614 / 563.6063 | 753.0348 / 1,017.9978 / 979.3880 |
| Local edit | 0.2160 / 0.2281 / 0.2364 | 0.2159 / 0.2070 / 0.2075 | 0.5367 / 0.5266 / 0.5257 | 0.0185 / 0.0193 / 0.0199 | 0.0270 / 0.0288 / 0.0301 |
| Complete runs | 3 / 3 / 3 | 3 / 3 / 3 | 4 / 4 / 4 | 3 / 3 / 3 | 3 / 5 / 5 |

Rosetta sync sometimes exceeded the original 60-second deadline under load. The two-worker sweep produced 2 / 3 / 2 complete processes. Targeted retries used the same two-worker configuration. A separate one-worker sweep and its retries produced 1 / 1 / 1 complete processes. The wall-time table uses the two-worker sweep.

| Rosetta single-worker cross-check | Best / baseline / final |
|---|---|
| Open page (ms) | 438.30 / 78.18 / 91.36 |
| Type (µs) | 7.25 / 7.29 / 7.04 |
| Sync (ms) | 52,760.14 / 32,636.90 / 40,148.24 |
| Compact (ms) | 105.90 / 108.23 / 102.58 |
| Open design (ms) | 174.90 / 217.27 / 177.04 |
| Import updates (ms) | 672.98 / 1,492.34 / 943.36 |
| Local edit (µs) | 44.54 / 49.88 / 46.46 |

With the stock Tokio worker count the Rosetta driver produced 1 / 1 / 1 complete processes.

| Rosetta stock worker count | Best / baseline / final |
|---|---|
| Open page (ms) | 75.95 / 94.87 / 141.15 |
| Type (µs) | 7.62 / 7.88 / 9.17 |
| Sync (ms) | 20,040.96 / 22,951.77 / 24,915.89 |
| Compact (ms) | 72.76 / 66.84 / 163.30 |
| Open design (ms) | 168.27 / 143.45 / 180.10 |
| Import updates (ms) | 719.42 / 938.36 / 858.45 |
| Local edit (µs) | 44.00 / 43.46 / 46.67 |

## Isolated checksum and reference-count paths

The checksum diagnostic runs 12,000 updates over variable-length prefixes of a 4 KiB buffer. All five targets print `01f627a4`. The isolated rustc LLVM comparator uses fat LTO and one codegen unit with the target defaults. The application-level cargo best runs enable target CPU tuning as described below.

| Platform | Unit | Minimum best / baseline / final | Runs |
|---|---|---|---|
| Windows x64 | Mcycles | 373.15 / 537.31 / 319.13 | 21 / 21 / 21 |
| Mac arm64 | Mcycles | 656.41 / 101.79 / 78.25 | 17 / 17 / 17 |
| Mac x64 (Rosetta) | Mcycles | 748.95 / 589.04 / 399.99 | 17 / 17 / 17 |
| Linux arm64 | CPU ms | 201.68 / 135.40 / 102.07 | 17 / 17 / 17 |
| Linux x64 (emulated) | CPU ms | 215.21 / 171.05 / 118.55 | 17 / 17 / 17 |

Three million Windows Arc clone/drop iterations with two atomic flag updates printed `21000000 0 1` for all binaries. The minimum process Mcycles over 21 interleaved runs were 225.28 / 266.09 / 232.52 for best / baseline / final.

## Rejected trials

Small Win64 frames with forced frame pointers disabled saved prologue bytes. In 21 interleaved runs the realworld minimum was 103.37 / 103.91 / 106.42 Mcycles for best, baseline and this trial. Synbench was 3,495.89 / 2,655.78 / 2,648.27 Mcycles. The shipped compiler keeps the previous frame behavior. Four Windows code-generation trials were also built. Entries below are the minimum process Mcycles from 21 interleaved runs per binary in each trial group. The reference column uses the atomic and small-frame trial compiler. The simultaneous workloads changed machine load between groups. The AVX trial used the small-frame compiler and its end-to-end impact on the final compiler remains unverified.

| Trial | Realworld reference / trial | Synbench reference / trial |
|---|---|---|
| Keep 64-bit immediates | 115.15 / 124.35 | 3,473.17 / 4,218.63 |
| Prefer low-encoding nonvolatile registers | 115.15 / 112.89 | 3,473.17 / 4,124.22 |
| Reduce Win64 TLS scratch registers | 115.15 / 112.53 | 3,473.17 / 4,314.57 |
| Fold AVX mask extraction in the regex prefilter | 131.22 / 127.78 | 3,515.75 / 2,954.67 |

Using the software nibble table on Apple Silicon cost 342.4 Mcycles versus 102.85 Mcycles for the previous hardware implementation. The final compiler uses hardware there. Initial Windows atomic trial artifacts had stale backend DLLs. Their measurements are excluded.

## Benchmark configuration and parity

The build host was an Apple M4 Pro running rustc 1.102.0-nightly (8eb778d04). The native Mac uses the provided cargo-best carnet reference. Other application cargo-best builds use fat LTO and one codegen unit. Windows uses `target-cpu=native`. Cross-built x86 Mac/Linux cargo references use `x86-64-v2` because the build host is arm64. Linux x64 runs under Docker emulation. Forge and LLVM ran identical inputs. The primary scenario sweep used two Tokio worker threads. Rosetta cross-checks are labeled separately. Absolute timings across operating systems are independent.

The optimizer interpreter compared all 256 input bytes, rotating accumulator values and both allowed polynomials against scalar IR. A deliberately incorrect bit dependency stayed scalar. An Apple machine-encoding test checks both the byte input and the fallback zero operand. Realworld printed `6000 1568894 20000 true`. Synbench printed `items=3314 fns=1701 tokens_len=3416067`.

### Cross-platform checks

A separate native-code parity check on all five targets exercised 64 starting offsets, 16 lengths from zero to 4,096 and four accumulator states, for each of the two CRC polynomials. Both compilers passed the independent bit-by-bit reference assertions and printed `0a02ba4d`.

Release Forge end-to-end tests passed Mac arm64 (106), Mac x64 (106), Linux arm64 (106), Linux x64 (106) cases. The Mac fixture runner recorded 96 stdout/stderr comparisons at O0 and O3. Linux reference builds require +crc for the ARM assembly fixture and a cx16-enabled x86 standard library for the 128-bit atomic fixture. The supplemental runs recorded 4 passing comparisons. Linux unwind fixtures matched 40 times on arm64 and 40 times on x64.

Native Windows matched 68 fixture runs across O0, O3, abort and unwind. The FFI gate checked both native providers and standalone assembly. The Rust ABI gate checked both rlib and dylib directions. The workload gate also exercised installation.

### Executable text and harness cross-checks

| Platform | Carnet executable text bytes, best / baseline / final |
|---|---|
| Windows x64 | 11,337,648 / 14,734,544 / 14,494,576 |
| Mac arm64 | 8,525,632 / 9,834,480 / 9,834,480 |
| Mac x64 | 9,998,672 / 12,927,696 / 12,688,144 |
| Linux arm64 | 8,525,896 / 10,038,720 / 10,038,656 |
| Linux x64 | 10,099,381 / 13,132,433 / 12,890,257 |

The direct Mac run-perf driver measured three rounds. Its original fixed-order minima are reported separately from the shuffled series.

| Mac arm64 scenario | Best / baseline / final |
|---|---|
| Open page, ms | 32.54 / 30.36 / 32.75 |
| Type, µs | 4.79 / 3.83 / 3.79 |
| Sync, ms | 11,092.45 / 12,490.02 / 11,639.98 |
| Compact, ms | 53.44 / 48.65 / 46.33 |
| Open design, ms | 67.17 / 75.24 / 80.89 |
| Import, ms | 423.14 / 458.84 / 435.10 |
| Local edit, µs | 17.17 / 19.33 / 18.75 |

The supplied cyc.sh driver reported 138.13 / 122.94 / 136.22 Gcycles and 449.37 / 456.75 / 454.25 billion instructions over the full processes. It keeps the lowest cycle count and the final attempt’s instruction count independently. The seven-scenario tables require a complete report.

The benchmark tables use a staged source copy. The separate canonical build used the shared read-only source path. Their Mach-O files and text sections had equal sizes and different bytes.

The supplied native Mac carnet build harness took 94.50 s wall and 374.49 s user CPU. It produced 13,172,208 bytes, including 9,834,480 bytes of text.

The provided cargo_vs_forge driver used three build runs, verified output and measured its executable variants independently.

| Platform | Workload | Mcycles, cargo best / Forge cold / Forge warm |
|---|---|---|
| Mac arm64 | realworld | 38.3 / 37.4 / 33.6 |
| Mac arm64 | synbench | 1,221.2 / 926.8 / 939.2 |
| Windows x64 | realworld | 104.5 / 105.9 / 107.6 |
| Windows x64 | synbench | 3,442.6 / 2,643.9 / 2,610.0 |

A separate Windows run pinned the driver and its children to logical processor 2. Minima across 41 interleaved runs per binary were realworld 104.12 / 104.31 / 105.40 Mcycles, synbench 3,468.71 / 2,666.09 / 2,653.97 Mcycles.

The exact same Linux x64 cargo-best executable completed three runs in an earlier interleaved group. Comparing its seven minima to the final three Forge runs yields 0 wins out of seven. The main table uses the contemporaneous reference, which completed once out of three attempts.

### Follow-up measurements

A diagnostic linked a baseline-SSE2 UTF-8 counter into the Windows typing probe. Disassembly confirmed 41 incoming direct calls. Checking all valid prefixes of a mixed-width string and then counting 30,000 suffixes cost 204.9 Mcycles in Forge with the standard implementation and 166.5 Mcycles with SSE2 (minimum of nine). For the application, the lowest of 33 typing medians was 66,169 / 74,070 / 81,971 / 80,983 process cycles for best / baseline / final / SSE2. The small change at the application level did not justify replacing a private core function.

Sampling the final Windows typing thread with the original wall timer recorded 1549 samples in the benchmark executable and 1151 in ntdll. In the per-process-cycle probe, 1,451 of 9,888 samples fell inside the benchmark and 8,175 fell in ntdll. Time in an OS DLL includes counter reads and waiting. These samples alone do not establish allocator cost.

The Windows work directory, including all carnet sources, binaries and a temporary branch-local rustup copy, was removed. The final check found no forge-enc, forge-session, forge-tool-test or cargo-argfile leftovers in the Windows user temporary directory.

The first portable-table revision added 144 bytes to the Linux arm64 carnet executable. Its symbol table gained four local entries including a Cortex-A53 erratum veneer. Declaring the table anonymous and hoisting the table address recovered those bytes. On Linux arm64 the new checksum loop uses one address calculation outside the loop, two indexed loads and two shifted XOR instructions per input byte.

## Remaining leads

1. Attribute repeated UTF-8 character counting on the Windows typing path to individual callers. Compare call frequency and lengths against cargo best before changing lowering or adding a fast path.
2. Profile Loro replay, KV merging and payload validation during sync and compaction. Split application CPU from executor and storage waits before attributing a wall-time gap to generated code.
3. Profile child-index sorting and subtree deletion separately from postcard decoding. In the native Windows design workload these were the most frequently sampled functions. Compare the generated large-node moves and comparator calls against LLVM before changing either path.
