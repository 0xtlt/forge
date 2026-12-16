# Forge binary sizes, cycle 3

Windows carnet fell **1,480,514 bytes (6.88%)** from baseline `3e5c22c`. Its remaining gap to a freshly built native cargo best is **3,309,811 bytes**. Windows read-only data is now 61,440 bytes smaller than best. Machine code is still 3,396,896 bytes larger. Carnet, realworld and synbench all shrank on every target. Only arm64 synbench finished below cargo best. The per-scenario retired-instruction requirement remains open.

## Linked executable sizes

All values are bytes. Each workload column shows **baseline → final (cargo best)**. Baseline and final used the same source path for each platform. The Windows measurements used the physical x64 PC and its MinGW linker. Cargo best used fat LTO, one codegen unit and the native CPU on both physical hosts. The Intel cross-target references used `x86-64-v2`.

| Target | Carnet | Realworld | Synbench |
|---|---:|---:|---:|
| Windows x64 | 21,506,690 → 20,026,176 (16,716,365) | 2,466,251 → 2,264,061 (1,776,470) | 1,792,223 → 1,720,594 (1,223,374) |
| macOS arm64 | 13,218,672 → 13,172,208 (13,156,064) | 1,673,136 → 1,672,544 (1,564,544) | 1,071,264 → 1,070,784 (1,079,120) |
| macOS x64 | 16,165,096 → 16,118,576 (14,059,808) | 1,951,464 → 1,950,864 (1,734,416) | 1,176,448 → 1,175,968 (1,120,600) |
| Linux arm64 | 14,417,568 → 14,404,208 (14,038,040) | 1,998,184 → 1,997,560 (1,925,240) | 1,214,896 → 1,214,416 (1,221,072) |
| Linux x64 | 17,207,176 → 17,160,952 (14,851,720) | 2,258,288 → 2,257,664 (1,989,472) | 1,278,544 → 1,278,064 (1,212,152) |

Carnet text measured 9,834,480 bytes on macOS arm64, 12,927,696 on macOS x64, 9,893,208 on Linux arm64 and 12,885,169 on Linux x64, both before and after. Cargo-best text sizes in that order were 8,525,632, 9,998,672, 8,380,448 and 9,854,485 bytes. On arm64 macOS the final file remains 16,144 bytes above best.

| Windows carnet component | Baseline | Final | Cargo best |
|---|---:|---:|---:|
| `.text` | 14,850,928 | 14,734,544 | 11,337,648 |
| `.rdata` | 2,441,864 | 1,393,288 | 1,454,728 |
| `.xdata` | 692,064 | 592,512 | 607,172 |
| `.pdata` | 138,444 | 137,592 | 150,024 |
| COFF symbols and strings | 3,264,642 | 3,079,488 | 3,092,045 |

PE section rows use virtual size. The COFF row counts 18 bytes per symbol-table entry plus the on-disk string table. The final COFF tables together are 12,557 bytes below the current native reference. New native builds at the same paths supply all three Windows columns. File size is measured directly. Timing minima are described separately below.

## Changes retained

| Commit | What changed |
|---|---|
| `9d82894` | Reuse same-address COFF relocation targets in split std archives. Windows carnet saved 59,451 bytes with identical loaded sections. |
| `c4921d1` | Place functions and private constants with the same proven linker reachability into shared COFF sections. |
| `0e9489d` | Share identical Win64 unwind records, including eligible function-relative exception data. This stage saved 57,970 bytes. All 11,462 decoded runtime-function ranges, prologues, handlers and language-specific exception records matched the control. |
| `359702b` | Count canonical sections before choosing the COFF fallback so large modules retain linker garbage collection. |
| `943206c` | Use final nounwind proofs from private functions when deciding which machine exception records to emit. |
| `42ed92b` | Byte-align cleanup-only Itanium exception tables. The native Mac's combined exception-table section fell from 362,420 to 340,840 bytes across the retained changes. |
| `00c553b` | Shorten one private symbol per shared Rust item path while preserving distinct symbol names. The last name-only change saved 13,142 Windows carnet bytes with bit-identical PE sections and RVAs. |
| `4fa7a8d` | Localize eligible private MinGW statics and their import cells after whole-program optimization. Keep assembly-visible and externally reachable definitions. |
| `74d1d50` | Omit Win64 return-PC padding when a guaranteed body instruction follows the call. Keep the padding at epilogues and block boundaries. |

## Runtime and output parity

The exact final Mac build ran 5 complete alternating baseline/final pairs. A process-wide Darwin counter (`proc_pid_rusage`, `RUSAGE_INFO_V4.ri_instructions`) bracketed each original operation, with two Tokio workers and a 180-second sync watchdog. Each pair contributes the scenario median from each complete run. Windows ran 7 alternating pairs of the ordinary benchmark with the same two-worker setting. Windows columns give the lowest scenario median in milliseconds, except typing and local edit in microseconds.

| Scenario | Mac baseline min instructions | Mac final min instructions | Mac min change | Mac median paired change | Windows baseline min time | Windows final min time |
|---|---:|---:|---:|---:|---:|---:|
| Open page | 407,411,795 | 405,596,566 | -0.446% | +0.100% | 75.814 | 73.995 |
| Typing | 57,744 | 57,492 | -0.436% | +0.294% | 7.900 | 8.000 |
| Sync | 129,700,233,706 | 127,210,851,062 | -1.919% | -2.241% | 16,892.268 | 17,015.116 |
| Compaction | 386,945,464 | 384,867,676 | -0.537% | -0.322% | 83.488 | 83.653 |
| Open design | 800,656,000 | 796,736,574 | -0.490% | -0.146% | 163.437 | 154.326 |
| Import | 5,067,715,666 | 5,045,799,413 | -0.432% | +0.119% | 1,071.093 | 1,078.472 |
| Local edit | 206,858 | 205,442 | -0.685% | -0.158% | 42.300 | 40.700 |

**Mac instruction gate.** All seven ratios of minima met +0.2%. The median paired change exceeded +0.2% for typing (+0.294%).

A second series of 12 complete pairs used the pre-final metadata build. Compared with the instrumented final, its text differs only in ADRP and ADD/SUB immediates. Its median paired changes, in table order, were +0.212%, +0.395%, -0.339%, -0.106%, -0.263%, -0.086%, -0.944%. These samples are reported separately.

The same baseline binary also ran throughout these three series. Pairing adjacent baseline completions chronologically gave 11 disjoint control pairs. The median absolute control-to-control differences were 0.264%, 0.795%, 1.096%, 0.447%, 0.229%, 0.191%, 0.951% in table order.

Windows minimum total process cycles were 260,521,280,288 → 257,148,806,197 (-1.295%), with a median paired change of -5.580%. The non-admin thread-profiling API opened successfully but returned zero for all 16 hardware counters. Windows timings and cycles cannot settle the +0.2% per-scenario instruction gate.

The ordinary arm64 Mac carnet text contains 2,458,620 instruction words both before and after. A word-by-word comparison found only 27,324 ADRP immediates and 3,913 ADD/SUB immediates changed with the linked addresses. Windows disassembly matched 11,335 of 11,746 common named unwind-covered symbols after removing NOPs and normalizing branch and RIP-relative displacements. There were 5,439 fewer NOPs among matching symbol names. Aliases can name the same code. Linux arm64 had byte-identical text for all three programs. Realworld and synbench also had byte-identical text on Intel Mac and Linux. On x64 carnet, normalized disassembly differed in 13 of 3,059,688 rows on Linux and 153 of 3,069,159 rows on macOS after accounting for direct branches and RIP-relative operands. These comparisons include inline data decoded as instructions. The exact final rebuild of all three Windows programs matched the measured candidate in every loaded section and RVA. The complete PE files still differed in uncounted header or file metadata.

The three-run standard benchmark passed output comparison on both physical hosts. For the retained build, Windows cold Forge install took 7.78 s versus 11.04 s with Cargo. Already-built install took 0.23 s versus 0.24 s. On the Mac those figures were 12.51 s versus 28.83 s cold and 0.09 s versus 0.25 s already built. These are wall-time minima under shared load.

| Seven alternating small-workload repetitions | Baseline minimum | Final minimum | Median paired change |
|---|---:|---:|---:|
| Mac arm64 realworld, retired instructions | 178,479,594 | 178,022,711 | −0.406% |
| Mac arm64 synbench, retired instructions | 4,043,788,980 | 4,030,775,099 | −0.267% |
| Rosetta realworld, host retired instructions | 476,074,670 | 478,044,612 | −0.017% |
| Rosetta synbench, host retired instructions | 11,224,508,924 | 11,226,493,565 | −0.273% |

For the Windows small-workload series, each round included baseline, final and cargo best in alternating order. Minimum process cycles for realworld were 121,511,671 / 139,874,117 / 133,058,031, respectively. Synbench was 3,571,101,690 / 3,707,675,897 / 4,980,492,149. Run medians for baseline → final moved 152,496,304 → 148,881,685 on realworld and 4,165,739,258 → 3,935,918,816 on synbench. The opposite directions of the minima and medians make a speed claim unwarranted.

- All 24 Rust fixture outputs matched LLVM at O0 and O3 on both Macs. The native release test run passed 433 tests, followed by the new Win64 return-PC regression test. Intel Mac and both Linux end-to-end suites passed 106 tests each.
- Linux arm64 and x64 passed the end-to-end suites and each passed 40 unwind cases across four optimization levels. The arm64 CRC fixture matched at O0 and O3 with its required `+crc` feature. All 24 fixtures matched at both optimization levels on both architectures. For x64 atomic128, the stock target caps atomics at 64 bits. That fixture used a copy of the x64 GNU target specification with a 128-bit maximum and CX16 enabled, a rebuilt standard library and libatomic. In the one-run fixture comparison, x64 O0/O3 Forge-to-LLVM wall-time ratios were 1.046/0.943 over 23 programs. On arm64 only two programs exceeded the timing floor, giving 1.114/1.077. These ratios do not measure a baseline-to-final regression.
- Native Windows passed all 68 abort/unwind comparisons, mixed C/Rust FFI, standalone assembly, and Forge/LLVM providers across rlib and dylib boundaries. The added whole-program rlib check exercised public and assembly-referenced private statics. Both workloads passed build/run parity. The installed realworld executable also matched.
- Both choices of root in a MinGW link with `--gc-sections` kept the shared members and removed the exclusively unreachable function. Realworld and synbench produced identical stdout to LLVM on all five targets, including the same large input for synbench. The respective SHA-256 prefixes were `a6eb2ed70dae` and `9274631e8706`.

## Rejected trials

- Reducing the cleanup inlining threshold from 45 to 12 increased Mac arm64 carnet from 13,218,672 to 13,678,096 bytes. A threshold of 90 produced 13,181,024 bytes. Across ten alternating pairs, page-open and local-edit median paired instructions rose 0.213% and 0.201%. Local-edit minima rose 0.390%. The retained threshold is 45.
- With the metadata changes, thresholds of 72 and 112 produced 13,167,440 and 13,160,864 bytes before final name shortening. Text grew 1,600 and 2,560 bytes respectively. With final names, threshold 112 produced 13,147,824 bytes, **8,240 below cargo best**. Across 5 complete pairs of the threshold-112 instrumented trial before name shortening, the per-scenario changes in minima were -0.144%, +0.322%, -1.089%, +0.144%, +0.135%, +0.293%, +1.186% in table order. Its median paired changes were -0.347%, +0.381%, -0.873%, +0.215%, -0.079%, +0.281%, +0.002%. The trial remains excluded pending a passing runtime gate.
- Localizing statics across object formats produced a native Mac file 80 bytes larger than baseline. The retained version applies to whole-program MinGW output only. A suffix-sharing trial for constant data produced no native Mac file saving.

## Three remaining size leads

1. Rank repeated cold serde and Loro instruction sequences by total linked bytes and call-site frequency. Try sharing the largest cold sequences first. Windows text accounts for more than the entire remaining file gap.
2. Charge inlining decisions for callee bodies and exception tables that survive linker folding. Measure candidate call sites against each of the seven operations. The global threshold experiments traded bytes for extra work on short interactions.
3. Use the x86 one-bit shift/rotate opcode when the encoded count is one. Disassembly found 4,349 eligible encodings in the final Windows executable, each one byte longer than the implicit-one form. Some come from dependencies. Measure the affected Forge-owned sites on all three x64 targets, including instruction alignment and unwind offsets.

## Reproduction

Build baseline and final in separate private target directories. Use the same source path, target triple and linker for both. Invoke `bench/cargo_vs_forge.py --runs 3 --input "$S/big.rs" --work "$D/cvf"` with the corresponding compiler selected. Build the native Mac carnet with the cycle harness in `$S/carnet/bench.sh`. On Windows, stage sources, registry, store, temporary directory and build target under the private branch's `carnet-w`. Run `forge.exe bench --no-run -j 12 -p carnet-bench --bench perf --target x86_64-pc-windows-gnu`. For the reference, use Cargo with the bench profile set to fat LTO and one codegen unit and `-Ctarget-cpu=native`. Read the actual executable path Cargo prints.

Run `scripts/windows/test-x64.ps1 -Suite All`, the FFI, Rust ABI and workload scripts, and `bench/windows/measure.c` on the physical PC. Cap each Cargo invocation at 12 jobs, including the workload script’s build and install commands. On each Linux target run `scripts/linux/test-e2e.sh`, `scripts/linux/compare.py --dir tests/rust --opt 0` and `--opt 3`, plus `tests/run_unwind.sh`. On Intel macOS run `FORGE_TEST_TRIPLE=x86_64-apple-darwin cargo +nightly test --release -p forge`.
