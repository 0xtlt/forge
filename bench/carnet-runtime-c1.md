# Runtime comparison, November 20

Forge beat cargo best on both native macOS arm64 workloads and both Linux arm64 workloads. Several carnet scenarios and two translated x86 workloads still trail cargo best. The physical Windows PC became unavailable before the final revision could be tested.

The baseline is `adf9732`. The implementation ends at `961f1fc`. The compiler lowers exact pointer differences with shifts and multiplication, forwards packed vector inputs, carries an initialized stack counter through a guarded loop and inlines copies of up to eight bytes into a newly allocated buffer. The x86 emitter reuses adjacent AVX2 results and logical flags.

A fresh build from the committed source reproduced the measured macOS arm64 realworld and synbench executables byte for byte. Of the eight Mac and Linux realworld and synbench comparisons, only the two arm64 synbench executables were smaller than cargo best.

## Realworld and synbench

Each group of three numbers is **cargo best / baseline Forge / optimized Forge**. Executable sizes are bytes. The macOS arm64 runs measured process cycles with `/usr/bin/time -l`, taking independent minima over 31 randomized interleaved rounds for realworld and nine for synbench. The other Mac and Linux runs measured process user plus system CPU time, taking the minimum over 11 randomized interleaved rounds. Each runner checked stdout against cargo best.

| Target | Workload | Runtime, best / baseline / optimized | Executable bytes, best / baseline / optimized |
|---|---|---:|---:|
| macOS arm64 | realworld | 36.506 / 33.362 / 33.008 Mcycles | 1,564,544 / 1,676,848 / 1,676,752 |
| macOS arm64 | synbench | 1,263.666 / 977.465 / 985.441 Mcycles | 1,079,120 / 1,072,160 / 1,072,160 |
| macOS x86-64, Rosetta | realworld | 29.248 / 29.497 / 29.180 ms | 1,734,416 / 2,205,480 / 2,205,480 |
| macOS x86-64, Rosetta | synbench | 907.271 / 1,006.154 / 990.109 ms | 1,120,600 / 1,438,488 / 1,438,488 |
| Linux arm64, Docker | realworld | 10.353 / 9.617 / 9.692 ms | 1,925,240 / 2,003,552 / 2,003,440 |
| Linux arm64, Docker | synbench | 385.194 / 317.670 / 313.374 ms | 1,221,072 / 1,215,848 / 1,215,848 |
| Linux x86-64, Docker translation | realworld | 47.939 / 55.926 / 50.825 ms | 1,989,472 / 2,296,544 / 2,280,128 |
| Linux x86-64, Docker translation | synbench | 576.755 / 539.518 / 496.204 ms | 1,212,152 / 1,300,080 / 1,300,080 |

Cargo best used fat LTO and one codegen unit. The native arm64 measurements used `target-cpu=native`. The cross-compiled x86 comparisons used `target-cpu=x86-64-v2` for LLVM on the translated CPUs. In the separate standard macOS `cargo_vs_forge.py --runs 3` run, the cold-built final executables took 33.0 and 968.5 Mcycles against 36.2 and 1,293.4 for cargo best. The stock runner takes seven runtime samples per binary. Native interleaved instruction counts fell from 178.550 to 177.848 million for realworld and from 4.021 to 4.004 billion for synbench.

## Carnet on macOS arm64

The baseline executable was 13,277,088 bytes with 9,835,952 bytes of text. The optimized executable was 13,276,832 bytes with 9,834,800 bytes of text. Cargo best was 13,156,064 bytes with 8,525,632 bytes of text.

The wall-time columns give the minimum reported scenario median from three attempted interleaved rounds of `run-perf.sh`. That script accepts rows from completed invocations. The instruction columns come from a separate build that read the process-wide Darwin `ri_instructions` counter around each measured interval. Each value is the lower of two complete runs' medians. A third run timed out in sync for every binary and was excluded. The columns in each group are cargo best, baseline Forge and optimized Forge.

| Scenario | Wall time, best / baseline / optimized | Retired instructions, best / baseline / optimized |
|---|---:|---:|
| Open 5,000-block page | 23.91 / 44.96 / 84.78 ms | 404.689 / 406.594 / 407.965 M |
| Type in 10,000-character block, per key | 3.67 / 3.17 / 3.38 µs | 58,019 / 58,400 / 58,210 |
| Sync 1,000 updates | 13,325 / 10,041 / 15,938 ms | 125.755 / 124.500 / 125.387 G |
| Compact 1,000 updates | 43.27 / 42.06 / 31.84 ms | 376.281 / 387.120 / 383.334 M |
| Open 10,000-node design | 159.42 / 89.11 / 98.02 ms | 768.816 / 801.126 / 795.260 M |
| Import 1,000 design updates | 774.25 / 1,332.03 / 330.36 ms | 5.188 / 5.049 / 5.064 G |
| Edit one design node | 17.46 / 16.25 / 15.92 µs | 216,982 / 207,164 / 211,512 |

The complete instrumented processes used **133.364 / 122.796 / 133.567 Gcycles** and **439.023 / 410.184 / 441.494 G instructions**, as independent minima. Work performed by the Tokio replicas varied across rounds. A 60-second sync timeout caused `cyc.sh` to report a partial cargo-best process at 82.477 Gcycles. That result cannot serve as the whole-benchmark reference. The uninstrumented script reported 140.896 Gcycles for baseline and 130.370 Gcycles for optimized Forge, without recording completion for individual samples.

A separate uninstrumented rerun checked for seven scenario rows before admitting a process to the comparison. For cargo best / baseline Forge / optimized Forge, 1 / 2 / 2 complete runs gave **149.388 / 142.621 / 136.669 Gcycles** and **446.872 / 445.605 / 413.607 G instructions** as independent minima. The other attempted runs that hit a timeout were discarded.

On the design-open path the postcard visitor carries the output length in a register across byte copies. The measured design-open instruction count fell 0.73% against baseline. The whole benchmark and every individual scenario have yet to show a consistent win against cargo best.

## Carnet on the other Mac and Linux targets

Each cell gives cargo best / baseline Forge / optimized Forge. Times are the minimum reported median across complete runs. The shared host was compiling other targets during these runs. A dash marks a build or full run that did not finish before the cutoff.

| Scenario | macOS x86-64 | Linux arm64 | Linux x86-64 |
|---|---:|---:|---:|
| Open page (ms) | — / — / 349.55 | — / — / 51.74 | — / — / 63.32 |
| Type, per key (µs) | — / — / 9.08 | — / — / 3.88 | — / — / 4.83 |
| Sync (ms) | — / — / 38,148.51 | — / — / 17,565.74 | — / — / 25,341.65 |
| Compact (ms) | — / — / 102.11 | — / — / 228.15 | — / — / 472.29 |
| Open design (ms) | — / — / 652.16 | — / — / 116.94 | — / — / 130.24 |
| Import design updates (ms) | — / — / 2,942.67 | — / — / 778.78 | — / — / 1,152.79 |
| Edit design node (µs) | — / — / 50.21 | — / — / 19.25 | — / — / 29.96 |
| Complete runs | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| Executable bytes | — / 19,972,424 / 19,972,424 | — / — / 14,876,280 | — / — / 17,912,184 |

Under Rosetta, one baseline run returned a missing Loro tree ID and two optimized runs exceeded the 60-second sync deadline. These failed runs are excluded. Full carnet parity on Rosetta remains unverified. The additional Rosetta run used Tokio’s default worker count. Both Linux architectures completed all seven scenarios, with some timings above the application’s budgets.

## Windows x64 on the physical PC

The table reports the last paired measurement of both workloads with packed AVX2 result reuse. The guarded-counter, short-copy and x86 bit-scan changes were absent from that build. The three columns in each group are cargo best, baseline Forge and this measured intermediate. Each workload ran 31 interleaved rounds with a fixed shuffle seed per round. Both workloads produced identical stdout.

| Workload | Minimum process Mcycles | Executable bytes |
|---|---:|---:|
| realworld | 102.040 / 103.496 / 102.844 | 1,776,470 / 2,794,258 / 2,767,705 |
| synbench | 3,414.023 / 2,617.402 / 2,617.466 | 1,223,374 / 1,817,968 / 1,817,456 |

A later build added the bit-scan and flags changes. Under concurrent load, 61 interleaved realworld runs gave 106.071 / 109.549 / 109.539 Mcycles. Its executable was 2,766,169 bytes. The earlier AVX2 build took 107.086 Mcycles in the same run. The measurements establish a smaller binary and a faster scan. They do not establish a whole-program Windows win.

| Realworld phase, min of 24 thread samples | Cargo best Mcycles | Baseline Forge | With bit-scan and flags changes |
|---|---:|---:|---:|
| Compile regex | 6.73 | 6.55 | 6.63 |
| Scan | 2.59 | 3.59 | 3.09 |
| Build records | 17.67 | 18.19 | 17.89 |
| Serialize JSON | 12.59 | 13.37 | 12.34 |
| Parse JSON | 27.08 | 26.70 | 26.89 |
| Compare and print | 3.35 | 3.38 | 2.87 |
| Drop allocations | 16.71 | 17.95 | 16.29 |

The Windows SSH agent subsequently failed to sign the login key. Final parity, final measurements and cleanup of the remote `agents\forge\loop-c1-p3` directory remain outstanding.

## Output and unwinding checks

* The touched crates passed debug and release tests. The new nonzero bit-scan encodings matched the system assembler. Forge's 98 end-to-end tests passed on Apple and Linux arm64 and x86-64.
* All 24 Rust fixtures matched LLVM at O0 and O3 on both macOS targets. All 24 matched on Linux arm64, including the inline-assembly fixture compiled with `+crc`. On Linux x86-64, 23 matched. Stock LLVM's Linux x86-64 standard library lacks `AtomicU128` and `AtomicI128`, including with `+cmpxchg16b`.
* Both Linux architectures passed all 40 unwind comparisons at O0 through O3. The Windows `test-x64 -Suite All` run passed 68 fixture and unwind comparisons on `f35fe11`.
* The benchmark output was `6000 1568894 20000 true` for realworld and `items=3314 fns=1701 tokens_len=3416067` for synbench across the measured compilers. Carnet prints timing-dependent output. Its seven scenario completions are checked separately from the timing values.

On macOS arm64, disassembly of `proc_macro2::Ident`'s `ToTokens::to_tokens` implementation counted 89 instructions for cargo best, 135 for baseline Forge and 136 for optimized Forge. This particular function still expands the short identifier copy, even though the complete synbench process retires fewer instructions.

## Experiments left out

| Trial | Measurement and decision |
|---|---|
| Carry stack fields through arbitrary guarded loops | The carnet executable grew 395,488 bytes over baseline. Requiring a known incoming value and a final increment store retained the postcard visitor improvement. |
| Propagate branch facts more broadly | The carnet executable grew 378,304 bytes. |
| Expand the medium byte-copy cases | The carnet executable grew 66,464 bytes. A separate broad stack-loop rotation trial grew its text by 1,280 bytes. |
| Split AVX2 operations into SSE instructions | Physical Windows realworld took 177.86 Mcycles against 174.25 for the control in the same loaded session. |
| Relax alignment through larger fixed copies, or specialize the Windows allocator | Broader alignment relaxation added 1,024 bytes to the Windows realworld executable. The allocator experiment lost access to the PC before it could be verified and was removed. |

## Remaining runtime leads

1. **Carnet sync.** The Loro operation replay loop accounted for 588 leaf samples. Compare its scan and the KV merge iterator with LLVM on a fixed update stream. The async driver can change how many snapshots it processes when the scheduler changes.
2. **Windows realworld.** Track a packed YMM value through register moves and loop backedges in the regex DFA and memmem paths. The measured implementation reuses the value inside an uninterrupted run. The scan still takes 3.09 Mcycles against 2.59 for cargo best.
3. **Carnet design open.** The postcard visitor now keeps the output length in a register. It still updates one byte at a time and reloads the source cursor or buffer capacity across the slow path. Measure those operations against a bulk copy with the same bounds and growth behavior.
