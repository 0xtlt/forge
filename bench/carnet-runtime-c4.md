# Forge runtime measurements, cycle 4

Measured on November 22, 2026, against Forge `71b641d`. Commit `d99fdb7` retains the independent IEEE CRC lookup. Commit `3e63f98` reverts the Windows allocator trial `6ffbc3f` after repeated local-edit slowdowns. Unless a table labels the allocator trial explicitly, triplets give **cargo best / previous Forge / retained Forge**. Lower values are better. The Windows PC and the Mac host were shared during these runs.

The retained compiler beat cargo best in **18 of 45 runtime comparisons**. Windows x64 3/9, Mac arm64 6/9, Mac x64 (Rosetta) 2/9, Linux arm64 2/9, Linux x64 (emulated) 5/9. All 15 measured application executables and their code sections were equal in size or smaller than the previous Forge build.

## Application runtimes and sizes

Realworld and synbench used the minimum of 21 alternating-direction, interleaved runs on Windows, or 17 alternating-direction runs on each Unix platform. Windows and macOS report millions of process cycles. Linux reports milliseconds of user plus system CPU. Synbench parsed the same large Rust source in each comparison. Every measured binary produced the expected stdout.

| Platform | Workload | Minimum runtime | Executable bytes |
|---|---|---|---|
| Windows x64 | realworld | 106.29 / 110.98 / 110.63 | 1,778,006 / 2,259,857 / 2,259,857 |
| Windows x64 | synbench | 3,515.43 / 2,722.97 / 2,698.56 | 1,223,886 / 1,720,594 / 1,720,594 |
| Mac arm64 | realworld | 36.98 / 33.43 / 34.17 | 1,564,544 / 1,672,544 / 1,672,544 |
| Mac arm64 | synbench | 1,302.37 / 971.91 / 963.1 | 1,079,120 / 1,070,784 / 1,070,784 |
| Mac x64 (Rosetta) | realworld | 90.15 / 103.33 / 102.51 | 1,734,416 / 1,946,760 / 1,946,760 |
| Mac x64 (Rosetta) | synbench | 3,159.04 / 2,612.27 / 2,662.7 | 1,120,600 / 1,175,968 / 1,175,968 |
| Linux arm64 | realworld | 11.88 / 10.95 / 11.35 | 1,925,240 / 1,997,560 / 1,997,560 |
| Linux arm64 | synbench | 440.6 / 363.78 / 346.96 | 1,221,072 / 1,214,416 / 1,214,416 |
| Linux x64 (emulated) | realworld | 57.42 / 59.07 / 62.66 | 1,989,472 / 2,253,568 / 2,253,568 |
| Linux x64 (emulated) | synbench | 667.57 / 594.64 / 591.14 | 1,212,152 / 1,278,064 / 1,278,064 |

For both small workloads the executable code section is byte-identical between the previous and retained Forge builds on all five targets. Their timing differences measure run-to-run variation.

## Seven carnet scenarios

Each cell gives the lowest completed process median for each binary. Each process ran the original workload and checked the resulting documents. The counter build reads the counter around the original timed region. Windows previous and retained builds ran in alternating pairs. The cargo-best reference is the minimum across the completed rounds of the same reference executable, including the three-way comparison. The sample counts below give each denominator. Windows reports process cycles, macOS retired instructions, and Linux process CPU time. The Linux VM exposed software events only.

### Wall latency

| Scenario | Windows x64 | Mac arm64 | Mac x64 (Rosetta) | Linux arm64 | Linux x64 (emulated) |
|---|---|---|---|---|---|
| Page open (ms) | 77.09 / 80.19 / 73.91 | 36.53 / 39.53 / 34.63 | 81.88 / 77.57 / 87.81 | 47.55 / 49.74 / 51.61 | 69.45 / 54.39 / 51.03 |
| Typing (µs) | 6.3 / 7.5 / 7.2 | 4.62 / 3.71 / 3.79 | 6.92 / 7.29 / 7.21 | 3.75 / 3.88 / 4.08 | 5.08 / 4.88 / 4.71 |
| Sync (ms) | 14,892.49 / 18,885.62 / 17,944.26 | 11,915.67 / 26,828.88 / 13,788.62 | 26,200.12 / 21,935.05 / 25,984.42 | 13,722.71 / 13,850.02 / 18,213.29 | 23,423.78 / 20,019.07 / 17,722.35 |
| Compaction (ms) | 75.46 / 83.15 / 83.87 | 87.57 / 90.06 / 81.28 | 183.29 / 148.89 / 191.79 | 34.32 / 37.99 / 40.95 | 75.26 / 66.13 / 55.74 |
| Design open (ms) | 170.27 / 166.44 / 172.19 | 85.12 / 104.91 / 90.64 | 183.97 / 174.41 / 185.18 | 83.56 / 85.17 / 85.7 | 104.52 / 118.78 / 114.03 |
| Remote import (ms) | 1,228.4 / 1,122.63 / 1,146.72 | 488.03 / 694.21 / 500.48 | 737.85 / 846.19 / 904.61 | 599.71 / 608.34 / 628.44 | 838.26 / 981.79 / 1,024.45 |
| Local node edit (µs) | 37.6 / 43.3 / 42.8 | 20.12 / 20.21 / 19.79 | 43.88 / 44.17 / 46.21 | 19.12 / 19.71 / 20.79 | 27.25 / 29.62 / 30.58 |

Completed seven-scenario rounds in best / previous / retained order. Windows x64 10 / 3 / 3, Mac arm64 3 / 3 / 3, Mac x64 (Rosetta) 3 / 4 / 3, Linux arm64 3 / 2 / 2, Linux x64 (emulated) 3 / 5 / 6.

### Process counters

| Scenario | Windows x64 | Mac arm64 | Mac x64 (Rosetta) | Linux arm64 | Linux x64 (emulated) |
|---|---|---|---|---|---|
| Page open | 256.76 / 256.46 / 242.12 | 405.83 / 408.19 / 407.48 | 956.53 / 991.51 / 986.88 | 47.67 / 49.74 / 51.61 | 53.14 / 56.35 / 56.26 |
| Typing | 58.27 / 75.72 / 85.26 | 57.51 / 57.52 / 57.35 | 110.26 / 112 / 122.4 | 3.96 / 3.83 / 4.04 | 5.08 / 5.08 / 4.83 |
| Sync | 66,823.08 / 80,089.18 / 78,286.02 | 132,731.87 / 133,642.21 / 132,316.88 | 275,665.89 / 290,046.16 / 292,584.14 | 16,344.34 / 16,303.44 / 20,812.75 | 27,876.34 / 28,128.01 / 29,533.4 |
| Compaction | 268.85 / 295.85 / 294.58 | 376.02 / 386.57 / 386.12 | 846.09 / 881.79 / 882.31 | 33.99 / 34.94 / 38.4 | 72.65 / 61.67 / 70.41 |
| Design open | 546.12 / 551.14 / 550.45 | 769.6 / 801.56 / 800.95 | 1,778.54 / 1,870.28 / 1,876.48 | 83.56 / 85.16 / 85.7 | 104.52 / 130.58 / 113.99 |
| Remote import | 3,962.05 / 3,650.89 / 3,664.55 | 5,179.6 / 5,063.23 / 5,069.37 | 9,162.01 / 9,267.85 / 9,273.88 | 599.69 / 608.23 / 628.36 | 838.15 / 1,158.44 / 1,069.7 |
| Local node edit | 205.75 / 239.99 / 228.14 | 215.28 / 207.4 / 206.15 | 537.65 / 527.22 / 528.66 | 19.12 / 19.58 / 20.42 | 26.17 / 29.79 / 29.75 |

Typing and local edit use thousands of cycles or instructions on Windows and macOS, and microseconds of CPU on Linux. Other rows use millions of cycles or instructions, and milliseconds of CPU on Linux.

Completed seven-scenario rounds in best / previous / retained order. Windows x64 7 / 3 / 3, Mac arm64 3 / 3 / 3, Mac x64 (Rosetta) 3 / 3 / 3, Linux arm64 3 / 3 / 3, Linux x64 (emulated) 4 / 4 / 5.

The stock Rosetta executable hit its 60-second sync timeout under shared load. The Rosetta fallback used a 180-second timeout and monotonic wall timestamps. Linux wall results include ordinary runs and the auxiliary timestamps below. On Linux, auxiliary wall timestamps were accepted only when all recorded CPU medians reproduced the seven reported measurements exactly. A dash marks a missing completed run.

### Carnet binary size

| Platform | Executable bytes | Executable code bytes |
|---|---|---|
| Windows x64 | 16,716,365 / 19,783,305 / 19,783,293 | 11,337,648 / 14,494,576 / 14,494,576 |
| Mac arm64 | 13,156,064 / 13,172,208 / 13,172,208 | 8,525,632 / 9,834,480 / 9,834,480 |
| Mac x64 (Rosetta) | 14,059,808 / 15,880,496 / 15,880,496 | 9,998,672 / 12,688,144 / 12,688,144 |
| Linux arm64 | 14,223,800 / 14,524,424 / 14,524,424 | 8,525,896 / 10,038,592 / 10,038,592 |
| Linux x64 (emulated) | 15,124,096 / 17,194,888 / 17,194,888 | 10,099,381 / 12,890,257 / 12,890,257 |

## Windows diagnosis

The IEEE checksum rewrite computes the second table index directly from the original state. The two loads reuse the original 64-byte table. The retained Windows carnet file shrank by 12 bytes, with the same executable code size. The Windows checksum diagnostic used 21 interleaved runs per compiler and the Unix diagnostics used 17. The checksum diagnostic returned `97a1af75` in every compiler configuration.

| Software CRC workload | Unit | Previous Forge | Candidate | cargo best |
|---|---|---|---|---|
| Windows x64 | Mcycles | 340.54 | 251.18 | 439.85 |
| Mac x64 | Mcycles | 409.93 | 290.35 | 421.43 |
| Linux arm64 | CPU ms | 113.80 | 84.47 | 135.06 |
| Linux x64 | CPU ms | 149.95 | 110.41 | 152.10 |

Mac arm64 already lowers this operation to hardware CRC. Its before and after samples were 79.63 and 80.30 Mcycles.

A linker wrapper traced two UTF-8 scans per keystroke in the native typing workload. Across 300 insertions the first call counted 1,545,150 bytes and the second counted 1,544,850. These match the post-insertion prefix and the prefix preceding the inserted byte in `edit_at_cursor`. Deferring the deletion-only prefix count in a diagnostic copy of the application reduced the median paired process-cycle ratio by 2.8% across 41 pairs. The timing harness checked the resulting block text on each run.

A separate sync diagnostic split the timed region into foreground edits, repeated full-document convergence checks, waiting for the next event, and draining pending updates. Wait time can include replay and storage work on other threads. Thread-cycle counters cover foreground edits and convergence checks only. These two builds used the original application logic.

| Compiler | Samples | Append ms | Convergence scans ms | Other event wait ms | Drain ms | Checks | Blocks visited | Scan thread Mcycles |
|---|---|---|---|---|---|---|---|---|
| best | 9 | 2,262.24 | 5,794.37 | 19,224.42 | 620.91 | 1,037 | 526,675 | 12,246.93 |
| base | 9 | 2,430.19 | 5,996.55 | 18,917.48 | 612.66 | 1,060 | 544,789 | 12,518.55 |

## Rejected trials

1. Reusing x86 compare-exchange flags removed the redundant compare, but the native Windows CAS diagnostic changed from 80.28 to 80.62 Mcycles. Linux x64 changed from 40.13 to 42.48 ms.
2. Sinking a proven read-only library call through single-predecessor branches left both UTF-8 scans intact. Tracing recorded the same call counts and byte lengths. Minimum typing cycles changed from 88,225 to 88,884 across 41 pairs.
3. The isolated C checksum prototype used 185.29 Mcycles with two tables and 142.87 Mcycles with a full byte table. Both enlarged the table compared with the retained 64-byte representation.

## Reverted Windows allocator trial

The trial specialized calls to the executable’s default system allocator when alignment was known to be at most 16. Custom allocators, dynamic allocator providers and over-aligned layouts retained the Rust entry points. The mixed-dylib test caught the need to check which module supplies the allocator shim.

The trial cut 273,488 executable code bytes in Windows carnet and won the pinned realworld comparison, 110.74 Mcycles versus 112.13 for previous Forge and 111.48 for cargo best. Local edits regressed in repeated application runs. The table in this section compares the reverted allocator trial with previous Forge. Short runs on this PC varied widely during concurrent work. The repeat tests below show both the best case and the median of within-round ratios. Ratios below 1 favor the candidate.

| Scenario | Ordering | Complete pairs | Minimum process Mcycles | Paired candidate / previous |
|---|---|---|---|---|
| Typing | alternating | 13 | 0.06 / 0.07 / 0.07 | 1.061 |
| Design open | alternating | 13 | 545.88 / 568.5 / 540.19 | 1.050 |
| Remote import | alternating | 13 | 4,422.62 / 3,912.98 / 3,914.85 | 1.000 |
| Local edit | alternating | 13 | 0.2 / 0.22 / 0.22 | 1.040 |
| Typing | pinned, shuffled | 21 | 0.06 / 0.07 / 0.06 | 0.947 |
| Design open | pinned, shuffled | 21 | 546.36 / 527.56 / 535.13 | 1.003 |
| Remote import | pinned, shuffled | 21 | 4,110.23 / 3,579.76 / 3,603.12 | 1.002 |
| Local edit | pinned, shuffled | 21 | 0.2 / 0.22 / 0.22 | 1.007 |

An additional 41 randomized, pinned rounds ran the complete typing scenario 20 times per process. Minimum process Mcycles were 558.27 / 609.13 / 604.46. The median paired allocator-trial / previous ratio was 0.984. This includes setup and text verification in addition to keystrokes.

## Parity and reproduction

The workspace suite passed 554 tests (five ignored). Release tests for the shipped optimizer, backend and compiler crates passed 402 tests (five ignored). The x86 Mac and both Linux end-to-end suites each passed 106 (one ignored). Windows matched LLVM for all 48 Rust abort-program builds and 20 unwind builds at O0/O3, across both FFI provider directions, and for Rust rlib and dylib providers. All 48 mixed System/global allocator layouts passed in the Windows allocator trials.

Each macOS target matched LLVM for all 24 Rust programs at O0 and O3. Each stock Linux target matched on 23 programs at each level. The arm64 inline assembly additionally required `+crc`. The x64 128-bit atomic program matched with a CX16 target specification, a rebuilt standard library and `libatomic`.

The three-round `bench/cargo_vs_forge.py` build and install workload ran on Mac arm64 with retained codegen and on native Windows with the allocator trial. The scratch harness used the worktree’s compiler, capped Windows builds at 12 jobs, and removed completed intermediate builds. Built and installed realworld output matched cargo. Synbench output matched for the shared input. The Windows workload script also passed both projects with the retained compiler.

For the seven scenarios, use the carnet `perf` bench and run each binary with `TOKIO_WORKER_THREADS=2`. The native Mac also ran the shared `run-perf.sh` harness. For the small suites, use `python3 bench/cargo_vs_forge.py --runs 3 --work <private-directory> --input <big.rs>`. The x64 Mac and Linux cargo-best cross builds used `x86-64-v2`, matching the existing cross-target benchmark convention. Linux x64 ran under emulation.

## Remaining leads

1. Isolate the Loro replay and SQLite phases inside the background event wait. The sync split measures the end-to-end wait and separately identifies the repeated full-document scans.
2. Profile `LoroText::to_string` and `LoroText::splice` inside typing. The verified redundant prefix scan accounts for only 2.8% in the application-source experiment.
3. Separate design-node mutation, commit, and synchronization in the local-edit timer. Compare those stages on one pinned Windows CPU before changing Win64 frame layout.
