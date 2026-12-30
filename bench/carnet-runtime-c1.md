# Runtime comparison, November 20

This historical note covers the carnet application and related compiler work. See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for the release comparisons.

Forge beat cargo best on both native macOS arm64 workloads and both Linux arm64 workloads. Several carnet scenarios and two translated x86 workloads still trail cargo best. The physical Windows PC became unavailable before the final revision could be tested.

The baseline is `adf9732`. The implementation ends at `961f1fc`. The compiler lowers exact pointer differences with shifts and multiplication, forwards packed vector inputs, carries an initialized stack counter through a guarded loop and inlines copies of up to eight bytes into a newly allocated buffer. The x86 emitter reuses adjacent AVX2 results and logical flags.

Each triplet reads **cargo best / baseline Forge / optimized Forge**. Cargo best used fat LTO and one codegen unit.
## Carnet on macOS arm64

The baseline executable was 13,277,088 bytes with 9,835,952 bytes of text. The optimized executable was 13,276,832 bytes with 9,834,800 bytes of text. Cargo best was 13,156,064 bytes with 8,525,632 bytes of text.

The wall-time columns give the minimum reported scenario median from three attempted interleaved rounds of `run-perf.sh`. That script accepts rows from completed invocations. The instruction columns come from a separate build that read the process-wide Darwin `ri_instructions` counter around each measured interval. Each value is the lower of two complete runs' medians. A third run timed out in sync for every binary and was excluded. The columns in each group are cargo best, baseline Forge and optimized Forge.

| Scenario | Wall time, best / baseline / optimized | Retired instructions, best / baseline / optimized |
|---|---:|---:|
| Open 5,000-block page | 23.91 / 44.96 / 84.78 ms | 404.689 / 406.594 / 407.965 M |
| Type in 10,000-character block, per key | 3.67 / 3.17 / 3.38 us | 58,019 / 58,400 / 58,210 |
| Sync 1,000 updates | 13,325 / 10,041 / 15,938 ms | 125.755 / 124.500 / 125.387 G |
| Compact 1,000 updates | 43.27 / 42.06 / 31.84 ms | 376.281 / 387.120 / 383.334 M |
| Open 10,000-node design | 159.42 / 89.11 / 98.02 ms | 768.816 / 801.126 / 795.260 M |
| Import 1,000 design updates | 774.25 / 1,332.03 / 330.36 ms | 5.188 / 5.049 / 5.064 G |
| Edit one design node | 17.46 / 16.25 / 15.92 us | 216,982 / 207,164 / 211,512 |

The complete instrumented processes used **133.364 / 122.796 / 133.567 Gcycles** and **439.023 / 410.184 / 441.494 G instructions**, as independent minima. Work performed by the Tokio replicas varied across rounds. A 60-second sync timeout caused `cyc.sh` to report a partial cargo-best process at 82.477 Gcycles. That result cannot serve as the whole-benchmark reference. The uninstrumented script reported 140.896 Gcycles for baseline and 130.370 Gcycles for optimized Forge, without recording completion for individual samples.

A separate uninstrumented rerun checked for seven scenario rows before admitting a process to the comparison. For cargo best / baseline Forge / optimized Forge, 1 / 2 / 2 complete runs gave **149.388 / 142.621 / 136.669 Gcycles** and **446.872 / 445.605 / 413.607 G instructions** as independent minima. The other attempted runs that hit a timeout were discarded.

On the design-open path the postcard visitor carries the output length in a register across byte copies. The measured design-open instruction count fell 0.73% against baseline. The whole benchmark and every individual scenario have yet to show a consistent win against cargo best.

## Carnet on the other Mac and Linux targets

Each cell gives cargo best / baseline Forge / optimized Forge. Times are the minimum reported median across complete runs. The shared host was compiling other targets during these runs. A dash marks a build or full run that did not finish before the cutoff.

| Scenario | macOS x86-64 | Linux arm64 | Linux x86-64 |
|---|---:|---:|---:|
| Open page (ms) | - / - / 349.55 | - / - / 51.74 | - / - / 63.32 |
| Type, per key (us) | - / - / 9.08 | - / - / 3.88 | - / - / 4.83 |
| Sync (ms) | - / - / 38,148.51 | - / - / 17,565.74 | - / - / 25,341.65 |
| Compact (ms) | - / - / 102.11 | - / - / 228.15 | - / - / 472.29 |
| Open design (ms) | - / - / 652.16 | - / - / 116.94 | - / - / 130.24 |
| Import design updates (ms) | - / - / 2,942.67 | - / - / 778.78 | - / - / 1,152.79 |
| Edit design node (us) | - / - / 50.21 | - / - / 19.25 | - / - / 29.96 |
| Complete runs | 0 / 0 / 1 | 0 / 0 / 1 | 0 / 0 / 1 |
| Executable bytes | - / 19,972,424 / 19,972,424 | - / - / 14,876,280 | - / - / 17,912,184 |

Under Rosetta, one baseline run returned a missing Loro tree ID and two optimized runs exceeded the 60-second sync deadline. These failed runs are excluded. Full carnet parity on Rosetta remains unverified. The additional Rosetta run used Tokio's default worker count. Both Linux architectures completed all seven scenarios, with some timings above the application's budgets.

## Output and unwinding checks

* The touched crates passed debug and release tests. The new nonzero bit-scan encodings matched the system assembler. Forge's 98 end-to-end tests passed on Apple and Linux arm64 and x86-64.
* All 24 Rust fixtures matched LLVM at O0 and O3 on both macOS targets. All 24 matched on Linux arm64, including the inline-assembly fixture compiled with `+crc`. On Linux x86-64, 23 matched. Stock LLVM's Linux x86-64 standard library lacks `AtomicU128` and `AtomicI128`, including with `+cmpxchg16b`.
* Both Linux architectures passed all 40 unwind comparisons at O0 through O3. The Windows `test-x64 -Suite All` run passed 68 fixture and unwind comparisons on `f35fe11`.

## Experiments left out

| Trial | Measurement and decision |
|---|---|
| Carry stack fields through arbitrary guarded loops | The carnet executable grew 395,488 bytes over baseline. Requiring a known incoming value and a final increment store retained the postcard visitor improvement. |
| Propagate branch facts more broadly | The carnet executable grew 378,304 bytes. |
| Expand the medium byte-copy cases | The carnet executable grew 66,464 bytes. A separate broad stack-loop rotation trial grew its text by 1,280 bytes. |

## Remaining runtime leads

1. **Carnet sync.** The Loro operation replay loop accounted for 588 leaf samples. Compare its scan and the KV merge iterator with LLVM on a fixed update stream. The async driver can change how many snapshots it processes when the scheduler changes.
2. **Carnet design open.** The postcard visitor now keeps the output length in a register. It still updates one byte at a time and reloads the source cursor or buffer capacity across the slow path. Measure those operations against a bulk copy with the same bounds and growth behavior.
