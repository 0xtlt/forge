# Cycle 4 Carnet verification

**Selection.** Keep the build cache in `4c98fa4`. Select zero size commits. The full stack saved 332,040 bytes on Windows and raised design-import cycles by 1.983% across six interleaved pairs. Every measured size configuration missed the +0.5% gate on at least one platform.

On the quiet Windows PC, three interleaved cold pairs gave a 1.04% wall-time increase and a 0.89% CPU increase. Reverting the cache failed to make cold builds consistently faster and increased minimum edit CPU from 16.188 to 18.547 s.

## Quiet-PC cold builds

The native Windows x64 GNU PC used the pinned 13 November nightly, 12 Cargo jobs, a pre-fetched private Cargo home shared by both compilers, and `--locked --offline`. Before each cold build the runner removed the target, Forge store and Forge home. Source, compiler installation, output and temp paths were fixed. The old compiler retained its release symbols and the new compiler used the project's release packaging. Each cold build was followed by a no-op and the same final-crate literal edit. `bench/windows/measure.c` timed wall and process-tree CPU. PE timestamp insertion was disabled for this build-time experiment.

| Pair | Order | ec72ad6 wall (s) | 110f62b wall (s) | ec72ad6 CPU (s) | 110f62b CPU (s) |
|---|---|---:|---:|---:|---:|
| 1 | old, new | 143.890 | 145.912 | 1103.688 | 1113.500 |
| 2 | new, old | 143.548 | 145.044 | 1108.234 | 1116.594 |
| 3 | old, new | 143.775 | 145.250 | 1104.891 | 1119.031 |

The cold minima increased by **1.496 s wall (+1.04%)** and **9.812 s CPU (+0.89%)**. The median paired increases were 1.496 s wall and 9.812 s CPU. All three wall differences were positive. The earlier 189.501 to 223.149 s increase on the loaded PC was substantially larger.

The carnet no-op minima were 1.684 to 1.602 s wall and 1.641 to 1.609 s CPU. Edit minima were 7.956 to 7.824 s wall and 18.203 to 15.094 s CPU. The complete 20,273,137-byte files had the same size in both modes. After clearing the PE checksum, all six paired cold and edited images had matching SHA-256 hashes up to the COFF symbol table. This comparison excludes the COFF symbols and strings.

## Runtime measurement

All variants in each sweep used the same bench source, dependency versions, paths and toolchain. The ordinary executable supplied the file sizes. A separate build bracketed the seven original operations with process counters, kept both Tokio workers and used a 180-second sync watchdog. Carnet checked its original workload invariants, including equality between the reader and writer after all 1,000 design updates. One measurement is the scenario median within a process. Each percentage compares the lowest of those medians for two variants across completed interleaved rounds. The variant order reversed each round. Each process had its own results directory.

### macOS

The baseline was `110f62b`. The test compilers added the code-generation changes through the indicated commit to that base. Both macOS sweeps measured process-wide retired host instructions with `proc_pid_rusage`. Intel binaries ran under Rosetta with whole-program Forge code generation enabled.

| Scenario | Arm64 baseline | Literal pools | Full stack | Rosetta baseline | Compact encoding | Through register reuse | Full stack |
|---|---:|---:|---:|---:|---:|---:|---:|
| Page open | 404,580,596 | -0.482% | -0.499% | 990,551,286 | -0.636% | -0.252% | -0.262% |
| Typing | 57,451 | +0.084% | -0.068% | 114,083 | +3.361% | -0.257% | -1.530% |
| Sync | 116,630,518,348 | -0.736% | -0.440% | 246,684,231,459 | +0.524% | -0.337% | +0.378% |
| Compaction | 385,756,255 | -0.411% | -0.435% | 885,129,391 | +0.020% | +0.140% | +0.207% |
| Design open | 798,512,872 | -0.705% | -0.811% | 1,829,486,835 | -0.253% | -0.260% | -0.161% |
| Design import | 5,048,806,527 | -2.390% | -2.557% | 9,235,320,115 | +0.084% | -0.078% | +0.163% |
| Local edit | 204,576 | +1.655% | +0.106% | 523,703 | -0.179% | -0.035% | +0.184% |

Both series completed seven rounds. The full stack met the +0.5% limit on both Macs. The earlier +3.113% Rosetta sync result measured +0.378% in this series. On arm64 the literal pools alone exceeded the limit on local edit. A separate eight-pair comparison of cleanup inlining alone measured +0.525% on typing. On Intel the compact encodings alone exceeded the limit on typing and sync. The two Win64 frame and padding changes together produced a byte-identical Intel Mac benchmark to the baseline. In eight further Rosetta pairs, their largest difference was +0.259%. Cleanup inlining alone increased Rosetta typing by 0.893%.

On arm64, the baseline, padding-only and register-reuse prefix benchmarks had identical full-file SHA-256 hashes. Sixteen alternating rounds of these identical binaries gave sync changes of +0.662% and +0.505% respectively. Even identical code can cross the stated gate on this concurrent scenario.

### Ordinary Mac executable sizes

| Target | Baseline bytes | Through register reuse | Full stack | Full-stack bytes saved |
|---|---:|---:|---:|---:|
| aarch64 | 13,172,208 | — | 13,129,056 | 43,152 |
| x86_64 | 15,880,496 | 15,831,344 | 15,799,248 | 81,248 |


## Mac build-cache comparison

Three alternating rounds used an empty store, target and home for each cold build. Each build was followed by a final-crate literal edit. The current cache writes the selected dependency IR. A trial stored the byte ranges of omitted bodies and a digest of the source module, then reconstructed the selection from the original sidecars. Another compiler reverted only `4c98fa4`. All nine cold executables had the same full-file SHA-256, as did all nine edited executables. The first round shared the host with other compiler builds.

| Compiler | Cold min wall (s) | Cold min CPU (s) | Edit min wall (s) | Edit min CPU (s) |
|---|---:|---:|---:|---:|
| Current cache | 40.51 | 374.12 | 2.47 | 5.55 |
| Revert `4c98fa4` | 41.43 | 389.09 | 2.41 | 6.02 |
| Reconstruct from ranges | 38.92 | 373.68 | 2.47 | 6.03 |

The range trial saved 1.59 s minimum cold wall on this Mac. Minimum edit CPU increased by 0.48 s (+8.6%). It was set aside.

## Windows cache ablation

Three additional alternating pairs compared `110f62b` with an exact reversion of `4c98fa4` on that base. All other source changes and release packaging were common. The same offline build, source paths and edit were used.

| Pair | Order | Revert wall (s) | Current wall (s) | Revert CPU (s) | Current CPU (s) |
|---|---|---:|---:|---:|---:|
| 1 | revert, current | 171.443 | 170.987 | 1154.672 | 1276.516 |
| 2 | current, revert | 160.290 | 153.792 | 1221.719 | 1174.656 |
| 3 | revert, current | 152.687 | 180.873 | 1179.453 | 1246.391 |

Cold minima were 152.687 s wall / 1154.672 s CPU for the revert and 153.792 / 1174.656 s for the current cache. The revert was slower on wall in the first two pairs and faster by 28.187 s in the third. The median paired change from current to revert was +0.456 s wall. Edit minima were 8.503 / 18.547 s for the revert and 8.356 / 16.188 s for current. The current cache used less edit CPU in every pair. Its final bundle occupied 71,875,843 bytes.

A fourth adjacent baseline comparison during this later interval reversed direction. The current compiler took 180.873 s wall / 1246.391 s CPU and the following `ec72ad6` build took 210.204 / 1358.469 s. The same baseline had taken 143.548 s wall in the quiet series. This variation and the isolated revert results leave the cause of the small quiet-series difference unresolved. The verification branch keeps the cache and its measured edit benefit.

An independent native Windows comparison checked the IR parser and printer changed earlier in P1. The three largest sidecars belonged to carnet-server, loro-internal and esquisse-render. Across four alternating pairs per file, the sum of the per-file CPU minima for parsing fell from 2.2500 to 2.2031 s. Printing fell from 1.1719 to 0.9375 s. Every printed file's SHA-256 matched across compilers. Neither operation showed a CPU increase on these inputs.

Across seven more interleaved realworld no-op pairs, current and revert minima were 102.59 and 101.39 ms wall. Both used 78.125 ms minimum process-tree CPU. Their realworld stdout hashes both began with `a6eb2ed7`, matching the prior LLVM reference.

## Fixture checks

The cumulative x86 compiler through `c9d2015` passed release tests for the touched backend and optimizer crates, the driver and the rustc plugin. It matched LLVM stdout and exit status for all 24 standalone Rust programs at O0 and O3 on both Macs and both glibc Linux targets. The Linux arm64 inline-assembly fixture used its required CRC feature. The x64 Linux atomic128 fixture used a CX16 target specification with 128-bit atomics, rebuilt standard libraries and libatomic. Both Linux end-to-end suites, both 40-case Linux unwind runs and the Intel Mac end-to-end suite passed. The exact cache-revert trial separately passed both the Forge Cargo and lazy-library integration suites.

The standalone padding change passed the same Mac and Linux fixture, release, end-to-end and unwind checks as the register-reuse prefix. Both Linux workloads matched LLVM stdout. On x86_64 Linux, adding the prefix reduced realworld from 2,253,568 to 2,249,472 bytes and kept synbench at 1,278,064 bytes. On arm64 Linux, realworld stayed at 1,997,560 bytes and synbench at 1,214,416 bytes.

## Native Windows runtime bisection

The first five candidates are successive prefixes of the size branch on `110f62b`. The AArch64 literal pool changes only the AArch64 emitter and is included in the full stack. The last column applies the Win64 padding change alone. The seven original scenarios used process cycles from `QueryProcessCycleTime`, with `bench/windows/measure.c` wrapping each executable. The size and runtime builds used default Forge flags. Timestamp suppression was confined to the separate build-time experiment.

The compact-only and compact-plus-padding stages already missed the Intel Mac gate. They stopped at four full Windows rounds under the deadline. The other columns continued with their common baseline. Percentages use only the rounds shared by each pair.

| Scenario | Baseline min (4) | Baseline min (all) | Compact | Add padding change | Add register reuse | Add home space | Full stack | Padding alone |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Page open | 226,395,782 | 226,395,782 | +0.979% | +0.392% | +0.733% | +0.608% | +0.038% | +1.668% |
| Typing | 80,325 | 78,021 | -8.606% | -3.279% | +0.420% | +0.420% | -1.268% | -8.862% |
| Sync | 67,464,978,712 | 67,464,978,712 | -2.730% | -1.067% | -0.577% | -0.769% | -0.315% | -0.808% |
| Compaction | 282,545,488 | 282,545,488 | -1.430% | -1.614% | -1.595% | -2.550% | -1.395% | -1.412% |
| Design open | 503,489,340 | 503,489,340 | +1.784% | +0.870% | +1.577% | +0.755% | +0.701% | +2.347% |
| Design import | 3,478,857,867 | 3,478,857,867 | -0.868% | -0.909% | -0.633% | +1.685% | +1.983% | +0.664% |
| Local edit | 204,434 | 203,775 | +1.287% | +2.898% | +0.323% | -0.162% | -1.939% | +0.808% |

| Compared with preceding stage | Complete pairs | Import change of minima | Median paired import change | Ordinary executable bytes | Bytes saved vs baseline |
|---|---:|---:|---:|---:|---:|
| Baseline | — | — | — | 19,787,413 | 0 |
| `181b4ba` | 4 | -0.868% | -0.273% | 19,772,565 | 14,848 |
| `42279c5` | 4 | -0.041% | +0.650% | 19,624,085 | 163,328 |
| `c9d2015` | 4 | +0.278% | +0.066% | 19,575,553 | 211,860 |
| `1381b39` | 6 | +2.333% | +2.664% | 19,490,703 | 296,710 |
| `f4e7206` | 6 | +0.293% | +0.830% | 19,455,373 | 332,040 |
| `42279c5 alone` | 6 | +0.664% | +0.870% | 19,638,933 | 148,480 |

Design-import process cycles in millions for each complete round, rounded to one decimal.

| Round | Baseline | Through register reuse | Add home space | Full stack |
|---:|---:|---:|---:|---:|
| 1 | 3,566.7 | 3,465.6 | 3,537.5 | 3,600.0 |
| 2 | 3,491.9 | 3,516.6 | 3,671.0 | 3,956.3 |
| 3 | 3,478.9 | 3,456.8 | 3,551.7 | 3,547.8 |
| 4 | 3,574.0 | 3,578.1 | 3,670.6 | 3,614.4 |
| 5 | 3,567.8 | 3,534.7 | 3,714.3 | 3,861.6 |
| 6 | 5,914.8 | 3,591.6 | 3,683.6 | 3,647.2 |

With the full size stack, the design-import minimum rose from 3,478,857,867 to 3,547,841,083 cycles (+1.983%, 6 interleaved pairs). The earlier result was +6.97%. Adding incoming home-space allocation in `1381b39` changed design import by +2.333% for the minima (+2.664% median of 6 paired changes). Adding cleanup inlining in `f4e7206` changed it by +0.293% for the minima (+0.830% median of 6 paired changes). The intervening AArch64 change has no x86 emitter effect.

Every Windows prefix and the padding-only build exceeded the +0.5% limit in at least one original scenario. The isolated AArch64 literal-pool change and cleanup inlining separately missed the Mac limit. No size change was selected. The Windows release executable therefore stays at 19,787,413 bytes, for 0 bytes saved. The search covered cumulative prefixes and the reported isolated variants, so other subsets remain unmeasured.

The retained Windows compiler passed O0/O3 smoke fixtures, C ABI and assembly object checks and mixed Rust ABI checks.

### Fixed design input

Across 6 further alternating rounds, all three prefixes used the same serialized 10,000-node snapshot and the same three streams of 1,000 remote updates. Each process verified that its reader and writer produced identical documents. These runs isolate the design workloads and are reported separately from the seven-scenario selection.

| Prefix | Design-import minimum cycles | Change vs previous minimum | Median paired change |
|---|---:|---:|---:|
| `c9d2015` | 3,527,415,843 | — | — |
| `1381b39` | 3,574,419,024 | +1.333% | +2.246% |
| `f4e7206` | 3,630,154,234 | +1.559% | -1.835% |

The home-space increment stayed above the +0.5% threshold on this fixed input (+1.333%).

Cleanup inlining raised the fixed-input minimum by 1.559% while the median paired change was -1.835%. Its direction is less consistent across comparisons than the home-space result.

## Remaining leads

1. Profile the home-space and cleanup-inlining steps across multiple serialized design snapshots. Compare the hottest frame accesses and inlined call sites on each snapshot.
2. Isolate the compact instruction forms on the Rosetta typing path. Compact encoding alone raised typing instructions by 3.361%, while the prefix with register reuse met the Intel Mac limit.
3. Attribute the small quiet-PC cold-build difference by timing the final link and cache writes separately, alternating the old compiler, current compiler and cache revert. The later control changed the wall-time ranking.
