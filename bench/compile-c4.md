# Cycle 4 compile times

The starting compiler was `16c6203`. The final compiler was `4c98fa4`. Measurements ran on 21 November 2026 on a shared Apple Silicon Mac and a native Windows x64 GNU PC.

Across paired carnet edits, median CPU fell by 0.803 s on macOS and 2.219 s on Windows. Windows realworld no-op wall time reached Cargo’s 101 ms minimum. Windows carnet cold builds used more CPU in all three pairs, with a median increase of 35.062 s.

## The suspected Mac regression

Twelve alternating pairs of carnet edits compared `3e5c22c` with `16c6203` before the cycle 4 changes. Both reached **2.795 s** wall. Minimum process-tree CPU moved from **6.386 to 6.335 s**. The median paired changes were −0.607 s wall and −0.183 s CPU. The corresponding unchanged builds took 0.305/0.303 and 0.300/0.304 s wall/CPU. The equal minima and faster paired median leave the earlier 3.28 to 6.07 s wall result consistent with host contention. The two historical versions contain other code-generation changes.

## Changes and isolated measurements

- **Large whole-program links.** For more than 64 MiB of dependency IR, an edit can reuse the text selected by the previous reachability walk. The store binds the ordered dependency identities, compiler, program, and executable's declared function, data and assembly names. The prefetch thread checks the file and its checksum. Parsing starts when the executable's roots match. A mismatch or damaged file takes the normal dependency path. The compressed blocks retain the original module order, private names, assembly symbols and optimization levels. The budget is 256 MiB per bundle, and store GC includes it in the size limit. The Mac carnet bundle occupied about 68 MiB.
- **IR parsing and printing.** Printed SSA names such as `v42` use an indexed lookup bounded by the function's token count. Sparse and hand-written names retain their original spelling and lookup semantics. The printer emits signatures, attributes, symbols, offsets and escaped data into its destination buffer. On the five largest staged Mac carnet sidecars, the parser change reduced total command instructions from 21.606 to 21.175 billion and parsing CPU from 1.458 to 1.347 s. In a separate set of paired runs the printer change reduced total command instructions from 21.213 to 19.837 billion and printing CPU from 0.525 to 0.394 s. Each sum uses the minimum of four alternating `forge-opt --example ltoio` runs per input. Every corresponding printed IR digest matched.
- **Windows startup.** The GNU target's rustc supports only `off` for split debuginfo. The release packaging script uses GNU objcopy to place DWARF alongside the driver and backend, with GNU debug links. The original backend was 45,092,137 bytes. Packaging the same binary reduced it to 11,818,212 bytes. Streaming BLAKE3 over that DLL took 38.882 ms before and 9.544 ms after, minimum of 14 alternating measurements after two warm-ups. Twelve corresponding realworld builds with the same compiler isolated the packaging effect. The no-op fell from 116.6 to 97.4 ms, the literal edit from 958.5 to 928.2 ms, and all edited executable digests matched. GDB found the detached DWARF, and `forge setup` installed byte-identical copies of both debug companions.
- **Discarded hash experiment.** Reading the original DLL into memory and hashing with four Rayon workers took 28.443 ms versus 30.297 ms streaming in one 14-run series. In the paired packaging experiment it took 44.181 versus 38.882 ms for the original DLL and 14.099 versus 9.544 ms for the smaller DLL. The driver retains streaming hashing.
- **Discarded speculative parsing.** A prototype parsed the saved blocks before the executable had supplied its roots. Twelve interleaved Mac carnet edits took 3.286/6.929 s on main and 2.916/5.869 s with the prototype. Its median paired CPU saving was 0.975 s. Checking roots before parsing saved 0.971 s median paired CPU in a separate 15-pair trial and avoids parsing discarded blocks when roots change.

## Full builds and edits

Each cell gives wall / process-tree CPU seconds, independent minima unless stated. Cold means an empty Cargo target and Forge store with registry sources available. The next invocation reuses the target. An edited build changes the same final-crate string in both variants. Per-variant targets, stores and homes are moved back to identical paths. The source and backend paths are fixed. The order reverses each pair. macOS uses 16 Cargo jobs, Windows uses 12. Windows compares the original release build with the packaged candidate. Cargo best uses fat LTO, one codegen unit and the native CPU.

| Host | Project | Build | Forge before | Forge after | Cargo | Cargo best |
|---|---|---|---:|---:|---:|---:|
| macOS arm64 | realworld | cold | 3.578 / 14.721 | 4.258 / 15.268 | 5.069 / 26.687 | 26.452 / 26.128 |
| macOS arm64 | realworld | no-op | 0.040 / 0.046 | 0.044 / 0.051 | 0.057 / 0.037 | 0.067 / 0.043 |
| macOS arm64 | realworld | edit | 0.465 / 0.694 | 0.548 / 0.695 | 1.312 / 1.052 | 51.854 / 8.747 |
| macOS arm64 | carnet | cold | 75.943 / 398.975 | 55.207 / 384.638 | 149.070 / 1030.572 | 333.352 / 762.849 |
| macOS arm64 | carnet | no-op | 0.273 / 0.278 | 0.272 / 0.276 | 0.389 / 0.325 | 0.553 / 0.354 |
| macOS arm64 | carnet | edit | 2.551 / 6.020 | 2.524 / 5.323 | 2.790 / 12.987 | 92.425 / 68.924 |
| Windows x64 | realworld | cold | 7.621 / 38.828 | 7.356 / 37.469 | 9.864 / 58.125 | 26.813 / 53.734 |
| Windows x64 | realworld | no-op | 0.120 / 0.094 | 0.101 / 0.078 | 0.101 / 0.078 | 0.082 / 0.062 |
| Windows x64 | realworld | edit | 0.983 / 1.188 | 0.998 / 1.172 | 1.525 / 2.062 | 15.829 / 15.594 |
| Windows x64 | carnet | cold | 189.501 / 1320.016 | 223.149 / 1368.047 | 317.024 / 2911.125 | 422.409 / 1817.469 |
| Windows x64 | carnet | no-op | 1.765 / 1.766 | 1.586 / 1.562 | 1.422 / 1.391 | 1.653 / 1.469 |
| Windows x64 | carnet | edit | 10.182 / 20.906 | 9.646 / 18.109 | 8.283 / 29.734 | 142.526 / 141.812 |

Sample counts below are cold / no-op / edit.

| Host | Project | Each Forge | Cargo | Cargo best |
|---|---|---:|---:|---:|
| macOS arm64 | realworld | 6/21/15 | 3/13/10 | 3/6/3 |
| macOS arm64 | carnet | 6/28/22 | 1/4/3 | 1/4/3 |
| Windows x64 | realworld | 5/29/24 | 1/4/3 | 1/4/3 |
| Windows x64 | carnet | 3/11/8 | 1/3/2 | 1/3/2 |

The small-project startup trace used a native shim to timestamp Cargo entry and exit, including one extra process launch. In the fastest of 13 Mac no-ops, the 33.8 ms total comprised 9.7 ms before the Cargo window, 23.2 ms in it and 1.0 ms after it. The fastest Windows trace under concurrent builds measured 283.5 ms total, comprising 64.7, 202.7 and 16.1 ms respectively. Cargo marked all 22 artifacts fresh on every measured invocation on both hosts. The packaging experiment above isolates the Windows backend fingerprint from the larger variation in Cargo time.

The median paired carnet edit change across 22 Mac pairs was −0.106 s wall and −0.803 s CPU. Across 8 Windows pairs it was +0.580 s wall and −2.219 s CPU. For a cold carnet build, the paired median was −22.641 s wall and −6.324 s CPU on Mac and +3.585 s wall and +35.062 s CPU on Windows. Both hosts also ran other workloads. An earlier three-pair Mac run with the implementation before the final budget adjustment measured 48.649/358.355 s before and 47.405/371.752 s after. These spreads limit conclusions about cold builds. All 3 Windows cold pairs used more CPU, by 8.188 to 65.609 s. The cache trades cold work for repeated edits with stable roots. Across 6 Mac realworld cold pairs, the minimum changed from 3.578 to 4.258 s. The paired median change was +0.517 s wall and +0.062 s CPU.

## Build, restore, install and test

The standard `bench/cargo_vs_forge.py --runs 3` workload used the supplied large Rust source. A warm store builds a fresh target from another source copy. These runs used the implementation before the final adjustment to the snapshot write budget. Neither small workload crosses the large-link threshold.

| Host and project | Cargo | Cargo best | Forge cold | Forge warm store |
|---|---:|---:|---:|---:|
| macOS realworld | 6.09 / 25.91 | 13.32 / 22.75 | 3.24 / 14.87 | 0.71 / 0.72 |
| macOS synbench | 4.80 / 16.20 | 12.42 / 12.29 | 1.91 / 4.38 | 0.43 / 0.42 |
| Windows realworld | 10.54 / 60.95 | 34.23 / 59.78 | 9.84 / 46.88 | 2.28 / 1.97 |
| Windows synbench | 12.21 / 38.84 | 38.17 / 39.61 | 8.52 / 16.36 | 2.53 / 1.47 |

On macOS a fresh realworld install took Cargo 4.94/25.68 s and Forge 2.68/14.94 s. Repeating the install took 0.13/0.06 and 0.06/0.04 s. On Windows the corresponding figures were 13.73/77.36 and 8.11/40.56 s cold, 0.24/0.16 and 0.13/0.12 s after building. Windows compiled and ran the 24 forge-ir tests in 20.05/61.69 s with Cargo and 12.73/34.03 s with Forge, then 0.20/0.20 and 0.17/0.14 s on the unchanged target.

## Output checks

- The 24 Rust corpus programs matched LLVM's observed output and exit status at O0 and O3 on macOS arm64, macOS x64 under Rosetta, and Linux arm64 and x64 in Docker. Linux arm64's inline-assembly fixture used CRC support. Linux x64's atomic128 fixture used CX16, a rebuilt standard library and libatomic. The four Unix end-to-end suites and the two Linux unwind suites passed. The stock Linux comparator's 23 direct programs used 3.62/3.25 s LLVM/Forge compiler CPU at O0 and 5.84/3.48 s at O3 on arm64. On x64 the figures were 2.96/2.79 and 6.19/3.75 s. Each sum covers one run on the Mac host and excludes container linker CPU.
- A two-crate fixture with a 23 MiB non-ASCII static exercised the 64 MiB decoded-IR threshold on macOS x64 and both Linux targets. Eight source variants per target covered changing which dependency function the executable referenced, changing and restoring its dependency bytes, and corrupting the cached checksum. The compiler replaced each damaged bundle. All 24 executable hashes matched their corresponding Forge baselines and all outputs matched LLVM. With stable roots, minimum host CPU across two edits went from 0.610 to 0.550 s on Mac x64, 0.559 to 0.509 s on Linux arm64 and 0.557 to 0.515 s on Linux x64. Linux wall moved from 1.603 to 1.664 s and 2.010 to 2.142 s respectively with Docker linking. The Linux linker ran inside Docker. Intel macOS used Cargo with the Forge plugin and whole-program mode explicitly enabled.
- The touched crates passed their unit tests. The Forge Cargo front-end and lazy-library integration suites passed. Windows passed 68 abort and unwind comparisons against LLVM at O0/O3 and the C FFI, Rust ABI and build/install checks.

The additional Linux whole-program integration script passed on arm64. On x64 its size assertion failed on both revisions. At both revisions the whole-program binary was 462,304 bytes and the plain Forge binary was 458,752 bytes. All three baseline/candidate binary pairs in this fixture, including LLVM, were byte-identical. The x64 fixture's output and exit status agreed across all three modes.

The 192 Unix and 48 native Windows O0/O3 corpus executables matched the baseline byte for byte. Windows links disabled PE timestamp insertion. All five native Windows carnet replays using the same dependency files matched the baseline's full-file SHA-256. A cold final-rustc replay took 15.975/46.562 s before and 15.771/47.609 s after. Across four edits the minima were 6.958/17.422 and 6.816/15.406 s. The median paired changes were +0.106 s wall and −1.867 s CPU.

All 6 native Mac cold pairs and 22 literal-edit pairs produced identical executable SHA-256 digests. Another 10 Mac edit pairs exercised changing the set of referenced symbols. The candidate recorded 2 distinct root digests and all corresponding executables matched. The 5 edits that changed roots had a paired median of +2.874 s wall and +0.771 s CPU. The 4 subsequent edits that kept the previous roots had a paired median of −2.446 s wall and −0.840 s CPU. Replaying the same final rustc command against fixed dependency files matched full hashes for one cold link, four edits with stable roots and one edit that changed roots. On the four stable edits, minimum retired instructions went from 55.698 to 47.866 billion. Minimum wall/CPU went from 2.327/5.896 to 2.288/5.108 s. The cold pair took 138.173 and 141.533 billion instructions. The changed-root pair took 140.660 and 145.194 billion. In this replay the first stable edit recovered the extra instructions spent writing the bundle on the cold link.

Independent clean Windows carnet builds produced different full-file hashes. For the 10 cold and edit pairs with image digests, bytes preceding the COFF symbol table matched after clearing the four-byte PE checksum. The symbol table started at byte 16,830,464. The final edit had 12 COFF string-table names unique to each side. All 24 included a rustc temporary name. They referred to native imports from dependencies including getrandom, parking_lot_core and windows-sys.

## Repeating the comparison

Build both revisions with the same nightly, separate target directories and `cargo +nightly build --release -p forge-tool -p rustc_codegen_forge`. On native macOS the existing `bench/carnet_rebuild.py` accepts the locked carnet checkout, both release directories, the target triple, a private working directory, and the number of cold/edit rounds. For longer edit-only runs, retain a separate target, store and Forge home per revision. Move them to the same three live paths before timing each invocation. Keep the realworld and carnet source paths fixed and alternate the order. On Windows use hard links for the selected driver and DLL so copying binaries does not introduce a fresh file scan into every sample.

The measured carnet command was `forge bench -p carnet-bench --bench perf --no-run --locked --target <triple> -j <jobs>`. For a no-op repeat the command with the same source. For an edit change the digits in the bench's budget message and hash the emitted executable. For Windows set `RUSTFLAGS=-Clink-arg=-Wl,--no-insert-timestamp` and use the Job accounting wrapper from `bench/windows/measure.c`. To check full PE reproducibility, replay the final rustc response file for both compilers against the same dependency tree and output path.

## Remaining compile-time work

1. Make dependency IR readable directly by the linker. Prioritize eliminating the second serialization on cold links and reducing parse time on edits. The fixed-input replay above provides both instruction baselines.
2. Reuse native SQLite and WebP build-script outputs when the compiler, SDK, headers, flags and environment match. Measure this separately from Cargo target and Forge store reuse.
3. Preserve per-function reuse across dependency generations. Validate declaration identities and the callee summaries consulted by each optimizer result.
