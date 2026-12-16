# Cycle 3 compile times

Baseline `3e5c22c`, final implementation `75c7cee`. Measurements ran on 21 November 2026 on the native Windows x64 GNU PC and Apple Silicon Mac. Both machines were shared.

The native Windows realworld no-op fell from 209 to 112 ms. Cargo took 88 ms.

## Where unchanged builds spend time

**Backend fingerprint.** Forge reads the entire backend library on startup. On Windows this accounted for roughly 200 ms in a loaded realworld trace, followed by about 125 ms in Cargo. The table isolates the cost of reading and hashing the file. Each number is the minimum of 20 alternating runs with warm filesystem pages after two warm-ups.

| x86-64 host | Input size | Metric | Previous SHA-256 | Streaming BLAKE3 |
|---|---:|---|---:|---:|
| Native Windows | 45,071,636 bytes | Wall | 122.43 ms | 24.94 ms |
| macOS under Rosetta | 7,801,824 bytes | Process CPU | 30.26 ms | 6.15 ms |
| Linux glibc under Docker emulation | 7,801,824 bytes | Process CPU | 41.61 ms | 6.54 ms |

The algorithm tag starts a new backend cache generation on x86-64 hosts. Arm retains its existing SHA-256 identity. On the native Mac, CommonCrypto took 4.48 ms wall on the same 7,801,824-byte input. An experimental streaming SHA-256 implementation took 5.20 ms and was removed.

**Cargo's compiler probes.** On Windows, Cargo supplies `NUL` for both target-information queries. Forge now identifies that handle without reading from stdin and reuses the host and target answers. A native regression test covers NUL, a regular file and a pipe with its writer still open. With Cargo's own rustc-info cache disabled, a small unchanged `forge check` took 181.49 ms with version caching alone and 127.53 ms with all three answers cached, minimum of eight alternating warm runs. Ordinary no-ops below keep Cargo's cache enabled.

**The Mac no-op.** A baseline carnet trace reached Cargo in 5.27 ms and spent another 438.19 ms in Cargo on its fastest unchanged run. On realworld, the plugin and setup took about 5 ms. Cargo reported all 634 carnet compiler artifacts fresh on every measured no-op. The per-function cache runs during compilation and did no work on these runs. Fifteen alternating runs on the same Mac carnet target took 1.105 / 0.442 s wall / CPU before and 1.153 / 0.437 s after. At lighter host load, the baseline took 0.250 / 0.254 s.

## Compile and rebuild

Each cell gives **wall seconds / process-tree CPU seconds**, with an independent minimum for each. Cold builds use an empty target directory and Forge store. The next command reuses that target. Each edit changes a literal in the final executable. Every Forge before/after pair uses the same source and output paths. Cargo best uses fat LTO, one codegen unit and the host CPU. Windows uses 12 Cargo jobs, macOS uses 16. Windows Job accounting and macOS child resource usage include child compilers.

### Native Windows x64 GNU

| Project | Build | Forge before | Forge after | Cargo | Cargo best |
|---|---|---:|---:|---:|---:|
| realworld | Empty target and store | 7.800 / 37.312 | 7.561 / 38.250 | 10.254 / 62.766 | 60.199 / 86.172 |
| realworld | Unchanged target | 0.209 / 0.203 | 0.112 / 0.094 | 0.088 / 0.078 | 0.112 / 0.094 |
| realworld | One literal changed | 1.142 / 1.422 | 1.043 / 1.125 | 1.429 / 1.875 | 15.765 / 15.594 |
| carnet | Empty target and store | 164.000 / 1207.141 | 152.202 / 1161.500 | 388.754 / 3187.422 | 456.323 / 1857.719 |
| carnet | Unchanged target | 1.347 / 1.328 | 1.236 / 1.203 | 1.251 / 1.234 | 1.165 / 1.141 |
| carnet | One literal changed | 7.842 / 18.234 | 7.754 / 17.703 | 10.183 / 36.812 | 148.426 / 146.922 |

### Native macOS arm64

| Project | Build | Forge before | Forge after | Cargo | Cargo best |
|---|---|---:|---:|---:|---:|
| realworld | Empty target and store | 7.674 / 16.228 | 7.386 / 15.758 | 6.589 / 28.217 | 15.250 / 26.547 |
| realworld | Unchanged target | 0.045 / 0.048 | 0.046 / 0.050 | 0.042 / 0.034 | 0.041 / 0.034 |
| realworld | One literal changed | 0.531 / 0.723 | 0.523 / 0.707 | 0.600 / 1.012 | 6.746 / 6.509 |
| carnet | Empty target and store | 101.357 / 435.299 | 107.683 / 444.278 | 73.430 / 804.441 | 176.053 / 575.808 |
| carnet | Unchanged target | 0.991 / 0.501 | 1.280 / 0.517 | 0.249 / 0.243 | 0.506 / 0.310 |
| carnet | One literal changed | 3.284 / 7.280 | 6.068 / 8.451 | 1.925 / 10.474 | 63.153 / 57.228 |

Each count below is cold/no-op/edit. Both Forge versions have the same number of observations per phase in the completed comparison.

| Host and project | Each Forge version | Cargo | Cargo best |
|---|---:|---:|---:|
| Windows realworld | 5/30/15 | 2/12/6 | 2/12/6 |
| Windows carnet | 3/18/9 | 1/6/3 | 1/6/3 |
| macOS realworld | 3/18/9 | 3/18/9 | 3/18/9 |
| macOS carnet | 4/4/4 | 3/3/3 | 3/3/3 |

The Mac LLVM references include a lighter-load run earlier in the session. Host contention varied substantially across subsequent trials. Compare process-tree CPU and the isolated measurements alongside wall time.

On native Windows, Forge closed 97 ms of realworld's 121 ms no-op gap to Cargo. The realworld no-op median fell from 229 to 123 ms. The carnet no-op saved 111 ms and finished within 15 ms of plain Cargo. The minimum carnet cold build saved 11.80 s wall and 45.64 s of process-tree CPU. Cold realworld wall improved by 0.24 s while its CPU increased by 0.94 s. Carnet edits saved 0.09 s wall across nine runs per version. Cold carnet medians moved from 172.0 to 168.4 s, with individual runs ranging from 152.2 to 273.3 s.

Mac realworld cold and edited builds improved slightly. On carnet the four-run minima went the other way. Cold took 101.357 → 107.683 s wall, the no-op 0.991 → 1.280 s and the edit 3.284 → 6.068 s. Minimum edit CPU rose from 7.280 to 8.451 s. Three of four matched edits used less CPU with the candidate, with a median paired difference of −0.336 s. Baseline cold wall alone ranged from 101 to 341 s. In the last round, the candidate edited build used 6.068 / 8.451 s wall / CPU and plain Cargo used 6.623 / 16.215 s. The best plain Cargo edit across the whole session was 1.925 s. These runs leave the Mac carnet edit gap open.

## Build, store reuse and install

The standard `cargo_vs_forge.py` workload used the supplied large Rust input and three repetitions per host. A warm store builds a second source copy in a fresh target directory. An unchanged target was measured separately above.

| Host and project | Cargo | Cargo best | Forge cold | Forge warm store |
|---|---:|---:|---:|---:|
| macOS realworld | 20.05 / 27.94 | 30.86 / 27.35 | 7.80 / 16.68 | 0.81 / 0.89 |
| macOS synbench | 19.88 / 19.51 | 40.58 / 17.45 | 7.49 / 6.34 | 0.72 / 0.63 |
| Windows realworld | 11.13 / 66.67 | 26.95 / 51.67 | 7.40 / 36.27 | 2.25 / 1.89 |
| Windows synbench | 12.38 / 41.41 | 31.66 / 32.59 | 5.35 / 12.00 | 1.91 / 1.30 |

| Host | Cargo install | Forge install | Cargo install after build | Forge install after build |
|---|---:|---:|---:|---:|
| macOS | 19.23 / 30.10 | 9.16 / 16.42 | 0.20 / 0.09 | 0.09 / 0.05 |
| Windows | 10.35 / 57.92 | 7.63 / 37.39 | 0.24 / 0.17 | 0.14 / 0.14 |

On Windows, the 23-test `forge-ir` build and run took 11.38 / 31.11 s cold and 0.18 / 0.19 s warm with Forge. Cargo took 20.48 / 59.89 s and 0.13 / 0.16 s respectively.

## Parser and rejected experiments

The lexer uses a byte classification table for identifiers and symbols and creates its token-to-line index on the first diagnostic. Multiline string and chunk-prefix line numbers have a regression test.

- On macOS, parsing the 16 largest staged carnet sidecars three times per process took **74.99 billion → 67.48 billion retired instructions** for the whole command, including decode, minimum of three interleaved processes. Each pass parsed 34,672 functions. The equivalent Windows sample parsed 27,600 functions per pass. Across four alternating runs, CPU fell from 15.656 s to 15.438 s and process cycles from 53.64 billion to 53.06 billion. Wall was 3.821 s and 3.880 s respectively.
- On a full Mac final-crate rustc replay, three alternating edits with a populated function cache retired 57.68 billion instructions before and 57.31 billion after (minima). CPU time was 7.784 s and 8.080 s respectively, and wall time was 16.466 s and 16.057 s. The parser gain is smaller across the full compile. On Windows, replaying the final rustc command with the same dependencies took 6.551 / 17.266 s wall / CPU before and 6.671 / 17.141 s after, minimum of three alternating warm edits. Each host also ran a cold replay. All four executable hashes on each host matched their baseline counterparts.
- A verified, compressed cache of parsed dependency IR made Mac cold carnet builds slower. Three interleaved runs measured 34.190 / 320.078 s before and 40.860 / 350.103 s with the cache. One-file edits used 2.340 / 5.963 s before and 2.476 / 5.478 s with it. All nine corresponding executable hashes matched. The cache was removed.
- Deferring reachable-data hashes to workers moved the best warm final-rustc replay from 2.232 / 5.805 s to 2.300 / 5.868 s. Limiting parser worker groups to eight moved median replay wall from 2.468 s to 2.772 s. Both experiments used seven paired edits and were removed. A vectorized symbol delimiter scan changed retired instructions from 72.97 billion to 72.94 billion and was also removed.

## Output checks

- macOS arm64, macOS x64 under Rosetta, Linux arm64 and Linux x64 in Docker each ran 24 Rust programs at O0 and O3. All 192 runs matched LLVM's output and exit status. The 192 candidate executables also matched the baseline byte for byte. The Linux arm64 inline-assembly fixture used CRC instructions, and the Linux x64 128-bit atomic fixture used a CX16 target, a rebuilt standard library and libatomic. All four release end-to-end suites and both Linux unwind suites passed. The stock Linux corpus runner measured aggregate host compiler CPU for its 23 directly supported programs. Arm64 at O0 and O3 used LLVM/Forge 4.03/3.59 s and 6.44/3.85 s. The corresponding x64 figures were 4.15/3.80 s and 6.62/4.04 s. Each figure covers one run and excludes container CPU.
- Native Windows passed all 68 abort and unwind comparisons against LLVM, plus C FFI, Rust ABI (rlib and dylib providers), standalone assembly and build/install workload checks. In a separate comparison, all 48 Windows corpus executables (24 at O0 and O3) matched the baseline byte for byte with PE timestamps disabled. Across all five targets, this gives 240 identical baseline/candidate corpus executables.
- On Windows, four independent baseline/candidate final-rustc replays of carnet used fixed dependencies and produced four identical executable SHA-256 pairs. For four independent clean builds of matched source variants, the first 18,242,048 bytes of each PE file matched after clearing its checksum, covering every loadable section. The full-file SHA-256 differed. Rebuilding the baseline twice reproduced this difference. GNU import-library symbol names include rustc's random temporary directories for `windows-sys`, `getrandom` and `parking_lot_core` in the trailing COFF symbol/string tables. The checksum reflects that metadata.
- Realworld produced the same SHA-256 for each matching build state on both native hosts, across 50 Windows and 30 Mac before/after pairs. The Mac carnet runner also verified matching full-file SHA-256 for every corresponding cold build, no-op and edit.
- Mac and Windows native `forge-ir` and `forge-tool` tests passed. The Forge Cargo and lazy-library integration suites passed with the final Mac CLI and plugin. The standard build/install benchmark compares the actual program output with Cargo on both machines.

## Reproducing the comparison

Use separate release directories containing the baseline and candidate frontend and plugin. The checked-in carnet runner measures a clean build, an unchanged build and one edited literal, and verifies corresponding executable hashes. On Windows the full-hash assertion can encounter the independent clean-link variation described above. Keep the original artifacts when examining that variation.

```sh
python3 bench/carnet_rebuild.py --checkout "$CARNET" --before "$BEFORE" --after "$AFTER" \
  --work "$WORK/carnet" --target aarch64-apple-darwin --jobs 16 --runs 3
CARGO_BUILD_JOBS=16 FORGE_HOME="$WORK/forge-home" python3 bench/cargo_vs_forge.py --runs 3 --work "$WORK/cvf" --input "$BIG_RS"
```

For the native PC comparisons, the matching GNU nightly and MinGW were on PATH, `FORGE_CARGO` selected that Cargo executable and `FORGE_EXPERIMENTAL_WINDOWS=1` enabled the backend. Windows carnet used a private source, registry, store and temp directory. The native driver ran `bench --no-run -p carnet-bench --bench perf --target x86_64-pc-windows-gnu -j 12`, timed it with `bench/windows/measure.c`, and set `-Clink-arg=-Wl,--no-insert-timestamp`. It kept one backend path for both variants and recorded SHA-256 on each build. The standard Windows benchmark and workload parity script used the same 12-job limit.

## Next measurements

1. Measure startup with a Windows backend DLL that ships separate debug symbols. Full-content verification still costs about 25 ms on the release DLL used here.
2. Reuse indexed dependency IR in a representation the linker can consume directly. Measure the cost of writing it during cold builds as well as reading it after an edit. Serializing a second copy of each parsed module cost too much in this experiment.
3. Cache native build-script products for SQLite and WebP. Include compiler, SDK, headers, build flags and environment in the verified inputs, and measure a cold target with a populated store.
