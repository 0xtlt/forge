# Forge registry and shared-store measurements, cycle 4

22 November 2026. The control was main at `71b641d`. Windows ran natively on x64 MinGW and NTFS. The Apple silicon Mac ran arm64 and Rosetta binaries locally, then linked and ran Linux programs in arm64 and amd64 containers. The hosts were shared. All times are seconds. Wall and aggregate child CPU minima are independent.

## A pre-created target directory

Cargo can leave an existing target root without a `CACHEDIR.TAG`. This matters even when the **second** target is fresh, because a first checkout that cannot identify its target fails to populate the store. The wrapper now recognizes Cargo's own profile layout. It checks the profile lock and bookkeeping and excludes a root containing the source or working directory.

Each revision built a locked first checkout into a pre-created target. Each timed, offline build used an independent second checkout, a fresh target and a copy of that revision's frozen seed store. The baseline and candidate alternated. Realworld minima are from three samples per revision. Each build produced the same complete executable SHA-256 as the control for its target.

| Realworld target | Baseline wall | Fixed wall | Units restored |
| --- | ---: | ---: | ---: |
| macOS arm64 | 5.744 | 0.695 | 9 → 22 of 23 |
| macOS x64 | 6.506 | 0.865 | 9 → 22 of 23 |
| Linux arm64 | 5.858 | 1.381 | 9 → 22 of 23 |
| Linux x64 | 4.522 | 1.721 | 9 → 22 of 23 |
| Windows x64 GNU | 6.591 | 2.397 | 9 → 22 of 23 |

On Windows carnet, the baseline seed stored 403 of 648 units. It declined 244 units because it could not identify the target directory. The fixed seed stored all 648. With ordinary MinGW GCC, the second checkout restored **268 → 633 units**. Minimum wall / CPU across two samples was **194.93 / 1,047.69 → 141.87 / 385.11**. The independently populated Windows seed stores produced different whole PE hashes. All 163 native objects present under matching paths in both second-checkout targets matched by SHA-256.

The corresponding macOS carnet experiment stored 400 → 640 units and restored 266 → 625. Second-checkout minimum wall / CPU was 86.13 / 321.45 → 38.85 / 91.07, two samples per revision. The candidate in this combined run also had the initial library cache. All four second-checkout Mach-O executables had SHA-256 `33f53d98a5f3427af5d94bb9b8260e1a498e112b95912ede98937373111146d8`. The historical 47.7-second Windows result used an already identifiable target and explicitly configured ccache. It measures a different starting condition.

A separate run selected the same pre-created target with `--target-dir` and removed `CARGO_TARGET_DIR` from the environment. Recognizing the Cargo profile directly raised the realworld hit count from 9 to 22. Minimum wall over three samples was 5.721 → 0.747 on macOS arm64 and 12.403 → 4.095 on Windows. All six outputs on each machine matched by SHA-256. A separate macOS fixture created a relative target chosen by `.cargo/config.toml` and a default target before invoking Cargo. Both cases went from zero stored units to one.

An actual git worktree and a separate clone exercised the reproduction command below on macOS arm64. In one verification pass the worktree took 6.534 → 0.742 s and the subsequent clone 0.994 → 0.782 s. The baseline's worktree build had already populated missing records for the clone. Both revisions made 31 HTTP GETs in the cold build and zero in all subsequent phases. All executable hashes matched.

## The remaining fifteen carnet units

The Windows trace identified twelve local libraries, two local build-script programs (`carnet-cache` and `carnet-storage-sqlite`) and the final `perf` executable. All twelve libraries produced byte-identical optimized Forge IR in the two checkouts. Each library's Rust metadata changed and contained its checkout path. Its rlib changed as well. The executable also contained the checkout path. Both build-script keys included their compilation working directory. Comparing each pair of 1,247,307-byte host build-script PEs found just four different bytes, all in the PE headers, including the linker timestamp. Every section matched. The target’s timestamp linker flag in this trial did not apply to the host build scripts.

Forge now keys the backend work of a local release library on its complete lowered IR, compiler, target, code-generation options, private symbols and assembly references. Rustc still produces the metadata and builds the archive. The checked cache record contains the native object and the SHA-256 address of the optimized IR blob that the ordinary unit store already owns. A missing, truncated or corrupt record or blob causes a compile. The record participates in store size reporting and eviction.

The native compiler and SDK configuration were held constant within each comparison. The IR measurements use the same plugin binary and frozen, populated store for both frontends. Only the candidate frontend enables the library cache. There are still 633 Windows and 625 macOS whole-unit hits. The candidate additionally reuses the backend outputs of twelve local libraries.

The first prototype duplicated the sidecar in every record. Its macOS seed used 69,490,453 bytes for the extra records. Referring to the existing blob reduced this to **1,813,296 bytes across 14 records**. A 1,600-function local library also exercised eager ELF code generation. Minimum wall / CPU over three baseline and three cache-enabled recompiles was 0.453 / 0.364 → 0.401 / 0.342 on Linux arm64 and 0.476 / 0.382 → 0.406 / 0.361 on Linux x64. The rlib, rmeta and sidecar bytes matched every clean build in each target.

On macOS the final library cache reduced minimum CPU from **112.97 to 88.96 s**. Minimum wall rose from **82.70 to 109.07 s**. The first ABBA sequence took 235.07, 178.55, 131.73 and 89.99 s wall. A third sample per frontend used a separately populated seed and ran in the reverse pair order, 109.07 s enabled and 82.70 s disabled. Both seed binaries matched. All six second-checkout executable hashes matched. The sum of backend timers for those twelve specific libraries fell from 8.43 to 1.81 s across the three samples. The macOS full-build wall-time regression remains unresolved on the shared host. The earlier prototype with duplicated sidecars took 55.15 / 108.44 → 46.09 / 87.79 s over three samples per frontend.

On the native Windows PC the final library-cache replay used two samples per configuration. All eight second-checkout PEs shared SHA-256 `29f52d7d6067f792f8aae93321f5e04e0319af9f298bb9b66751922c726d9a0d`. All 163 native objects matched for every pair. Fourteen library records occupied 2,217,879 bytes.

| Windows carnet configuration | Baseline wall | Reuse wall | Baseline CPU | Reuse CPU |
| --- | ---: | ---: | ---: | ---: |
| Stock MinGW GCC | 135.890 | 135.943 | 377.797 | 329.797 |
| Explicit verified ccache | 70.644 | 53.781 | 254.344 | 192.453 |

## Automatic Windows native compiler trials

Two automatic integrations were tested on the native PC. The cc-rs target-specific environment setting `CC_x86_64_pc_windows_gnu=ccache gcc` overrode a build script's choice of `CC="gcc -DPROJECT_CHOICE=73"`. The stock build printed 73 and the automatically configured one printed 42.

A second prototype used cc-rs's recognized `RUSTC_WRAPPER` fallback with a standalone native compiler adapter. It left PATH and the CC settings alone and sent eligible compilations to ccache with preprocessing and verified MinGW helper identities. It reduced second-checkout minimum wall / CPU from 141.87 / 385.11 to 89.44 / 274.81 in two runs. The carnet PE and all 163 native objects matched the fixed-seed control in both runs. A separate cc 1.2.67 fixture copied a proxy to `std::env::current_exe()?.with_file_name("gcc.exe")` inside build.rs. The proxy forwarded to the absolute system GCC with `-DLOCAL=73`. The script called `get_compiler().to_command()` twice with `-E -P source.c`, where the default value of LOCAL was 42. Stock Rust selected that executable and printed 73. The adapter changed the calling executable directory and printed 42. Explicitly setting the child PATH to the identical inherited value changed stock Rust’s selection to the PATH compiler. The stock pair printed `73,42` and the adapter pair printed `42,42`. This also rules out resolving every bare compiler name relative to the original caller. Both prototypes were discarded. The explicit Windows configuration in the README continues to work.

## Offline registry extraction

These are minima of five paired unit-graph queries. Each pair started with the same populated private index and archives. The first query used Cargo to extract sources, the second reused them. Each query ran offline with a locked graph and produced the same graph bytes as its pair.

| Graph | Cached archives | Extract and resolve | Sources present |
| --- | ---: | ---: | ---: |
| macOS realworld | 15 | 0.481 | 0.149 |
| Windows realworld | 15 | 1.231 | 0.184 |
| Windows carnet | 477 | 30.091 | 1.014 |

Windows carnet created 20,605 payload files and 477 Cargo completion markers. A separate macOS and Windows realworld check verified all 15 archive SHA-256 values against Cargo.lock. Two concurrent offline Cargo processes sharing one empty source cache produced identical graphs and all 15 complete directories. Cargo and Forge each rejected a deliberately truncated cached archive offline with exit code 101 and preserved the lockfile bytes.

A separate Windows unpack trial ran the native tar executable on checksum-verified archives in a disposable directory. It compared every output against Cargo before considering publication. All 20,605 payloads and file modes matched. Timestamps differed on 1,631 files. For example, Cargo set an archive timestamp of Unix zero to one second after the epoch in `vcpkg` and `untrusted`. Native tar retained zero. Single-worker and four-worker tar extraction took 41.32 and 7.37 seconds respectively, minima of two. These times exclude graph resolution and the subsequent tree verification. The trial kept its output outside Cargo’s source cache.

A private staging trial took Cargo’s package-cache lock before extraction and launched an ordinary offline Cargo query during publication. Cargo waited, then returned the same graph. Correcting epoch-zero timestamps alone left 612 differences. This nightly also normalizes the root Cargo.toml, Cargo.lock and .cargo_vcs_info.json files to Unix timestamp 1153704088. [Pinned Cargo extraction implementation](https://github.com/rust-lang/cargo/blob/ede6cefea9731cb595942338824c2f9a610b8189/src/sources/registry/mod.rs#L1045-L1056)

Applying both Cargo timestamp rules in the staged trial gave **40.004 → 19.751 s** for the complete offline Windows carnet unit-graph query, minima of two stock and two parallel runs. The candidate verified all 477 archive checksums, adjusted 1,631 file timestamps, then published the source tree while holding the lock. All 20,605 payload hashes, file modes, modification times and 477 completion-marker contents matched stock Cargo. All four graphs had SHA-256 `b7803e75ef33d73557fd90fc0d6d6a3efe746db44da77380ea7720b5790d7fba`. The timings exclude the initial archive-entry preflight and full tree comparison. This prototype used a private registry with a known archive set. Cargo continues to own production extraction and its cache-usage database.

A vendored realworld project built offline with independent empty Cargo homes. The two Forge frontends preserved Cargo.lock and produced matching stdout and Mach-O SHA-256 `ae604995fc5e8f291e0454e007cfb7fd65ef45ebd1ab315385a1f6961c3b7fda`.

## Cargo workload checks

These runs used `bench/cargo_vs_forge.py --runs 3` with a warm private registry and fresh build directories. Cold and warm refer to the Forge build store. All realworld, synbench and installed-program stdout checks passed against Cargo. Each cell is minimum wall / CPU in seconds.

| Host and project | Cargo | Forge cold | Forge second checkout |
| --- | ---: | ---: | ---: |
| macOS arm64 realworld | 13.61 / 26.89 | 7.14 / 15.97 | 1.08 / 0.86 |
| macOS arm64 synbench | 11.71 / 18.35 | 4.32 / 5.63 | 0.87 / 0.60 |
| Windows x64 realworld | 12.83 / 74.31 | 7.66 / 41.05 | 2.30 / 2.00 |
| Windows x64 synbench | 12.74 / 44.02 | 7.57 / 15.09 | 1.64 / 1.38 |

Fresh realworld install took 16.27 → 8.33 s on macOS and 11.38 → 8.42 s on Windows. With an existing build the figures were 0.22 → 0.08 s and 0.24 → 0.16 s respectively. Windows also ran all 24 forge-ir tests, with cold test wall / CPU of 23.59 / 72.12 s for Cargo and 14.88 / 39.53 s for Forge.

## Validation

The forge-ir, forge-tool and rustc_codegen_forge unit suites passed on native macOS and Windows. The forge-ir and forge-tool suites also passed on x64 macOS and both Linux targets. The Cargo frontend and lazy-library shell suites passed. A same-checkout clean reference verified the rlib, rmeta and sidecar on all five targets, including after editing a source function. The cache tests covered stale inputs, missing blobs, corrupt records and store eviction.

The 24 Rust programs matched LLVM at O0 and O3 on both macOS targets and native Windows. Windows unwind, assembly and cross-language ABI checks passed. The arm64 and x64 Linux end-to-end suites passed. At O0 and O3, all 24 Linux arm64 programs matched, using `+crc` for inline assembly. Its unwind suite passed at O0 through O3. On x64 Linux, 23 programs matched at each level. The installed x64 Linux standard library lacks 128-bit atomic types. Both LLVM and Forge gave byte-identical compiler diagnostics for that fixture at both optimization levels.

## Reproduce

Use two copies of the same locked source, a private Cargo home and store, and distinct tool directories built with the same nightly. For the target-directory regression the benchmark can create the first target on Cargo's behalf.

```sh
python3 bench/worktree_cache.py --runs 3 --verify --precreate-seed-target \
  --before "$BASE_TOOLS" --after "$NEW_TOOLS" --first "$FIRST" \
  --second "$SECOND" --clone "$CLONE" --work "$SCRATCH" \
  -- build --release --target "$TRIPLE" -j 12
```

For the isolated library comparison, use the same production plugin in both variants. Seed once from the first checkout using the new frontend. For each offline trial restore the same seed to the same path, remove the target and change to the second checkout. Use `FORGE_TIME=1` to count `reused optimized library IR` messages. Run `forge bench --no-run --locked -j 12 -p carnet-bench --bench perf --target x86_64-pc-windows-gnu` with `bench/windows/measure.c` and `RUSTFLAGS=-Clink-arg=-Wl,--no-insert-timestamp`. On macOS the trial used eight jobs. Hash the executable and native objects outside the timer. The local-library regression fixture can be run directly with `python3 tests/forge_library_cache.py /path/to/forge "$TRIPLE"` and the matching `FORGE_BACKEND`.

## Next experiments

1. Capture the compiler that the original Windows build-script process actually resolves. Verify with the sibling-executable case, both inherited and explicitly supplied PATH, the assembler and linker, and the DLLs loaded by each. Use those observations to test automatic native object reuse.
2. Reuse the two host build-script objects and let the host linker reproduce its PE headers, then execute the scripts in the current checkout. Measure the remaining rustc metadata and final-link work after the twelve local library backend hits.
3. Generalize the 19.75-second Windows extraction trial. Test archive rejection, concurrent and interrupted publication, Cargo’s unpacked-size limits and cache-usage records, and private registries and source replacement. Include archive-entry preflight in end-to-end timing.
