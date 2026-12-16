# Forge registry and shared-store measurements, cycle 2

The baseline was local main `bb7a9e2`. Realworld, the independent carnet clone and the native-cache tests used `c0c825c`. The main carnet matrix and supplied harness used `01cabfb`. The subsequent changes affect explicit Cargo config and external ccache, both absent in those runs. The largest carnet IR file went from 96,495,829 to 24,578,023 bytes. Forge restored 625 of 640 units in the second carnet worktree. Cargo still ran native build scripts in each fresh target.

## Time across checkouts

Each cell shows seconds **wall / CPU** before → after. Wall and CPU are independent minima across three interleaved rounds. Cold starts with an empty registry, Forge store and target. Warm starts with populated Cargo sources and empty Forge store and target. Worktree and clone use a new target with both caches populated. No-op reuses the second worktree's target. All builds after cold ran offline with a locked dependency graph.

| Project and target | Cold | Warm registry | Worktree | Clone | No-op |
| --- | --- | --- | --- | --- | --- |
| realworld, macOS arm64 | 5.27 / 15.43 → 4.06 / 14.50 | 4.25 / 15.15 → 4.62 / 14.91 | 0.409 / 0.723 → 0.449 / 0.750 | 0.330 / 0.693 → 0.491 / 0.785 | 0.041 / 0.041 → 0.051 / 0.048 |
| realworld, macOS x64 | 3.55 / 14.45 → 3.05 / 13.15 | 2.91 / 13.96 → 3.23 / 13.52 | 0.410 / 0.713 → 0.529 / 0.729 | 0.344 / 0.698 → 0.523 / 0.761 | 0.036 / 0.036 → 0.053 / 0.046 |
| realworld, Linux arm64 | 4.44 / 14.71 → 3.69 / 13.87 | 5.28 / 15.54 → 3.36 / 14.15 | 0.951 / 1.58 → 0.647 / 0.687 | 1.01 / 1.59 → 0.560 / 0.584 | 0.048 / 0.044 → 0.038 / 0.038 |
| realworld, Linux x64 | 5.52 / 16.66 → 5.82 / 16.76 | 6.48 / 15.98 → 4.99 / 16.39 | 1.83 / 1.80 → 1.76 / 0.746 | 1.49 / 1.77 → 1.67 / 0.747 | 0.044 / 0.047 → 0.064 / 0.050 |
| realworld, Windows x64 GNU | 8.19 / 16.02 → 6.01 / 15.02 | 5.76 / 15.31 → 5.80 / 15.29 | 1.38 / 0.717 → 1.43 / 0.708 | 1.12 / 0.691 → 1.27 / 0.720 | 0.038 / 0.039 → 0.058 / 0.045 |
| carnet, macOS arm64 | 46.65 / 383.48 → 43.08 / 365.75 | 36.43 / 357.34 → 46.99 / 354.49 | 19.95 / 74.90 → 23.71 / 80.00 | 66.39 / 107.08 → 47.42 / 103.49 | 0.272 / 0.276 → 0.329 / 0.334 |

All five target triples were built on an Apple silicon Mac. macOS arm64 was native. The Linux linkers and execution tests ran in arm64 and amd64 Docker containers. Windows used a MinGW-w64 linker in Docker. Process-tree CPU includes host children and excludes CPU consumed by the Docker daemon and its containers. The Windows host's NTFS and native process-launch times still require a PC run.

The second checkout restored 22 of 23 realworld units and 625 of 640 carnet units. In ten additional interleaved same-target carnet no-ops, wall / CPU was 0.333 / 0.339 → 0.315 / 0.322 s. Cargo reported 0.300 → 0.280 s internally. Both stores recorded zero puts and zero hits during these no-ops. A separate nine-pair realworld worktree test used fresh targets and identical prefilled stores at each iteration. Its minimum was 0.527 / 0.809 → 0.538 / 0.780 s, with medians of 0.608 / 0.835 → 0.620 / 0.828 s.

With the default setup, the main carnet worktree took longer, while its independent clone finished sooner. A separate three-pair carnet worktree run reset the store before each iteration and gave 24.90 / 88.54 → 21.90 / 78.78 s wall / CPU. All six restored 625 units and produced the same executable.

The separate plain-Cargo control used the same three realworld checkouts, private cache setup and five phases. These are minima of three runs in seconds wall / CPU.

| Plain Cargo target | Cold | Warm registry | Worktree | Clone | No-op |
| --- | --- | --- | --- | --- | --- |
| macOS arm64 | 3.38 / 19.89 | 3.28 / 21.88 | 3.00 / 20.37 | 2.97 / 19.76 | 0.105 / 0.098 |
| macOS x64 | 3.29 / 19.69 | 2.76 / 19.67 | 2.76 / 19.59 | 2.83 / 19.74 | 0.101 / 0.095 |
| Linux arm64 | 3.52 / 19.41 | 2.98 / 19.14 | 2.97 / 19.11 | 2.97 / 19.04 | 0.104 / 0.098 |
| Linux x64 | 4.04 / 19.87 | 3.71 / 19.70 | 3.72 / 19.93 | 3.65 / 19.93 | 0.102 / 0.097 |
| Windows x64 GNU | 3.41 / 20.51 | 3.38 / 21.72 | 3.40 / 22.28 | 3.06 / 20.58 | 0.103 / 0.097 |

## Disk and network

| Project and target | Store cold MB | Store after worktree MB | Cargo home MB | Cold GETs | Cold response MB | Archives / archive MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| realworld, macOS arm64 | 43.97 → 42.47 | 43.97 → 42.47 | 16.28 | 31 | 4.26 | 15 / 2.30 |
| realworld, macOS x64 | 46.03 → 44.36 | 46.03 → 44.36 | 16.28 | 31 | 4.26 | 15 / 2.30 |
| realworld, Linux arm64 | 41.39 → 48.02 | 41.39 → 48.02 | 16.28 | 31 | 4.26 | 15 / 2.30 |
| realworld, Linux x64 | 42.78 → 50.19 | 42.78 → 50.19 | 16.28 | 31 | 4.26 | 15 / 2.30 |
| realworld, Windows x64 GNU | 47.23 → 45.52 | 47.23 → 45.53 | 16.28 | 31 | 4.26 | 15 / 2.30 |
| carnet, macOS arm64 | 1068.96 → 969.04 | 1135.38 → 1035.46 | 341.32 | 1308 | 96.40 | 474 / 52.31 |

Sizes are logical decimal MB. Filesystem clones can share blocks between the store and the target. Linux stores gained 6.63 MB and 7.41 MB because the documented Docker environment now enables caching of the linked program’s code-generation work. HTTP counts are Cargo's visible GETs and response content lengths, excluding headers and TLS. The named-registry test below also recorded requests at the server.

At the same checkout, target path and Cargo home, the supplied carnet harness produced an identical 13,301,232-byte executable, SHA-256 `7cca79a9ba486e29d5104082d362305d0a6f0d6dc9f9a57f04c119b23ec0d1b7`. The cold store fell from 1,065.86 to 966.70 MB and the target from 976.82 to 904.90 MB. Three whole-program function snapshots in a separate matched build fell from 84.35 to 65.02 MB. Oversized IR uses 1 MiB blocks. Small checksummed dep-info and diagnostic streams are stored in their unit manifest. The 640-unit store had 2,716 separate blobs before and 1,507 after. Manifest text grew from 3.20 to 4.21 MB. Eviction accounts for the manifest bytes alongside unique live blobs and whole-program objects. With a 962,476,062-byte budget and blobs older than the writer grace period, the previous collector left 966,683,064 bytes. The new collector kept all 640 units, evicted one 22.88 MB whole-program file and left 943,807,360 bytes.

## Registry and native parity

- A named sparse registry served three requests for a locked build with an explicitly enabled dependency feature. The test harness returned the expected feature value. A subsequent offline build made zero requests. An empty registry failed offline without contacting the server. Cargo.lock stayed byte-identical throughout. A bad archive digest was rejected after one archive request with Cargo and the candidate and two with the baseline. All three rejected a stale lock under `--locked`.
- A configured library build and an executable-only test build each contacted a failing registry twice at baseline and once with the candidate. Cargo made one request. Cargo retains control of registry selection, checksums and transport. A deliberately truncated archive took two full-body downloads with Cargo and both Forge versions.
- A directory source produced by `cargo vendor --locked` built realworld offline with fresh private Cargo homes. Both vendored builds produced SHA-256 `942a6e567ac0c3124f8959c3270cdab8494f4125514674924a6ca351b32aab97`. The lockfile stayed byte-identical.
- On the Mac, replaying 149 distinct captured C and assembly compile commands through ccache 4.14.3 produced identical object hashes on the initial miss and on every hit. Direct compilation took 10.49 / 14.50 s, the first cached pass took 14.24 / 23.82 s and the hit pass took 3.48 / 8.30 s. These were single four-worker passes. The compiler driver received its original SDK environment. The Forge compiler check now includes the SDK path, release settings and system build.
- With the candidate and a prefilled Rust store, a fresh carnet worktree took 57.48 / 106.66 s without ccache and 22.37 / 79.03 s with ccache on PATH. Each paired comparison used the same checkout and target paths, a reset Rust store and the same private Cargo home. All 175 native objects and the final executable matched within each completed pair. The main table uses the system PATH without ccache.

## Gates and remaining work

Native macOS passed 45 forge-tool, 19 forge-ir and 8 backend tests. Both required shell suites passed. macOS x64 under Rosetta passed 45 forge-tool and 19 forge-ir tests. Linux arm64 and x64 passed 42 forge-tool and 19 forge-ir tests in Docker. The additional Linux LTO program matched LLVM output on both architectures. Its x64 size assertion failed on both revisions with exactly the same binaries and sizes, 462,320 bytes for whole-program and 458,752 for LTO disabled. Windows GNU passed the cross-target Cargo check. The forge-tool and forge-ir test executables linked with MinGW, and the realworld PE hashes matched. The single SSH probe timed out. Native Windows tests and timing remain outstanding.

The separate three-run macOS workload suite compared program output for every build and install. Cargo / Forge cold / Forge second checkout was 15.69 / 7.73 / 0.82 s wall for realworld and 8.99 / 3.20 / 0.65 s for synbench. Corresponding CPU seconds were 27.30 / 15.62 / 0.84 and 17.74 / 5.44 / 0.54. Fresh installs took 16.74 / 27.29 s wall / CPU for Cargo and 7.45 / 15.57 s for Forge. Already-built installs took 0.21 / 0.07 and 0.05 / 0.04 s respectively.

1. **Native build-script reuse.** Two local build scripts, twelve path-dependent workspace libraries and the final executable account for the remaining 15 carnet units. Traces show the checkout path in keys and the original path in rustc metadata. An Xcode `clang-cache` substitution changed debug-bearing ring objects. Disabling its machine-code CAS still changed 11 of 137 C objects. The trial was discarded. Further native-cache work needs the same compiler, SDK and object-byte checks across Windows and Linux.
2. **Cargo-managed extraction.** With the index and archives present, a stock offline carnet unit graph took 18.62 / 5.01 s to extract 474 packages, versus 1.47 / 0.44 s with sources present, minimum of three under load. A second matched experiment used eight isolated Cargo processes and the exact list of 474 selected archives. Extracting and querying the original graph took 6.15 / 4.92 s with stock Cargo and 7.84 / 32.52 s with the workers. Each worker used stock offline Cargo for extraction, then published its complete directories into a private home before the final unit graph. All 19,989 extracted regular payload files matched by content, mode and modification time. The prototype cost more CPU and wall time at the minima, so it was discarded. A production implementation needs Cargo's resolved package selection, extraction rules and cache lock before publishing sources.
3. **Verified range resumption.** Retain partial bytes by registry identity, version and expected checksum. Test a server that ignores Range, a changed validator, a bad final digest and an authenticated mirror before publishing any assembled archive. The measured versions leave retries to Cargo.

## Reproduce

Build each revision with the same nightly into its own tools directory. Supply a private `CARGO_HOME`, `FORGE_HOME` and `FORGE_STORE`. Prepare a locked project, a second Git worktree and an independent clone. The benchmark creates disposable registry, store and target directories beneath `--work` and records executable hashes. The optional `--verify` flag for release builds and benches compares both toolchains at each phase and checkout. Put ccache on PATH to exercise native compiler caching with a private CCACHE_DIR.

```sh
cargo +nightly build --release -p forge-tool -p rustc_codegen_forge
python3 bench/worktree_cache.py --runs 3 --network --verify \
  --before "$BASE_TOOLS" --after "$NEW_TOOLS" \
  --first "$TREE_A" --second "$TREE_B" --clone "$CLONE" --work "$SCRATCH" \
  -- build --release --target aarch64-apple-darwin
python3 bench/cargo_vs_forge.py --runs 3 --work "$SCRATCH/cvf" --input "$BIG_RS"
```

For carnet, use `bench -p carnet-bench --bench perf --no-run --target aarch64-apple-darwin`. The measured trees contained the same local pathfinder override. Linux uses the linker and environment from `scripts/linux/env.sh` and `FORGE_LINUX_ARCH=amd64` for x86-64. The Windows cross-build set `RUSTFLAGS=-Clink-arg=-Wl,--no-insert-timestamp` on both sides for comparable PE digests.

## Native Windows commands still to run

From the candidate worktree on the Mac, stage both revisions beneath the assigned Windows directory. The commands assume the prepared `forge-round-env.cmd` and private Python are available there. Commands use 16 Cargo jobs.

```sh
WIN=path/to/win.sh
"$WIN" run forge 'call forge-round-env.cmd && mkdir p4\before p4\after p4\tmp'
git archive bb7a9e2 | "$WIN" ssh 'tar.exe -xf - -C C:\forge\p4\before'
git archive HEAD | "$WIN" ssh 'tar.exe -xf - -C C:\forge\p4\after'
ROUND_ENV='call forge-round-env.cmd && set "CARGO_HOME=C:\forge\p4\cargo" && set "FORGE_HOME=C:\forge\p4\home" && set "FORGE_STORE=C:\forge\p4\store" && set "TEMP=C:\forge\p4\tmp" && set "TMP=C:\forge\p4\tmp" && set "CARGO_BUILD_JOBS=16" && set "FORGE_EXPERIMENTAL_WINDOWS=1" && set "CARGO_TARGET_DIR="'
for version in before after; do
  "$WIN" run forge "$ROUND_ENV && cd p4\\$version && cargo build --release -p forge-tool -p rustc_codegen_forge -j 16"
done
"$WIN" run forge "$ROUND_ENV && cd p4\after && cargo test -p forge-tool -p forge-ir -p rustc_codegen_forge -j 16 && python tests\forge_registry_preflight.py target\release\forge.exe x86_64-pc-windows-gnu && powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64-workloads.ps1 -Backend target\release\rustc_codegen_forge.dll -Frontend target\release\forge.exe"
"$WIN" run forge "$ROUND_ENV && cd p4 && xcopy /E /I /Q after\bench\realworld tree-a && cargo generate-lockfile --manifest-path tree-a\Cargo.toml && xcopy /E /I /Q tree-a tree-b && xcopy /E /I /Q tree-a tree-c"
"$WIN" run forge "$ROUND_ENV && cd p4 && set RUSTFLAGS=-Clink-arg=-Wl,--no-insert-timestamp&& python after\bench\worktree_cache.py --runs 3 --network --verify --before before\target\release --after after\target\release --first tree-a --second tree-b --clone tree-c --work rw-measure -- build --release --target x86_64-pc-windows-gnu -j 16"
```

For the workload suite, copy the benchmark's `big.rs` to `p4\big.rs`. With two prepared locked carnet copies at `p4\carnet-a` and `p4\carnet-b`, run the following.

```sh
"$WIN" run forge "$ROUND_ENV && cd p4\after && python bench\cargo_vs_forge.py --runs 3 --work ..\cvf --input ..\big.rs"
"$WIN" run forge "$ROUND_ENV && cd p4 && set RUSTFLAGS=-Clink-arg=-Wl,--no-insert-timestamp&& python after\bench\worktree_cache.py --runs 3 --network --verify --before before\target\release --after after\target\release --first carnet-a --second carnet-b --work carnet-measure -- bench -p carnet-bench --bench perf --no-run --target x86_64-pc-windows-gnu -j 16"
```
