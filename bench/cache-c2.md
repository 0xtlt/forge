# Forge registry and shared-store measurements, cycle 2

This historical note covers the carnet application and related compiler work. See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for the release comparisons.

The baseline was local main `bb7a9e2`. The independent carnet clone and the native-cache tests used `c0c825c`. The main carnet matrix and supplied harness used `01cabfb`. The subsequent changes affect explicit Cargo config and external ccache, both absent in those runs. The largest carnet IR file went from 96,495,829 to 24,578,023 bytes. Forge restored 625 of 640 units in the second carnet worktree. Cargo still ran native build scripts in each fresh target.

## Time across checkouts

Each cell shows seconds **wall / CPU** before -> after. Wall and CPU are independent minima across three interleaved rounds. Cold starts with an empty registry, Forge store and target. Warm starts with populated Cargo sources and empty Forge store and target. Worktree and clone use a new target with both caches populated. No-op reuses the second worktree's target. All builds after cold ran offline with a locked dependency graph.

| Project and target | Cold | Warm registry | Worktree | Clone | No-op |
| --- | --- | --- | --- | --- | --- |
| carnet, macOS arm64 | 46.65 / 383.48 -> 43.08 / 365.75 | 36.43 / 357.34 -> 46.99 / 354.49 | 19.95 / 74.90 -> 23.71 / 80.00 | 66.39 / 107.08 -> 47.42 / 103.49 | 0.272 / 0.276 -> 0.329 / 0.334 |

The carnet build ran on native Apple Silicon. Process-tree CPU excludes work inside Docker.

The second checkout restored 625 of 640 carnet units. In ten additional interleaved same-target carnet no-ops, wall / CPU was 0.333 / 0.339 -> 0.315 / 0.322 s. Cargo reported 0.300 -> 0.280 s internally. Both stores recorded zero puts and zero hits during these no-ops.

With the default setup, the main carnet worktree took longer, while its independent clone finished sooner. A separate three-pair carnet worktree run reset the store before each iteration and gave 24.90 / 88.54 -> 21.90 / 78.78 s wall / CPU. All six restored 625 units and produced the same executable.

## Disk and network

| Project and target | Store cold MB | Store after worktree MB | Cargo home MB | Cold GETs | Cold response MB | Archives / archive MB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| carnet, macOS arm64 | 1068.96 -> 969.04 | 1135.38 -> 1035.46 | 341.32 | 1308 | 96.40 | 474 / 52.31 |

Sizes are logical decimal MB. Filesystem clones can share blocks between the store and the target.

At the same checkout, target path and Cargo home, the supplied carnet harness produced an identical 13,301,232-byte executable, SHA-256 `7cca79a9ba486e29d5104082d362305d0a6f0d6dc9f9a57f04c119b23ec0d1b7`. The cold store fell from 1,065.86 to 966.70 MB and the target from 976.82 to 904.90 MB. Three whole-program function snapshots in a separate matched build fell from 84.35 to 65.02 MB. Oversized IR uses 1 MiB blocks. Small checksummed dep-info and diagnostic streams are stored in their unit manifest. The 640-unit store had 2,716 separate blobs before and 1,507 after. Manifest text grew from 3.20 to 4.21 MB. Eviction accounts for the manifest bytes alongside unique live blobs and whole-program objects. With a 962,476,062-byte budget and blobs older than the writer grace period, the previous collector left 966,683,064 bytes. The new collector kept all 640 units, evicted one 22.88 MB whole-program file and left 943,807,360 bytes.

## Registry and native parity

- A named sparse registry served three requests for a locked build with an explicitly enabled dependency feature. The test harness returned the expected feature value. A subsequent offline build made zero requests. An empty registry failed offline without contacting the server. Cargo.lock stayed byte-identical throughout. A bad archive digest was rejected after one archive request with Cargo and the candidate and two with the baseline. All three rejected a stale lock under `--locked`.
- A configured library build and an executable-only test build each contacted a failing registry twice at baseline and once with the candidate. Cargo made one request. Cargo retains control of registry selection, checksums and transport. A deliberately truncated archive took two full-body downloads with Cargo and both Forge versions.
- A directory source produced by `cargo vendor --locked` supported offline builds with fresh private Cargo homes. Both vendored builds produced SHA-256 `942a6e567ac0c3124f8959c3270cdab8494f4125514674924a6ca351b32aab97`. The lockfile stayed byte-identical.
- On the Mac, replaying 149 distinct captured C and assembly compile commands through ccache 4.14.3 produced identical object hashes on the initial miss and on every hit. Direct compilation took 10.49 / 14.50 s, the first cached pass took 14.24 / 23.82 s and the hit pass took 3.48 / 8.30 s. These were single four-worker passes. The compiler driver received its original SDK environment. The Forge compiler check now includes the SDK path, release settings and system build.
- With the candidate and a prefilled Rust store, a fresh carnet worktree took 57.48 / 106.66 s without ccache and 22.37 / 79.03 s with ccache on PATH. Each paired comparison used the same checkout and target paths, a reset Rust store and the same private Cargo home. All 175 native objects and the final executable matched within each completed pair. The main table uses the system PATH without ccache.

## Gates and remaining work

Native macOS passed 45 forge-tool, 19 forge-ir and 8 backend tests. Both required shell suites passed. macOS x64 under Rosetta passed 45 forge-tool and 19 forge-ir tests. Linux arm64 and x64 passed 42 forge-tool and 19 forge-ir tests in Docker. The additional Linux LTO program matched LLVM output on both architectures. Its x64 size assertion failed on both revisions with exactly the same binaries and sizes, 462,320 bytes for whole-program and 458,752 for LTO disabled. Windows GNU passed the cross-target Cargo check. The forge-tool and forge-ir test executables linked with MinGW.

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
```

For carnet, use `bench -p carnet-bench --bench perf --no-run --target aarch64-apple-darwin`. The measured trees contained the same local pathfinder override. Linux uses the linker and environment from `scripts/linux/env.sh` and `FORGE_LINUX_ARCH=amd64` for x86-64. The Windows cross-build set `RUSTFLAGS=-Clink-arg=-Wl,--no-insert-timestamp` on both sides for comparable PE digests.
