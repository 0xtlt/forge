# Forge registry and shared-store measurements, cycle 3

This historical note covers the carnet application and related compiler work. See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for the release comparisons.

Baseline `d84df10`, 21 November 2026. Windows results come from a native x86_64 MinGW PC on NTFS. The Apple silicon Mac ran both macOS targets and cross-compiled both Linux targets. Linux linking and execution used arm64 and emulated amd64 Docker containers. The machines were shared. Wall and process-tree CPU figures are independent minima in seconds. Mac process-tree CPU excludes work done by Docker.

## Windows carnet

**Final production frontend `b81b111`.** A fresh Windows carnet checkout took **47.74 s wall / 211.17 s CPU**, restoring **633 of 648 units** and copying 998.0 MB. This was one confirmation run with verified MinGW ccache active in both checkouts. Its independent cold seed started with empty Cargo, Forge and ccache state, built all 648 units and took 188.69 s wall / 1,148.53 s CPU. The 20,515,508-byte worktree PE matched the loaded image of every earlier second-checkout run. Its complete SHA-256 was `bd171f7bb73e0f4f376db070c4b5287e226e4964576f26ede5437a9dceee4b50`. The two configurations below use a different seed protocol.

**Three-round comparison before the PE copy adjustment**

| GCC configuration in the second checkout | Baseline wall / CPU | Candidate wall / CPU | Baseline -> candidate restored units |
| --- | ---: | ---: | ---: |
| Default GCC, same as seed | 112.43 / 347.48 | 111.81 / 344.69 | 633 -> 633 of 648 |
| Verified ccache, seed used default GCC | 63.77 / 352.28 | 52.99 / 236.42 | 598 -> 633 of 648 |

The table uses three interleaved samples per revision and the initial implementation (`83a603b`), which wrote every restored artifact from a verified buffer. The final implementation uses the system copy for .exe and .dll files. The single empty-store seeds compiled all 648 units in 301.06 / 1,425.69 s at baseline and 334.97 / 1,427.25 s with the candidate. The fresh seed target contained 399 -> 0 redundant Forge IR identity files. The IR itself was stored and verified.

Each revision seeded its own store from the first checkout with a populated offline registry, the same backend, default GCC and an empty target. Each timed build used the second checkout, an empty target at a fixed path and a fresh copy of that revision's seed store. The two compiler configurations alternated across rounds. The cc-rs configuration used a populated private ccache with direct mode disabled, compiler contents selected, and `cc1`, `cc1plus` and `as` in `CCACHE_EXTRAFILES`. The PowerShell configuration is in the README. Each timed ccache run recorded 161 preprocessed hits and zero misses. The one-time ccache fill took 172.79 s wall / 433.16 s CPU. All measurements used `-j12`, `--locked`, and `-Clink-arg=-Wl,--no-insert-timestamp`.

Earlier Forge versions included Cargo's watch lists in the unit key, so a script-dependent unit can miss once when upgrading an existing store. A two-unit macOS fixture checked Cargo's watch semantics. Selecting a different watched file with identical generated Rust restored one unit at baseline and both units with the candidate. Both executables printed `42` and matched byte-for-byte. Changing the newly watched file reran the script, recompiled the consumer and produced `43` with both revisions.

**Restore in isolation.** Replaying 1,670 manifest output entries totaling 1,247,339,472 bytes took **31.75 -> 7.27 s** on NTFS. A release-mode Rust driver loaded the frozen manifests, sorted the outputs by SHA-256, then called the revision's production `Store::materialize` once per output in a fresh directory. These are minima of two alternating samples per revision on the complete corpus. The replay used extensionless destinations, which follow the buffered data path in the final policy. Reading and checking the blob before writing the verified buffer to a fresh temporary output avoids a second disk read. The caller can edit its copy independently of the store. Same-size corrupt blobs, missing blobs and stale outputs are covered by the store tests.

**Store inventory.** `forge store status` on a frozen Windows carnet store took 0.415 -> 0.169 s.

**Artifact equality.** The two independently populated cold stores produced 20,515,508-byte PEs with identical loadable sections. Their complete SHA-256 hashes differed. The PE checksum and the trailing COFF symbol table differed, including generated symbols containing 12 different rustc temporary names. All 185 separate native objects matched. Of 14 native archives, 13 matched, with one rav1d static library differing in seven bundled kernel32 DLL import members. All 40 host proc-macro DLL import archives matched after their archive member timestamps were zeroed. All 12 timed second-checkout PEs matched through the last loaded section after neutralizing the PE checksum. Within each revision, every compiler configuration produced the identical complete PE. A separate experiment reused one fixed compiler store in the same checkout and target path. All six second-checkout runs, including both copy implementations and the explicit native cache, produced the identical complete PE SHA-256 `7d0cef43f8bae2bddc25490b395a579708b1f5375b5dae2bf8faa0f1381ac3c3`.

Both Windows PEs completed all seven carnet scenarios and failed the same two timing budgets on the shared PC (sync and importing 1,000 remote updates). The other five passed. Stripping the two binaries with MinGW objcopy produced 17,073,152-byte PEs differing only at objcopy's COFF timestamp and PE checksum.

## Registry, offline builds and platform checks

- On macOS, a locked named sparse registry returning HTTP 503 received two requests at baseline and one with the candidate for each of `--example=demo`, `--examples` and `--all-targets`. Both tools made one request for `--lib` and `--tests`. All returned Cargo's exit code 101 and preserved the lockfile bytes. An explicit Windows target already bypassed this Apple lazy-library preflight and made one request for each selection. For ordinary examples, `cargo metadata --no-deps --offline` answers the target-selection question locally. Examples publishing an rlib fall back to Cargo's resolved unit graph, including feature and package selection. A standalone rustc program linked the feature-gated example and printed `42`.
- A second sparse registry served a feature-enabled dependency to an example build. Cargo and both Forge revisions made three GETs, printed `42` and preserved the lockfile. With a fresh target and populated Cargo home, all three built offline with zero requests. When the registry served an archive with the wrong digest, Cargo and the candidate fetched the archive once, compared with twice at baseline. All rejected the bad archive and reported a checksum error. All rejected a stale lockfile offline with zero requests.
- The forge-tool tests passed on macOS arm64 and x64 (48 each), Linux arm64 and x64 (45 each) and native Windows x64 (45). Both Cargo shell suites, x64 macOS end-to-end, both Linux end-to-end suites, and arm64 Linux unwind passed. At O0 and O3, all 24 Rust fixtures matched LLVM on both macOS architectures and Linux arm64 (with `+crc` for the inline-assembly fixture). On x64 Linux, 23 ran and matched. Both backends produced the same E0432 diagnostic for `atomic128.rs` because this target's standard library lacks `AtomicU128` and `AtomicI128`.

Native Windows passed the full O0/O3 Rust and unwind parity suite (24 Rust programs and ten unwind programs), C FFI, Rust ABI, the build/install workload parity suite, and the configured registry test.

## Trials and next measurements

A Windows prototype placed copies of `ccache.exe` on PATH under compiler names. A MinGW program failed to load (0xc0000139) 4.24 s into the build. The measured cc-rs configuration leaves the linker and DLL search path alone. A separate NTFS ingestion experiment tried a 128 KiB buffered copy into the store. Inserting 70 artifacts totaling 50.89 MB took 0.166 s with the existing copy and 0.179 s with the prototype, minimum of two. Neither prototype shipped.

1. Make native Windows build-script reuse automatic while preserving the exact compiler, assembler, linker and DLL lookup used by each project. Keep header preprocessing and validate native object bytes across toolchain changes.
2. Trace the 15 remaining carnet misses to their checkout-dependent inputs. Use embedded path and Rust metadata comparisons to identify which artifacts can safely move to another checkout.
3. Measure cold source extraction on Windows with archive checksum verification and Cargo's cache locking.

## Reproduce

Build the baseline and candidate with the same nightly, private Cargo homes and separate tool directories. Each directory must contain the frontend and the matching backend. Run the following with locked worktrees and a private scratch directory. On Windows set `CARGO_BUILD_JOBS=12` and use the native GNU target.

```sh
python3 bench/worktree_cache.py --runs 3 --verify --network \
  --before "$BASE_TOOLS" --after "$NEW_TOOLS" \
  --first "$FIRST" --second "$SECOND" --clone "$CLONE" --work "$SCRATCH" \
  -- build --release --target "$TRIPLE" -j 12
```

For carnet, stage the two source trees and their relative pathfinder_simd patch in the private workspace. Measure `forge bench --no-run --locked -j 12 -p carnet-bench --bench perf --target x86_64-pc-windows-gnu` with `bench/windows/measure.c`. Reset the target and restore the seed snapshot outside the timer, then hash the PE and native objects. The timed Windows carnet frontend was `83a603b`. The subsequent example-selection change applies to the Apple library preflight. The final system-copy exception for Windows PE images is covered by the separate Windows measurements above.
