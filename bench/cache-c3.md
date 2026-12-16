# Forge registry and shared-store measurements, cycle 3

Baseline `d84df10`, 21 November 2026. Windows results come from a native x86_64 MinGW PC on NTFS. The Apple silicon Mac ran both macOS targets and cross-compiled both Linux targets. Linux linking and execution used arm64 and emulated amd64 Docker containers. The machines were shared. Wall and process-tree CPU figures are independent minima in seconds. Mac process-tree CPU excludes work done by Docker.

## Windows carnet

**Final production frontend `b81b111`.** A fresh Windows carnet checkout took **47.74 s wall / 211.17 s CPU**, restoring **633 of 648 units** and copying 998.0 MB. This was one confirmation run with verified MinGW ccache active in both checkouts. Its independent cold seed started with empty Cargo, Forge and ccache state, built all 648 units and took 188.69 s wall / 1,148.53 s CPU. The 20,515,508-byte worktree PE matched the loaded image of every earlier second-checkout run. Its complete SHA-256 was `bd171f7bb73e0f4f376db070c4b5287e226e4964576f26ede5437a9dceee4b50`. The two configurations below use a different seed protocol.

**Three-round comparison before the PE copy adjustment**

| GCC configuration in the second checkout | Baseline wall / CPU | Candidate wall / CPU | Baseline → candidate restored units |
| --- | ---: | ---: | ---: |
| Default GCC, same as seed | 112.43 / 347.48 | 111.81 / 344.69 | 633 → 633 of 648 |
| Verified ccache, seed used default GCC | 63.77 / 352.28 | 52.99 / 236.42 | 598 → 633 of 648 |

The table uses three interleaved samples per revision and the initial implementation (`83a603b`), which wrote every restored artifact from a verified buffer. The final implementation uses the system copy for .exe and .dll files. The single empty-store seeds compiled all 648 units in 301.06 / 1,425.69 s at baseline and 334.97 / 1,427.25 s with the candidate. The fresh seed target contained 399 → 0 redundant Forge IR identity files. The IR itself was stored and verified.

Each revision seeded its own store from the first checkout with a populated offline registry, the same backend, default GCC and an empty target. Each timed build used the second checkout, an empty target at a fixed path and a fresh copy of that revision's seed store. The two compiler configurations alternated across rounds. The cc-rs configuration used a populated private ccache with direct mode disabled, compiler contents selected, and `cc1`, `cc1plus` and `as` in `CCACHE_EXTRAFILES`. The PowerShell configuration is in the README. Each timed ccache run recorded 161 preprocessed hits and zero misses. The one-time ccache fill took 172.79 s wall / 433.16 s CPU. All measurements used `-j12`, `--locked`, and `-Clink-arg=-Wl,--no-insert-timestamp`.

Earlier Forge versions included Cargo's watch lists in the unit key, so a script-dependent unit can miss once when upgrading an existing store. A two-unit macOS fixture checked Cargo's watch semantics. Selecting a different watched file with identical generated Rust restored one unit at baseline and both units with the candidate. Both executables printed `42` and matched byte-for-byte. Changing the newly watched file reran the script, recompiled the consumer and produced `43` with both revisions.

**Restore in isolation.** Replaying 1,670 manifest output entries totaling 1,247,339,472 bytes took **31.75 → 7.27 s** on NTFS. A release-mode Rust driver loaded the frozen manifests, sorted the outputs by SHA-256, then called the revision's production `Store::materialize` once per output in a fresh directory. These are minima of two alternating samples per revision on the complete corpus. The replay used extensionless destinations, which follow the buffered data path in the final policy. Reading and checking the blob before writing the verified buffer to a fresh temporary output avoids a second disk read. The caller can edit its copy independently of the store. Same-size corrupt blobs, missing blobs and stale outputs are covered by the store tests.

**Store inventory.** `forge store status` on a frozen Windows carnet store took 0.415 → 0.169 s. A synthetic macOS store with 700 manifests and 2,100 blobs took 0.088 → 0.070 s. These are minima of 12 alternating runs per revision. Each run returned identical inventory text. The eviction path reads current modification times when it considers deleting files.

**Artifact equality.** The two independently populated cold stores produced 20,515,508-byte PEs with identical loadable sections. Their complete SHA-256 hashes differed. The PE checksum and the trailing COFF symbol table differed, including generated symbols containing 12 different rustc temporary names. All 185 separate native objects matched. Of 14 native archives, 13 matched, with one rav1d static library differing in seven bundled kernel32 DLL import members. All 40 host proc-macro DLL import archives matched after their archive member timestamps were zeroed. All 12 timed second-checkout PEs matched through the last loaded section after neutralizing the PE checksum. Within each revision, every compiler configuration produced the identical complete PE. A separate experiment reused one fixed compiler store in the same checkout and target path. All six second-checkout runs, including both copy implementations and the explicit native cache, produced the identical complete PE SHA-256 `7d0cef43f8bae2bddc25490b395a579708b1f5375b5dae2bf8faa0f1381ac3c3`.

Both Windows PEs completed all seven carnet scenarios and failed the same two timing budgets on the shared PC (sync and importing 1,000 remote updates). The other five passed. Stripping the two binaries with MinGW objcopy produced 17,073,152-byte PEs differing only at objcopy's COFF timestamp and PE checksum.

## Realworld across checkouts

Each cell shows wall / CPU seconds, baseline → candidate. The Windows row uses the initial all-buffer restore policy. The final policy is measured immediately below the table. The harness alternated baseline and candidate for three rounds. Cold starts with an empty Cargo home, Forge store and target. Warm starts with Cargo's registry populated and a new store and target. The second worktree and independent clone start with fresh targets and share the warm store. No-op repeats the second build in place. Every phase after cold runs offline. The Mac used actual Git worktrees and an independent clone. The Windows PC used three independent directory copies.

| Target | Cold | Warm registry | Second worktree | Clone | No-op |
| --- | --- | --- | --- | --- | --- |
| macOS arm64 | 3.458 / 15.214 → 3.215 / 14.774 | 3.699 / 16.861 → 2.494 / 14.529 | 0.414 / 0.794 → 0.311 / 0.667 | 0.356 / 0.748 → 0.332 / 0.644 | 0.039 / 0.044 → 0.033 / 0.038 |
| macOS x64 | 3.839 / 16.509 → 4.609 / 16.376 | 3.647 / 16.715 → 3.417 / 16.067 | 0.408 / 0.828 → 0.401 / 0.806 | 0.483 / 0.853 → 0.366 / 0.767 | 0.041 / 0.047 → 0.041 / 0.047 |
| Linux arm64 | 4.203 / 16.916 → 4.52 / 16.553 | 2.91 / 15.65 → 3.491 / 16.544 | 0.543 / 0.596 → 0.605 / 0.68 | 0.545 / 0.592 → 0.541 / 0.608 | 0.033 / 0.038 → 0.035 / 0.04 |
| Linux x64 | 7.602 / 17.022 → 6.418 / 16.482 | 4.913 / 16.435 → 6.963 / 16.458 | 1.43 / 0.757 → 1.727 / 0.776 | 1.263 / 0.727 → 1.669 / 0.779 | 0.051 / 0.05 → 0.052 / 0.057 |
| Windows x64 GNU | 9.071 / 39.781 → 8.55 / 37.922 | 7.29 / 38.219 → 7.436 / 38.094 | 2.346 / 1.922 → 2.563 / 2 | 2.073 / 1.844 → 2.185 / 1.875 | 0.121 / 0.125 → 0.121 / 0.109 |

An additional ten-pair test isolated the fresh-target rebuild at a fixed path. Each revision started every measured iteration from its own frozen first-checkout store. Baseline → candidate minimum wall / CPU seconds were 0.274 / 0.585 → 0.274 / 0.573 on macOS arm64, 0.509 / 0.789 → 0.532 / 0.776 on macOS x64, 0.495 / 0.535 → 0.500 / 0.550 on Linux arm64 and 0.894 / 0.514 → 0.893 / 0.518 on Linux x64. Every rebuild restored 22 of 23 units and produced the same executable bytes for its target.

**Windows executable copies.** With the initial all-buffer policy, a separate nine-pair Windows run on the same frozen realworld store confirmed the small-workload regression (2.335 → 2.579 s minimum wall, 1.859 → 1.719 s minimum CPU). To isolate the cause, a single diagnostic binary alternated all three copy policies using the same inputs, store and executable path. In six samples per policy, minimum / median wall times were 2.183 / 2.201 s for the original system copy, 2.323 / 2.387 s for verified buffered writes throughout, and **2.113 / 2.165 s** for buffered data plus system copies of executables and DLLs. The final implementation selects that last policy. All 18 runs restored 22 of 23 units and produced byte-identical executables.

The separately compiled production frontend and baseline then ran at the same executable path with four interleaved fresh-target builds each. Minimum wall / CPU was 2.247 / 1.703 → 2.216 / 1.828 s. Median wall / CPU was 2.281 / 1.992 → 2.318 / 1.852 s. The 22 restored units and the complete output SHA-256 matched in all eight runs.


## Registry, offline builds and platform checks

- On macOS, a locked named sparse registry returning HTTP 503 received two requests at baseline and one with the candidate for each of `--example=demo`, `--examples` and `--all-targets`. Both tools made one request for `--lib` and `--tests`. All returned Cargo's exit code 101 and preserved the lockfile bytes. An explicit Windows target already bypassed this Apple lazy-library preflight and made one request for each selection. For ordinary examples, `cargo metadata --no-deps --offline` answers the target-selection question locally. Examples publishing an rlib fall back to Cargo's resolved unit graph, including feature and package selection. A standalone rustc program linked the feature-gated example and printed `42`.
- A second sparse registry served a feature-enabled dependency to an example build. Cargo and both Forge revisions made three GETs, printed `42` and preserved the lockfile. With a fresh target and populated Cargo home, all three built offline with zero requests. When the registry served an archive with the wrong digest, Cargo and the candidate fetched the archive once, compared with twice at baseline. All rejected the bad archive and reported a checksum error. All rejected a stale lockfile offline with zero requests.
- Normal macOS realworld cold builds made 31 GETs carrying 4.26 MB in reported response bodies, including 15 crate archives totaling 2.30 MB. All four subsequent phases made zero GETs. These counts matched baseline. The vendored realworld project built with empty private Cargo homes, a locked graph and network access disabled by Cargo. Both revisions produced the same lockfile, stdout and executable SHA-256 `31cd4624d2e40f189f30adab9cfb09d9e64927f8ca46e33d32334730d69105ce`.
- The forge-tool tests passed on macOS arm64 and x64 (48 each), Linux arm64 and x64 (45 each) and native Windows x64 (45). Both Cargo shell suites, x64 macOS end-to-end, both Linux end-to-end suites, and arm64 Linux unwind passed. At O0 and O3, all 24 Rust fixtures matched LLVM on both macOS architectures and Linux arm64 (with `+crc` for the inline-assembly fixture). On x64 Linux, 23 ran and matched. Both backends produced the same E0432 diagnostic for `atomic128.rs` because this target's standard library lacks `AtomicU128` and `AtomicI128`.
- The three-run macOS workload suite checked stdout against Cargo. Cargo / Forge cold / Forge warm wall seconds were 6.32 / 4.59 / 0.71 for realworld and 6.63 / 2.03 / 0.83 for synbench. Fresh install took 6.47 → 3.87 s and already-built install took 0.17 → 0.05 s.

Native Windows passed the full O0/O3 Rust and unwind parity suite (24 Rust programs and ten unwind programs), C FFI, Rust ABI, the build/install workload parity suite, and the configured registry test. All 30 realworld phase executables across the three rounds had SHA-256 `15aefaa19ab3da7b2c6e22c0400e433533f7001fe5deb21cf88e02debb9143ca`.

The three-run Windows workload suite compared all workload outputs with Cargo. Cargo / Forge cold / Forge warm wall seconds were 10.71 / 7.19 / 2.35 for realworld and 11.55 / 5.44 / 1.56 for synbench. Fresh install was 10.54 → 7.09 s and already-built install 0.24 → 0.13 s. The 23 forge-ir tests passed under both compilers. These measurements used the initial Windows restore policy.

## Trials and next measurements

A Windows prototype placed copies of `ccache.exe` on PATH under compiler names. A MinGW program failed to load (0xc0000139) 4.24 s into the build. The measured cc-rs configuration leaves the linker and DLL search path alone. A separate NTFS ingestion experiment tried a 128 KiB buffered copy into the store. Inserting 70 artifacts totaling 50.89 MB took 0.166 s with the existing copy and 0.179 s with the prototype, minimum of two. Neither prototype shipped.

1. Make native Windows build-script reuse automatic while preserving the exact compiler, assembler, linker and DLL lookup used by each project. Keep header preprocessing and validate native object bytes across toolchain changes.
2. Trace the 15 remaining carnet misses to their checkout-dependent inputs. Use embedded path and Rust metadata comparisons to identify which artifacts can safely move to another checkout.
3. Measure cold source extraction on Windows with archive checksum verification and Cargo's cache locking. An offline macOS realworld Cargo unit graph took 0.441 s with its 15 archives awaiting extraction and 0.194 s with their sources present, minimum of seven interleaved runs with identical graph bytes. The previous cycle's parallel extraction experiment added CPU. A range-resumption experiment also needs a final checksum and tests for stale validators and servers that ignore range requests.

## Reproduce

Build the baseline and candidate with the same nightly, private Cargo homes and separate tool directories. Each directory must contain the frontend and the matching backend. Run the following with locked worktrees and a private scratch directory. On Windows set `CARGO_BUILD_JOBS=12` and use the native GNU target.

```sh
python3 bench/worktree_cache.py --runs 3 --verify --network \
  --before "$BASE_TOOLS" --after "$NEW_TOOLS" \
  --first "$FIRST" --second "$SECOND" --clone "$CLONE" --work "$SCRATCH" \
  -- build --release --target "$TRIPLE" -j 12
```

For carnet, stage the two source trees and their relative pathfinder_simd patch in the private workspace. Measure `forge bench --no-run --locked -j 12 -p carnet-bench --bench perf --target x86_64-pc-windows-gnu` with `bench/windows/measure.c`. Reset the target and restore the seed snapshot outside the timer, then hash the PE and native objects. The timed Windows carnet frontend was `83a603b`. The subsequent example-selection change applies to the Apple library preflight. The final system-copy exception for Windows PE images is covered by the separate Windows measurements above.
