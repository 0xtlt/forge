# Forge correctness checks, cycle 3

Baseline `3174149`, timed candidate `18dad3c`, final status propagation fix `1dffe3e`, 21 November 2026. The tests ran on an Apple silicon Mac, a native Windows x64 GNU PC and Linux arm64 and amd64 Docker containers. macOS x86_64 used Rosetta.

## Findings

| Severity | Finding | Verification | Commit |
| --- | --- | --- | --- |
| High | Forge clamped signed Windows child statuses to one byte. A native compiler failure could therefore report success to Cargo, leaving the expected executable missing. | With the actual wrapper, child statuses 256, 0xC0000005 and 0xC0000409 previously became 255, 0 and 0. The corrected wrapper preserved all three values and ordinary exits 0 and 101. | `1dffe3e` |
| High | Store inventory descended through directory links, allowing garbage collection to act on files outside the intended shard. | Inventory and GC skip links observed during directory enumeration. A shard with two directory names counts once on both Unix symlinks and Windows junctions. | `a6e6732` |
| Medium | A valid 255-character artifact name exceeded the component limit when Forge added a temporary suffix. The same limit prevented writing a producer identity, losing downstream cache reuse. | Both regressions failed on the native Windows baseline and passed on the candidate. Restored and read back both ordinary and executable artifacts below a deep store and target directory. A 255-character library retained its complete transitive identity. | `a24636d`, `dbb6b23` |
| Medium | A mixed-case compiler filename such as `Rustc.EXE` took the Cargo command path. | On Windows the baseline rejected a valid rustc invocation. The candidate returned the compiler version and also recognized mixed-case Clippy names. | `18dad3c` |
| Medium | Replaying a rustc target probe skipped requested profiler outputs. A malformed cached stdout length could also panic during replay. | Two identical self-profile probes produced one profile at baseline and two with the candidate, on both macOS and Windows. Truncated and oversized lengths now produce a cache miss. | `aafe1dc` |
| Medium for benchmark availability | Embedded Windows Python could not import the timing helper. Python's ordinary Windows paths also missed or failed to remove deep registry entries. | The isolated interpreter ran the benchmark directly. A regression counted data under a path longer than 260 characters and checked that cleanup emptied the run directory. | `331bea9` |
| Low | The encoder and wrapper tests retained temporary directories. The wrapper fixture relied on individual tests reaching their cleanup statements. | A passing baseline suite left two directories on both macOS and Windows. The candidate left zero in its dedicated temporary directory. | `4d6de03` |
| Low | Terminating a Windows front end during `forge run` left its session log behind. | The native process test waited for the compiled program to start, terminated only the front end and let the program exit. It left one log before and zero after. A late wrapper also leaves a finished session closed. | `ccfa681` |

The Windows front end keeps an open log handle with deletion on close. The operating system can clean it up even if the process exits before reaching its cleanup code. [Windows file flags](https://learn.microsoft.com/en-us/windows/win32/api/fileapi/nf-fileapi-createfilew)

## Native cache comparison

The cache benchmark built two locked realworld checkouts. Each revision fetched 15 registry archives into an empty Cargo home, rebuilt offline, restored into the second checkout and repeated a no-op build. Both revisions restored 22 of 23 units in the second checkout. Every phase and repetition produced the same executable SHA-256 within each platform. Windows used `-Clink-arg=-Wl,--no-insert-timestamp` for reproducible PE headers and a 12-job limit.

Times are independent minima in seconds from three interleaved runs per revision on shared machines. The table reports wall time and process-tree CPU.

| Platform and operation | Baseline wall / CPU | Candidate wall / CPU |
| --- | ---: | ---: |
| macOS arm64, cold build | 4.846 / 13.299 | 3.175 / 14.536 |
| macOS arm64, second checkout | 0.443 / 0.814 | 0.290 / 0.606 |
| macOS arm64, no-op | 0.052 / 0.057 | 0.028 / 0.032 |
| Windows x64, cold build | 13.671 / 49.375 | 12.365 / 49.156 |
| Windows x64, second checkout | 3.632 / 2.453 | 3.488 / 2.453 |
| Windows x64, no-op | 0.190 / 0.172 | 0.181 / 0.125 |

The separate three-round Cargo/Forge workload benchmark verified realworld and synbench output against Cargo on the Mac and the Windows PC, including the realworld installs. All 23 forge-ir tests passed in each Windows cold and warm test run. The Windows workload drivers used a 12-job cap.

Store inventory text also matched on a fixture with 700 manifests and 2,100 blobs. In 12 interleaved samples, minimum inventory wall time went from 39.5 to 40.8 ms on macOS and from 94.1 to 102.8 ms on Windows. An experiment retaining only shard paths took 33.8 ms against 33.3 ms for the committed traversal on macOS and 132.0 ms against 120.7 ms on Windows. The experiment was reverted.

## Platform coverage and limits

- macOS arm64 and x86_64 each matched LLVM for all 24 Rust programs at O0 and O3. All 14 corpus workloads also matched on arm64. Both Cargo frontend and lazy-library shell suites passed.
- Windows matched LLVM in all 68 Rust and unwind comparisons at O0 and O3. The FFI and mixed Rust ABI suites passed, including the whole-program static checks. An initial workload invocation omitted the private nightly toolchain pin. Its compiler failure exposed the exit-status bug. With the pinned toolchain, both workload outputs and the installed realworld output matched Cargo.
- Linux arm64 matched all 24 Rust programs at O0 and O3, with the CRC target feature for the inline assembly fixture. Linux x86_64 matched 23 at both levels. Its generic Rust target omits 128-bit atomics, so LLVM could not build the remaining fixture. Both Linux targets matched 40 unwind cases apiece. Linux arm64 realworld printed the same output with both backends.
- The four Darwin and Linux IR end-to-end suites used generated seeds starting at 548020 or 548021, plus the per-optimization-level offsets. Four Forge IR parser tests and the probe record decoder passed Miri.
- On Windows, Cargo extracted 744 registry source files, including a 328-character path. With an ordinary checkout and target and a deep Forge store, the second build restored 22 units and produced the same executable hash and output. With a 210-character root for the registry or target, both Cargo and Forge exited 101 while launching a compiler or build script. Deep extraction, store materialization and subprocess launch are distinct checks.

## Remaining leads

1. Identify the Windows process-launch boundary for very deep registry working directories and target build-script paths. Compare the handling of working directories and executable paths separately.
2. Verify backend identity when the plugin changes between the frontend fingerprint and a worker loading it, including the fingerprint read-error path.
3. Measure peak memory while prefetching highly compressed sidecars. Forge applies the eager-parse limit to decoded bytes but retains the decoded inputs until scanning.
