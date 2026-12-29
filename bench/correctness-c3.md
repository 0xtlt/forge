# Forge correctness checks, cycle 3

See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for performance comparisons.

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

## Platform coverage and limits

- macOS arm64 and x86_64 each matched LLVM for all 24 Rust programs at O0 and O3. All 14 corpus workloads also matched on arm64. Both Cargo frontend and lazy-library shell suites passed.
- Windows matched LLVM in all 68 Rust and unwind comparisons at O0 and O3. The FFI and mixed Rust ABI suites passed, including the whole-program static checks. An initial workload invocation omitted the private nightly toolchain pin. Its compiler failure exposed the exit-status bug.
- Linux arm64 matched all 24 Rust programs at O0 and O3, with the CRC target feature for the inline assembly fixture. Linux x86_64 matched 23 at both levels. Its generic Rust target omits 128-bit atomics, so LLVM could not build the remaining fixture. Both Linux targets matched 40 unwind cases apiece.
- The four Darwin and Linux IR end-to-end suites used generated seeds starting at 548020 or 548021, plus the per-optimization-level offsets. Four Forge IR parser tests and the probe record decoder passed Miri.
- On Windows, Cargo extracted 744 registry source files, including a 328-character path. With an ordinary checkout and target and a deep Forge store, the second build restored 22 units and produced the same executable hash and output. With a 210-character root for the registry or target, both Cargo and Forge exited 101 while launching a compiler or build script. Deep extraction, store materialization and subprocess launch are distinct checks.

## Remaining leads

1. Identify the Windows process-launch boundary for very deep registry working directories and target build-script paths. Compare the handling of working directories and executable paths separately.
2. Verify backend identity when the plugin changes between the frontend fingerprint and a worker loading it, including the fingerprint read-error path.
3. Measure peak memory while prefetching highly compressed sidecars. Forge applies the eager-parse limit to decoded bytes but retains the decoded inputs until scanning.
