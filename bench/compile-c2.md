# Whole-program compile time, cycle 2

This historical note covers the carnet application and related compiler work. See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for the release comparisons.

**Native carnet edit:** Forge took 2.210 s wall and 5.747 s CPU. Plain Cargo took 1.921 s wall and 10.414 s CPU, with the cross-target builds stopped. These are independent minima over 4 Forge and 4 Cargo edits. Across five targets, the main before/after experiment roughly halved CPU time for the edit. Cold and no-op CPU did not improve consistently.

The comparison starts at `7808343`. An edited final crate still needs whole-program analysis. Forge now reuses an unchanged function's early optimizer result, late optimizer result and machine code, including relocations and unwind metadata. The early result is recorded after the inliner has made its decisions. A hit must match the complete SSA input, visible declarations, reachable static data and its relocations. The early pass also rechecks the callee attributes it consulted. Debug modules, unknown optimizer switches and builds without a store follow the normal compilation path.

For whole programs with at least 512 defined functions, bodies of 32 or more instructions are eligible. The compiler and target identities, CGU and dependency generation isolate the snapshots. Each is checksummed, bounded and atomically replaced. A small edit can reuse the previous generation without rewriting its entire file. Store GC accounts for these files. A change to the set or content of dependency sidecars currently starts a new generation.

## Profile and experiments

Sampling the original carnet executable compilation identified the IR lexer, memory copying, alias analysis and the serial symbol merge. One instrumented link read 362 crates and reported 20,152 functions and 5,225,719 optimizer input instructions. In addition to function reuse, Forge uses smaller lexer tokens, resumes local-symbol suffix searches at the first untried number, moves data declarations and relocations through the merge, and scans sidecar symbol references by function. CSE skips building path-clobber tables when its dominator edges inherit facts directly. The duplicate devirtualization walk was redundant because its rewrites had already run before construction of the call graph.

Matched final-rustc invocations on macOS arm64 used the same input and linker paths. The original used about 17.6 CPU seconds. Restoring late optimizer results alone used about 12.0, adding machine code reuse used about 9.5, and reusing the early pipeline brought it to about 7.5. Both string and arithmetic edits produced matching executables. These figures exclude Cargo startup and the dependency builds. A separate 600-function test changed a shared callee from a writer to a read-only function and back to a different writer. The three binaries and their outputs matched the baseline.

## Build measurements

Each cell gives **wall/process-tree CPU seconds**, independent minima over the stated sample counts. Cache-cold means empty target and Forge store with downloaded Cargo packages available. The no-op runs the identical command in the same target directory. For the edit, a literal in the final executable's source changes its output. The source path and build path are fixed for each before/after pair. The small-project matrix used five Cargo jobs, native carnet used sixteen, and the cross-target carnet pair used seven. Cargo best uses fat LTO and one codegen unit. It uses the host CPU for arm64 and `x86-64-v2` for cross-target x64 because the arm64 host's `native` processor name is invalid for an x86 compiler target.

All compilations were timed on the shared Apple Silicon Mac. Linux links and executions used the repository's Docker containers. Windows links used MinGW in Docker. Host CPU time excludes work done inside Docker. The macOS x64 rows use Cargo with the Forge backend and whole-program mode explicitly enabled, since the front-end's target list omits Intel macOS. Shared CPU contention varied substantially during this run, so cross-target wall times describe this host session. Native Windows timing still requires the PC.

The cold carnet comparison includes the cost of writing reusable function snapshots. Linux also generated the target-specific native C compiler cache on the first run, which was the candidate. The baseline then reused that compiler cache. The first Windows baseline build resumed after its MinGW installation disappeared. The Windows row uses a separate before/after pair with one private LLVM-MinGW 23.1.6 installation, empty targets and stores, eight Cargo jobs, and the committed candidate. The interrupted build contributes no timings. Timing in the matrix used the implementation immediately before the defensive bounds check for removed data references. The committed build was checked separately with the Rust corpus and matched carnet compiler replays.

### macOS arm64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| carnet | Forge before | 233.69/420.31 | 1.01/0.47 | 11.87/18.45 | 2/2/2 |
| carnet | Forge after | 399.00/427.39 | 1.84/0.52 | 14.99/8.07 | 2/2/2 |
| carnet | Cargo | 305.83/1033.81 | 0.96/0.40 | 7.16/15.10 | 1/3/3 |
| carnet | Cargo best | 214.18/720.42 | 0.33/0.32 | 79.29/64.65 | 1/3/3 |

### macOS x64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| carnet | Forge before | 545.98/451.21 | 2.18/0.47 | 24.27/19.17 | 1/3/3 |
| carnet | Forge after | 771.71/453.09 | 1.99/0.46 | 30.63/8.89 | 1/3/3 |
| carnet | Cargo | 586.40/1022.75 | 1.47/0.42 | 11.85/15.31 | 1/3/3 |
| carnet | Cargo best | 1808.06/804.56 | 0.29/0.29 | 59.09/57.98 | 1/3/2 |

### Linux arm64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| carnet | Forge before | 500.26/452.01 | 1.92/0.48 | 32.00/18.72 | 1/3/3 |
| carnet | Forge after | 779.34/500.77 | 2.31/0.49 | 33.78/8.46 | 1/3/3 |
| carnet | Cargo | 1048.02/1050.46 | 2.15/0.49 | 39.46/15.57 | 1/3/3 |
| carnet | Cargo best | 931.82/761.49 | 0.28/0.28 | 66.47/63.18 | 1/2/1 |

### Linux x64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| carnet | Forge before | 514.35/456.19 | 1.78/0.45 | 28.23/18.71 | 1/3/3 |
| carnet | Forge after | 785.38/504.44 | 2.81/0.46 | 36.87/8.50 | 1/3/3 |
| carnet | Cargo | 1113.75/1036.45 | 2.28/0.48 | 42.19/15.92 | 1/3/3 |
| carnet | Cargo best | 844.28/755.69 | 0.28/0.28 | 63.34/60.59 | 1/2/1 |

### Windows x64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| carnet | Forge before | 148.54/419.37 | 0.28/0.29 | 5.41/15.08 | 1/3/3 |
| carnet | Forge after | 56.98/376.24 | 0.29/0.29 | 4.70/5.85 | 1/3/3 |
| carnet | Cargo | 972.54/1061.98 | 2.46/0.49 | 36.25/14.93 | 1/3/3 |
| carnet | Cargo best | 336.33/747.26 | 0.29/0.28 | 56.46/54.25 | 1/2/1 |

## Validation

Both debug and release passed all 457 tests across the six affected crates. Verification after every optimizer pass passed 278 tests. The Forge Cargo and lazy-library integration suites passed. Intel macOS and the two Linux targets passed 98 end-to-end tests each. At O0 and O3, 190 operating-system/target/program executions matched LLVM. Two further Linux x64 atomic executions matched with a CX16 target, a rebuilt standard library exposing 128-bit atomics, and libatomic. Windows cross-linking produced 48 byte-identical before/after PE programs. The PC was unavailable for executing them.

The timing matrix yielded 124 byte-identical before/after comparisons, including repeated no-op and edit cases.

Raw Cargo invocations produced different executable hashes for 7 carnet cases on x86_64-apple-darwin. On Intel macOS the baseline and candidate passed different absolute backend paths in RUSTFLAGS. A fixture reproduced the difference and matched when both builds used a fixed backend path. The checked-in runner uses that fixed path.

The full Intel carnet compiler replay retained the exact Cargo-supplied crate metadata and passed both compilers through a single backend path. 3 of 3 original/edited executable SHA-256 pairs matched.

### Interleaved native carnet edits

Forge and plain Cargo compiled the same sequence of new final-crate string literals with sixteen Cargo jobs. Each retained its target and store between invocations. Independent minima are in seconds.

| Build | Edit wall/CPU | No-op wall/CPU | Samples (edit/no-op) |
|---|---:|---:|---:|
| Forge | 6.045/7.871 | 0.465/0.405 | 4/4 |
| Cargo | 6.214/15.053 | 0.659/0.403 | 4/4 |

### Native edits with the cross-target builds stopped

Forge one-file edit, minimum of 4: 2.210 s wall and 5.747 s CPU.

Forge no-op, minimum of 4: 0.247 s wall and 0.252 s CPU.

Cargo one-file edit, minimum of 4: 1.921 s wall and 10.414 s CPU.

Cargo no-op, minimum of 4: 0.252 s wall and 0.248 s CPU.

### Native carnet builds with the cross-target builds stopped

Alternating order, a fresh target and store for every cold sample, sixteen Cargo jobs, same source and output paths. Independent minima in seconds.

| Tool | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---:|---:|---:|---:|
| Forge before | 41.216/341.943 | 0.252/0.256 | 2.547/13.359 | 1/1/1 |
| Forge after | 49.484/333.271 | 0.584/0.406 | 3.908/6.962 | 2/2/2 |

3 matched executable SHA-256 pairs in this run.

## Repeat the measurements

For the native carnet comparison, provide the locked checkout and directories containing each Forge executable and its matching backend.

```sh
python3 bench/carnet_rebuild.py --target aarch64-apple-darwin --runs 3 \
  --checkout "$S/carnet/src" --before "$BASE_TOOLS" --after "$NEW_TOOLS" \
  --work "$WORK/rebuild"
```

## Remaining compile-time work

1. Reuse already parsed, pruned dependency IR across final-crate edits. The lexer and module merge still run when the source changes.
2. Cache native build-script outputs using the C compiler, selected SDK, headers and relevant environment. SQLite and WebP are the largest known carnet candidates.
3. Preserve function hits across edits inside dependencies. That requires stable declaration identities, targeted invalidation of callee summaries and tests that exercise renumbered functions and statics.
