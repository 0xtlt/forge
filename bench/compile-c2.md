# Whole-program compile time, cycle 2

**Native carnet edit:** Forge took 2.210 s wall and 5.747 s CPU. Plain Cargo took 1.921 s wall and 10.414 s CPU, with the cross-target builds stopped. These are independent minima over 4 Forge and 4 Cargo edits. Across five targets, the main before/after experiment roughly halved CPU time for the edit. Cold and no-op CPU did not improve consistently.

The comparison starts at `7808343`. An edited final crate still needs whole-program analysis. Forge now reuses an unchanged function's early optimizer result, late optimizer result and machine code, including relocations and unwind metadata. The early result is recorded after the inliner has made its decisions. A hit must match the complete SSA input, visible declarations, reachable static data and its relocations. The early pass also rechecks the callee attributes it consulted. Debug modules, unknown optimizer switches and builds without a store follow the normal compilation path.

For whole programs with at least 512 defined functions, bodies of 32 or more instructions are eligible. The compiler and target identities, CGU and dependency generation isolate the snapshots. Each is checksummed, bounded and atomically replaced. A small edit can reuse the previous generation without rewriting its entire file. Store GC accounts for these files. A change to the set or content of dependency sidecars currently starts a new generation.

## Profile and experiments

Sampling the original carnet executable compilation identified the IR lexer, memory copying, alias analysis and the serial symbol merge. One instrumented link read 362 crates and reported 20,152 functions and 5,225,719 optimizer input instructions. In addition to function reuse, Forge uses smaller lexer tokens, resumes local-symbol suffix searches at the first untried number, moves data declarations and relocations through the merge, and scans sidecar symbol references by function. CSE skips building path-clobber tables when its dominator edges inherit facts directly. The duplicate devirtualization walk was redundant because its rewrites had already run before construction of the call graph.

Matched final-rustc invocations on macOS arm64 used the same input and linker paths. The original used about 17.6 CPU seconds. Restoring late optimizer results alone used about 12.0, adding machine code reuse used about 9.5, and reusing the early pipeline brought it to about 7.5. Both string and arithmetic edits produced matching executables. These figures exclude Cargo startup and the dependency builds. A separate 600-function test changed a shared callee from a writer to a read-only function and back to a different writer. The three binaries and their outputs matched the baseline.

A four-round interleaved trial retained cycle 1's LZ4 sidecars. With an empty target and Forge store and a warm Cargo registry, compressed versus plain realworld took 2.285/12.773 versus 2.497/12.294 seconds wall/CPU cold, 0.031/0.036 versus 0.032/0.036 unchanged, and 0.288/1.031 versus 0.311/1.104 after editing. Synbench cold took 1.542/3.987 versus 1.550/4.053. Starting with an empty Cargo home as well, realworld's minimum cold wall was 8.83 seconds compressed and 9.83 plain. Disabling compression did not reproduce the suspected wall-time improvement. The compressed realworld cold used 0.479 more CPU seconds with a warm registry.

## Build measurements

Each cell gives **wall/process-tree CPU seconds**, independent minima over the stated sample counts. Cache-cold means empty target and Forge store with downloaded Cargo packages available. The no-op runs the identical command in the same target directory. For the edit, a literal in the final executable's source changes its output. The source path and build path are fixed for each before/after pair. The small-project matrix used five Cargo jobs, native carnet used sixteen, and the cross-target carnet pair used seven. Cargo best uses fat LTO and one codegen unit. It uses the host CPU for arm64 and `x86-64-v2` for cross-target x64 because the arm64 host's `native` processor name is invalid for an x86 compiler target.

All compilations were timed on the shared Apple Silicon Mac. Linux links and executions used the repository's Docker containers. Windows links used MinGW in Docker. Host CPU time excludes work done inside Docker. The macOS x64 rows use Cargo with the Forge backend and whole-program mode explicitly enabled, since the front-end's target list omits Intel macOS. Shared CPU contention varied substantially during this run, so cross-target wall times describe this host session. Native Windows timing still requires the PC.

The cold carnet comparison includes the cost of writing reusable function snapshots. Linux also generated the target-specific native C compiler cache on the first run, which was the candidate. The baseline then reused that compiler cache. The first Windows baseline build resumed after its MinGW installation disappeared. The Windows row uses a separate before/after pair with one private LLVM-MinGW 23.1.6 installation, empty targets and stores, eight Cargo jobs, and the committed candidate. The interrupted build contributes no timings. Timing in the matrix used the implementation immediately before the defensive bounds check for removed data references. The committed build was checked separately with the Rust corpus and matched carnet compiler replays.

### macOS arm64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| synbench | Forge before | 14.50/5.94 | 0.09/0.04 | 2.12/1.23 | 3/3/3 |
| synbench | Forge after | 13.52/6.14 | 0.07/0.05 | 2.32/0.70 | 3/3/3 |
| synbench | Cargo | 45.11/19.14 | 0.06/0.04 | 3.61/1.00 | 3/3/3 |
| synbench | Cargo best | 62.05/17.24 | 0.06/0.03 | 28.28/7.86 | 3/3/3 |
| realworld | Forge before | 9.36/14.79 | 0.06/0.05 | 0.66/1.31 | 3/3/3 |
| realworld | Forge after | 8.74/14.79 | 0.07/0.05 | 0.78/0.69 | 3/3/3 |
| realworld | Cargo | 18.85/27.08 | 0.07/0.04 | 1.12/1.09 | 3/3/3 |
| realworld | Cargo best | 44.05/26.38 | 0.07/0.05 | 10.09/8.06 | 3/3/3 |
| carnet | Forge before | 233.69/420.31 | 1.01/0.47 | 11.87/18.45 | 2/2/2 |
| carnet | Forge after | 399.00/427.39 | 1.84/0.52 | 14.99/8.07 | 2/2/2 |
| carnet | Cargo | 305.83/1033.81 | 0.96/0.40 | 7.16/15.10 | 1/3/3 |
| carnet | Cargo best | 214.18/720.42 | 0.33/0.32 | 79.29/64.65 | 1/3/3 |

### macOS x64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| synbench | Forge before | 24.11/6.33 | 0.07/0.03 | 2.10/1.23 | 3/3/3 |
| synbench | Forge after | 18.33/6.36 | 0.05/0.04 | 1.10/0.69 | 3/3/3 |
| synbench | Cargo | 24.40/18.17 | 0.09/0.04 | 2.71/0.99 | 3/3/3 |
| synbench | Cargo best | 53.40/16.67 | 0.13/0.04 | 29.10/7.48 | 3/3/3 |
| realworld | Forge before | 13.28/14.90 | 0.12/0.04 | 0.84/1.36 | 3/3/3 |
| realworld | Forge after | 11.88/15.10 | 0.10/0.04 | 0.61/0.71 | 3/3/3 |
| realworld | Cargo | 13.18/27.67 | 0.08/0.04 | 0.91/1.03 | 3/3/3 |
| realworld | Cargo best | 24.47/26.34 | 0.06/0.04 | 8.46/7.81 | 3/3/3 |
| carnet | Forge before | 545.98/451.21 | 2.18/0.47 | 24.27/19.17 | 1/3/3 |
| carnet | Forge after | 771.71/453.09 | 1.99/0.46 | 30.63/8.89 | 1/3/3 |
| carnet | Cargo | 586.40/1022.75 | 1.47/0.42 | 11.85/15.31 | 1/3/3 |
| carnet | Cargo best | 1808.06/804.56 | 0.29/0.29 | 59.09/57.98 | 1/3/2 |

### Linux arm64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| synbench | Forge before | 14.99/6.67 | 0.06/0.05 | 2.46/1.15 | 3/3/3 |
| synbench | Forge after | 14.92/6.60 | 0.07/0.05 | 2.33/0.66 | 3/3/3 |
| synbench | Cargo | 37.39/19.19 | 0.21/0.04 | 3.39/0.93 | 3/3/3 |
| synbench | Cargo best | 60.67/17.52 | 0.06/0.04 | 28.94/7.95 | 3/3/3 |
| realworld | Forge before | 10.81/15.56 | 0.05/0.05 | 1.23/1.25 | 3/3/3 |
| realworld | Forge after | 11.30/15.33 | 0.07/0.05 | 1.25/0.63 | 3/3/3 |
| realworld | Cargo | 16.07/27.22 | 0.08/0.05 | 1.67/0.97 | 3/3/3 |
| realworld | Cargo best | 33.89/26.33 | 0.04/0.04 | 7.89/7.61 | 3/3/3 |
| carnet | Forge before | 500.26/452.01 | 1.92/0.48 | 32.00/18.72 | 1/3/3 |
| carnet | Forge after | 779.34/500.77 | 2.31/0.49 | 33.78/8.46 | 1/3/3 |
| carnet | Cargo | 1048.02/1050.46 | 2.15/0.49 | 39.46/15.57 | 1/3/3 |
| carnet | Cargo best | 931.82/761.49 | 0.28/0.28 | 66.47/63.18 | 1/2/1 |

### Linux x64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| synbench | Forge before | 15.84/6.71 | 0.05/0.04 | 2.96/1.14 | 3/3/3 |
| synbench | Forge after | 14.93/6.68 | 0.07/0.04 | 3.23/0.65 | 3/3/3 |
| synbench | Cargo | 28.35/18.25 | 0.06/0.03 | 4.87/0.94 | 3/3/3 |
| synbench | Cargo best | 54.25/16.56 | 0.07/0.04 | 29.06/7.61 | 3/3/3 |
| realworld | Forge before | 12.65/15.95 | 0.08/0.05 | 2.09/1.31 | 3/3/3 |
| realworld | Forge after | 11.33/15.53 | 0.07/0.06 | 1.87/0.67 | 3/3/3 |
| realworld | Cargo | 16.71/28.00 | 0.06/0.05 | 2.53/0.97 | 3/3/3 |
| realworld | Cargo best | 27.80/26.76 | 0.07/0.04 | 8.84/7.87 | 3/3/3 |
| carnet | Forge before | 514.35/456.19 | 1.78/0.45 | 28.23/18.71 | 1/3/3 |
| carnet | Forge after | 785.38/504.44 | 2.81/0.46 | 36.87/8.50 | 1/3/3 |
| carnet | Cargo | 1113.75/1036.45 | 2.28/0.48 | 42.19/15.92 | 1/3/3 |
| carnet | Cargo best | 844.28/755.69 | 0.28/0.28 | 63.34/60.59 | 1/2/1 |

### Windows x64

| Project | Build | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---|---:|---:|---:|---:|
| synbench | Forge before | 13.74/5.94 | 0.06/0.04 | 2.07/1.17 | 3/3/3 |
| synbench | Forge after | 13.90/5.96 | 0.08/0.04 | 3.11/0.64 | 3/3/3 |
| synbench | Cargo | 38.07/18.21 | 0.06/0.03 | 3.56/0.87 | 3/3/3 |
| synbench | Cargo best | 58.21/16.60 | 0.06/0.04 | 25.92/7.28 | 3/3/3 |
| realworld | Forge before | 12.63/14.99 | 0.07/0.05 | 3.78/1.31 | 3/3/3 |
| realworld | Forge after | 14.06/14.92 | 0.06/0.05 | 4.07/0.67 | 3/3/3 |
| realworld | Cargo | 15.82/27.62 | 0.13/0.04 | 1.12/0.91 | 3/3/3 |
| realworld | Cargo best | 35.70/26.79 | 0.06/0.04 | 7.84/7.61 | 3/3/3 |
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

### Native small builds with the cross-target builds stopped

Independent minima in seconds, using sixteen Cargo jobs.

| Project | Compiler | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples |
|---|---|---:|---:|---:|---:|
| synbench | Forge before | 1.385/3.669 | 0.022/0.026 | 0.296/0.901 | 2/2/2 |
| synbench | Forge after | 1.398/3.722 | 0.022/0.026 | 0.267/0.505 | 2/2/2 |
| realworld | Forge before | 1.728/10.830 | 0.028/0.032 | 0.263/1.016 | 1/1/1 |
| realworld | Forge after | 1.788/11.440 | 0.028/0.032 | 0.235/0.578 | 1/1/1 |

### Native carnet builds with the cross-target builds stopped

Alternating order, a fresh target and store for every cold sample, sixteen Cargo jobs, same source and output paths. Independent minima in seconds.

| Tool | Cold wall/CPU | No-op wall/CPU | Edit wall/CPU | Samples (cold/no-op/edit) |
|---|---:|---:|---:|---:|
| Forge before | 41.216/341.943 | 0.252/0.256 | 2.547/13.359 | 1/1/1 |
| Forge after | 49.484/333.271 | 0.584/0.406 | 3.908/6.962 | 2/2/2 |

3 matched executable SHA-256 pairs in this run.

### Native Cargo front-end benchmark

The standard three-run benchmark used a fresh target for each build. Its Forge warm column reuses a store across two worktrees. Install uses realworld. Both runs checked program output.

| Project | Mode | Before wall/CPU | After wall/CPU |
|---|---|---:|---:|
| realworld | cargo | 9.46/25.70 | 41.48/28.23 |
| realworld | cargo best | 28.42/25.75 | 134.05/27.02 |
| realworld | forge cold | 5.65/15.46 | 18.41/15.75 |
| realworld | forge warm | 0.71/0.82 | 1.86/0.82 |
| synbench | cargo | 4.84/16.00 | 33.49/19.31 |
| synbench | cargo best | 11.13/11.82 | 123.67/17.48 |
| synbench | forge cold | 1.70/4.05 | 8.35/5.93 |
| synbench | forge warm | 0.43/0.41 | 1.33/0.61 |
| realworld | cargo install | 10.47/27.28 | 36.15/28.51 |
| realworld | forge install | 5.67/15.32 | 17.95/16.18 |
| realworld | cargo install, built | 0.18/0.07 | 0.31/0.08 |
| realworld | forge install, built | 0.05/0.04 | 0.08/0.04 |

## Repeat the measurements

`python3 bench/cargo_vs_forge.py --runs 3 --work "$WORK/cvf" --input "$S/big.rs"` also checks the installed and built programs' output. For the native carnet comparison, provide the locked checkout and directories containing each Forge executable and its matching backend.

```sh
python3 bench/carnet_rebuild.py --target aarch64-apple-darwin --runs 3 \
  --checkout "$S/carnet/src" --before "$BASE_TOOLS" --after "$NEW_TOOLS" \
  --work "$WORK/rebuild"
```

### Native Windows commands pending

The SSH key agent declined the single signing request. On the Windows PC, use the matched nightly from `forge-round-env.cmd`. These commands run inside `C:\forge`, with the candidate at the checkout root, baseline `7808343` under `target\p1-before-src`, the locked portable carnet source under `target\carnet-src`, and the synbench input under `target\big.rs`. The carnet checkout must have its pathfinder patch available locally. From the Mac the Windows command lines can be sent individually with `path/to/win.sh run forge 'call forge-round-env.cmd && ...'`.

```bat
cd /d C:\forge
call forge-round-env.cmd
set CARGO_BUILD_JOBS=16
set FORGE_EXPERIMENTAL_WINDOWS=1
cargo build --manifest-path target\p1-before-src\Cargo.toml --target-dir target\p1-before --release -j 16 -p forge-tool -p rustc_codegen_forge
cargo build --target-dir target --release -j 16 -p forge-tool -p rustc_codegen_forge
cargo test --target-dir target --release -j 16 -p forge-ir -p forge-opt -p forge-codegen -p forge -p forge-tool -p rustc_codegen_forge
powershell -NoProfile -ExecutionPolicy Bypass -File scripts\windows\test-x64.ps1 -Backend target\release\rustc_codegen_forge.dll -Suite All
python bench\cargo_vs_forge.py --runs 3 --work target\p1-cvf --input target\big.rs
python bench\carnet_rebuild.py --runs 3 --jobs 16 --target x86_64-pc-windows-gnu --checkout target\carnet-src --before target\p1-before\release --after target\release --work target\p1-rebuild
```

## Remaining compile-time work

1. Reuse already parsed, pruned dependency IR across final-crate edits. The lexer and module merge still run when the source changes.
2. Cache native build-script outputs using the C compiler, selected SDK, headers and relevant environment. SQLite and WebP are the largest known carnet candidates.
3. Preserve function hits across edits inside dependencies. That requires stable declaration identities, targeted invalidation of callee summaries and tests that exercise renumbered functions and statics.
