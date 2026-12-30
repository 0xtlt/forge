# Registry and shared-store measurements

This historical note covers the carnet application and related compiler work. See the [Forge 0.3.0 measurements](../docs/benchmarks.md) for the release comparisons.

Baseline `7973e07`, November 20, 2026. Times are elapsed seconds. Both machines
were shared. The Mac used two Git worktrees. The Windows GNU PC used two copies
of the same tree. Each second checkout started with an empty target directory.
Both carnet trees included the benchmark's local `pathfinder_simd` patch.

| Machine and project | Empty Cargo home and store | Warm Cargo, empty store | Second checkout, shared store | Cold store MB | Cargo home MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mac arm64, carnet | 74.39 -> 55.73 | 59.77 -> 33.52 | 45.39 -> 20.72 | 1,325.77 -> 982.52 | 341.32 |
| Windows x64, carnet | 489.72 -> 279.84 | 262.89 -> unavailable | 158.86 -> unavailable | 1,539.15 -> 1,198.61 | 418.09 |

Mac carnet shows minima across at least three samples of each version. Windows carnet had one sample per
reported cell and required `FORGE_LAZY_LIBS=0` because the baseline's default
link failed. Its second-checkout baseline recreated the original target path.
SSH authentication failed during the candidate warm run.
Disk columns are logical decimal megabytes including store metadata and
Cargo's index, archives and extracted sources. APFS can share physical blocks
with targets.

Plain Cargo on Mac took 311.97 / 159.89 / 94.23 seconds for carnet (one sample per
case), in the same cold, warm and second-checkout order.

The Mac restored 625 of 640 units in carnet. The
Windows baseline restored 629 of 645. Build scripts still run in a fresh
target directory.

An independent Mac carnet clone restored 625 of 640 units in 175.66 seconds under heavier load
(single candidate sample).

### Network and parity

| Locked, cold dependency graph | GETs | Reported response bytes | Crate archives |
| --- | ---: | ---: | ---: |
| carnet, Mac | 1,308 | 96,398,485 | 474 |
| carnet, Windows | 1,311 | 104,538,299 | 477 |

These counts come from Cargo's HTTP diagnostics for the selected unit graph.
All cold GETs used HTTP/2 on the Mac and HTTP/1.1 on this Windows toolchain.
The warm queries made zero GETs. Response lengths exclude headers and TLS.

With the index and archives present and Cargo offline on Mac, generating
the unit graph for carnet's 474 crates took 11.25 seconds with extraction and
0.60 seconds with sources present (minimum of three). Both timings include the
unit-graph query. Inflating the same 474 archives to memory without creating
files took 0.64 seconds with one worker and 0.21 with four. File creation
and Cargo's package processing merit separate measurement.

For simple workspace selections, Forge asks Cargo for local target metadata
using `--no-deps`, leaving dependency resolution to the build.
[Cargo metadata reference](https://doc.rust-lang.org/cargo/commands/cargo-metadata.html)

An alternate sparse registry recorded 11 GETs and 1,875,956 response bytes for
both versions on a successful library build. With registry retries disabled,
an unavailable index received two requests before and one after. Vendored
dependencies built with an empty Cargo home under `--offline --locked`.
A dependency explicitly assigned to a named sparse registry made three
requests cold and zero offline with Cargo and both Forge versions.
A deliberately truncated archive was fetched again in full and the lock
file stayed intact. Cargo still handles authentication, transport, archive
verification, extraction and source replacement.

A path-install test offered a newer compatible dependency than the locked
one and returned a transient HTTP 503 for the first archive request.
Cargo and both Forge versions retried and installed the pinned version
without changing the project's lockfile, with and without `--locked`.

Mac carnet hashes
matched at the same paths. A separate run of the supplied carnet harness
on the private source copy produced a 13,359,648-byte binary both times,
SHA-256 `109bd1f84680d5a2ae98d2dbf2cef38a609a859df3f09507a98ef173597dd409`
(114.98 seconds before, 91.91 after).

### Native-cache experiment

An explicit Xcode `clang-cache` wrapper for cc-rs reduced a second carnet
worktree's CPU time from 121.67 to 92.51 seconds (wall 166.89 to 68.13, one
pair). Both executables matched their respective uncached build at the same
path. A repeat compile of bundled SQLite alone took 0.11 seconds. The test
used the real Xcode clang, the SDK selected by `xcrun --show-sdk-path`, and
a private `LLVM_CACHE_CAS_PATH`. Replacing `/usr/bin/cc` without reproducing
its SDK selection changed object bytes in a separate probe. Automatic
selection remains an open problem.

### Reproduce

Prepare two copies of the same locked source and two directories, each
containing a Forge executable and its matching backend. For example, on Mac:

```sh
python3 bench/worktree_cache.py --runs 3 --network \
  --before "$BASE_TOOLS" --after "$NEW_TOOLS" \
  --first "$TREE_A" --second "$TREE_B" --work "$SCRATCH" \
  -- build --release --target aarch64-apple-darwin
```

For carnet, use `bench -p carnet-bench --bench perf --no-run --target TRIPLE`.
On the Windows GNU PC use its private Python and toolchain, and the target
`x86_64-pc-windows-gnu`. Each round emits JSON with wall time, cache sizes and
Forge's hit counts. The two warm cases run with Cargo networking disabled.
