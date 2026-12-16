# Registry and shared-store measurements

Baseline `7973e07`, November 20, 2026. Times are elapsed seconds. Both machines
were shared. The Mac used two Git worktrees. The Windows GNU PC used two copies
of the same tree. Each second checkout started with an empty target directory.
Both carnet trees included the benchmark's local `pathfinder_simd` patch.

| Machine and project | Empty Cargo home and store | Warm Cargo, empty store | Second checkout, shared store | Cold store MB | Cargo home MB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Mac arm64, realworld | 4.75 → 5.86 | 3.79 → 5.30 | 0.43 → 0.48 | 47.42 → 38.67 | 16.28 |
| Mac arm64, carnet | 74.39 → 55.73 | 59.77 → 33.52 | 45.39 → 20.72 | 1,325.77 → 982.52 | 341.32 |
| Windows x64, realworld | 11.82 → 11.74 | 8.76 → 9.28 | 4.99 → 3.70 | 53.55 → 44.30 | 16.28 |
| Windows x64, carnet | 489.72 → 279.84 | 262.89 → unavailable | 158.86 → unavailable | 1,539.15 → 1,198.61 | 418.09 |

Mac realworld shows minima from three matched rounds. Windows realworld had
three cold and warm samples per version. Its second-checkout baseline uses
the two samples with distinct target paths. Mac carnet shows minima across
at least three samples of each version. Windows carnet had one sample per
reported cell and required `FORGE_LAZY_LIBS=0` because the baseline's default
link failed. Its second-checkout baseline recreated the original target path.
SSH authentication failed during the candidate warm run.
Disk columns are logical decimal megabytes including store metadata and
Cargo's index, archives and extracted sources. APFS can share physical blocks
with targets.

Plain Cargo on Mac took 10.47 / 7.18 / 7.16 seconds for realworld (minimum
of three) and 311.97 / 159.89 / 94.23 seconds for carnet (one sample per
case), in the same cold, warm and second-checkout order.

With spaces in both target paths, realworld went from zero hits to 19 of 23
in a second checkout. Wall time fell from 4.84 to 2.06 seconds on Mac and
7.09 to 5.81 on Windows. The Mac restored 625 of 640 units in carnet. The
Windows baseline restored 629 of 645. Build scripts still run in a fresh
target directory.

An independent Mac `git clone --local` with a new target restored 22 of 23
realworld units in 0.74 seconds before and 0.97 seconds after. A separate
carnet clone restored 625 of 640 units in 175.66 seconds under heavier load
(single candidate sample).

On Mac, an age sweep over 700 live manifests (12.0 MB of manifest text)
fell from 0.259 to 0.126 seconds. Clearing the same synthetic store with
`forge store gc --all` fell from 0.321 to 0.194 seconds, minimum of three.
With a warm registry and empty Forge store, a separate four-pair realworld
run used a minimum of 15.32 CPU seconds before and 15.30 after.

The separate `bench/cargo_vs_forge.py --runs 3` suite gave these wall times
with its own cache setup. The three build columns are Cargo, Forge with a
cold store, and Forge in the second checkout.

| Machine and version | realworld, s | synbench, s | Fresh install, Cargo / Forge, s |
| --- | ---: | ---: | ---: |
| Mac baseline | 5.75 / 2.82 / 0.66 | 3.83 / 1.66 / 0.40 | 4.55 / 3.14 |
| Mac candidate | 5.38 / 3.70 / 0.50 | 5.45 / 2.55 / 0.50 | 5.18 / 3.88 |
| Windows candidate | 20.52 / 10.71 / 3.54 | 21.69 / 7.12 / 2.17 | 16.64 / 14.51 |

### Network and parity

| Locked, cold dependency graph | GETs | Reported response bytes | Crate archives |
| --- | ---: | ---: | ---: |
| realworld, either machine | 31 | 4,256,706 | 15 |
| carnet, Mac | 1,308 | 96,398,485 | 474 |
| carnet, Windows | 1,311 | 104,538,299 | 477 |

These counts come from Cargo's HTTP diagnostics for the selected unit graph.
All cold GETs used HTTP/2 on the Mac and HTTP/1.1 on this Windows toolchain.
All four warm queries made zero GETs. Response lengths exclude headers and TLS.

With the index and archives present and Cargo offline on Mac, generating
the realworld unit graph took 0.60 seconds when 15 crates needed extraction
and 0.19 seconds with sources present. Carnet's 474 crates took 11.25 and
0.60 seconds respectively (minimum of three). Both timings include the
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

Realworld executable hashes matched for all five target triples. The Windows
comparison used identical GNU linker timestamp settings. Mac carnet hashes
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
