# Benchmarks

## Forge 0.3.0

These December 2026 measurements cover real applications and libraries in
[all nine languages](cli.md#language-drivers). They combine the release
candidate runs with follow-up measurements of the affected drivers. Each
table compares the same inputs on the same host. The numbers describe
those workloads and builds. They are not a timing run of a single final
binary.

- [Linux](#linux-x86-64) covers ripgrep, SQLite, Zstd, simdjson, Ninja and bgrep.
- [macOS](#macos-arm64) covers ZLS, esbuild, swift-format, FMDB and simdjson with Foundation.
- [Forge Alloc](#forge-alloc) compares memory use and time on a Rust parser.
- [Forge Std](#forge-std) covers all eight Rust modules, from decoding and
  [cold Cargo builds](#cold-cargo-builds) to [regex search](#utf-8-regex-search).

### Reading the tables

Times are **median wall times in milliseconds** unless marked otherwise.
Change is `100 * (Forge median / native median - 1)` using unrounded
measurements. A negative change means less time or memory. Wins count
individual pairs in which Forge finished sooner. The Ninja table also
shows the median of the changes computed within each pair.

A cold build starts with fresh project outputs and caches. Dependencies
and toolchains are ready before timing. The OS page cache stays in place.
An edit rebuilds one changed source file and links the result. A warm
build repeats the command with no edit. Tests alternate tool order, omit
warm-ups and check outputs outside the timed interval. A small difference
or a short series can reflect ordinary run-to-run variation.

### Linux x86-64

The main Linux runs used Debian 13 on an AMD Ryzen 7 PRO 8700GE with
eight cores and 16 threads. Ninja and a second bgrep run used a shared
Ryzen 7 2700X. Compare each row with its own baseline.

#### Rust

The same `nightly-2026-11-13` toolchain built ripgrep 15.1.0 with Cargo
and LLVM, Forge 0.2.4 and Forge 0.3.0. All three ran
`build --release --locked --offline`. Forge ran with LLVM fallback disabled.
A cold build compiled 42 units. A comment in `crates/core/main.rs` rebuilt one.

| ripgrep 15.1.0 | Cargo + LLVM | Forge 0.2.4 | Forge 0.3.0 | Change vs Cargo | Change vs 0.2.4 | Pairs per comparison |
|---|---:|---:|---:|---:|---:|---:|
| Cold build | 7267.782 | 4195.032 | 3891.805 | -46.45% | -7.23% | 7 |
| Edit | 2332.544 | 657.201 | 584.352 | -74.95% | -11.08% | 15 |
| Search 74 MB | 83.739 | 83.285 | 79.834 | -4.66% | -4.14% | 30 |
| Search 908 files | 54.635 | 54.194 | 52.301 | -4.27% | -3.49% | 30 |

The directory search found 158,708 matches in 905 files. Concatenating
the sorted Rust sources twice with line separators produced a 74,187,142-byte
file and 317,416 matches. The measured Forge executable passed all 329
upstream integration tests. It occupied 11,370,656 bytes, compared with
31,083,648 for Cargo and LLVM and 10,983,840 for Forge 0.2.4.

#### C and C++

Both sides used the same two-job Make graph, Clang or Clang++ 23.1.1,
`-O2 -DNDEBUG` and LLD. Each edit added one unused enum declaration.
Object timestamps confirmed a single recompilation. Clang supplied the
frontend for Forge, which generated every measured object.

| Project | Operation | Clang | Forge | Change | Wins |
|---|---|---:|---:|---:|---:|
| SQLite 3.55.0 | Cold build | 8801.834 | 2388.613 | -72.86% | 7/7 |
| SQLite | Edit | 1932.162 | 541.707 | -71.96% | 11/11 |
| SQLite | SQL and FTS5 | 115.442 | 111.650 | -3.28% | 14/15 |
| Zstd 1.6.0 | Cold build | 3031.980 | 2803.857 | -7.52% | 7/7 |
| Zstd | Edit | 221.935 | 165.334 | -25.50% | 11/11 |
| Zstd | Compress and decompress | 120.525 | 118.658 | -1.55% | 13/15 |
| simdjson 5.6.0 | Cold build | 4407.086 | 1932.077 | -56.16% | 7/7 |
| simdjson | Edit | 777.631 | 347.034 | -55.37% | 11/11 |
| simdjson | Parse DOM | 17.673 | 17.035 | -3.61% | 14/15 |

SQLite built the amalgamation and shell. The in-memory database received
50,000 rows, an index and an FTS5 table. The workload checked aggregates,
search results and database integrity. Zstd built 41 C objects, compressed
24,641,536 bytes at level 5 on one thread and reproduced the input exactly.
The simdjson reader checked fields and sums across 250,000 objects. It
reused the verified preamble on all 11 edits.

#### Ninja

Ninja 1.13.2 used `make -j2`, Clang++ 23.1.1, C++17 and `-O2 -DNDEBUG`.
All 32 translation units went through Forge. The executable scheduled
16,384 targets in a dry run. The two builds produced identical output and
exit status. An independent trace showed two Clang preprocessing queries
across the build after [sharing compiler queries](cli.md#compiler-queries-and-dependency-files).

| Ninja 1.13.2 | Clang++ | Forge | Change | Median paired change | Wins |
|---|---:|---:|---:|---:|---:|
| Cold build | 43446.73 | 13217.45 | -69.58% | -24.06% | 5/5 |
| Edit | 1936.39 | 1434.16 | -25.94% | -32.85% | 5/7 |
| Schedule targets | 126.80 | 116.09 | -8.44% | -7.48% | 11/15 |

Load changed substantially during this run. The **24.06% median reduction
within cold pairs** better represents a typical paired build. A short
simdjson control on this shared host went the other way at run time
(88.96 ms with Clang++ and 95.57 ms with Forge, 1/4 wins). The main
simdjson series above ran separately on the 8700GE.

#### Blood

The official bgrep 0.1.9 application used Blood 0.0.26 and Clang/LLD
23.1.9. Both builds used `BLOOD_JOBS=4` and `BLOOD_CALLS=off`. Forge used
four threads and required verified application objects for this comparison.
A normal [Blood build](blood.md) enables Forge by default. The explicit
mode below makes any unsupported application job fail the check.

```sh
blood build bgrep.main --release -o bgrep
forge blood --forge-mode=forge build bgrep.main --release -o bgrep
```

| Host | Operation | Blood | Forge | Change | Wins |
|---|---|---:|---:|---:|---:|
| 8700GE | Cold build | 13825.174 | 8973.281 | -35.09% | 7/7 |
| 8700GE | Warm build | 32.442 | 13.912 | -57.12% | 15/15 |
| 8700GE | Search 908 files | 301.470 | 261.117 | -13.39% | 30/30 |
| 2700X | Cold build | 35387.362 | 19442.070 | -45.06% | 5/5 |
| 2700X | Warm build | 52.360 | 34.771 | -33.59% | 11/11 |
| 2700X | Search 908 files | 719.393 | 620.727 | -13.72% | 15/15 |

The second series repeated the test after additional checks on source files,
link inputs and published output. It ran under load and reproduced both
executables byte for byte. The warm path verified 106 application objects
without relinking. Both searches returned the same 37,739 bytes as ripgrep.
To repeat the directory search, run the following from the source corpus.

```sh
bgrep --no-config --color=never --sort path --type rust --count-matches \
  '\b(?:[a-zA-Z_][a-zA-Z0-9_]*::){1,4}[a-zA-Z_][a-zA-Z0-9_]*\b' crates
```

### macOS arm64

The Apple M4 Pro had 48 GiB of RAM and ran macOS 27.2.1 with Xcode 27.3.
The Go and Swift follow-up builds used their default modes. The Foundation
workloads are clients of the named libraries. Their inputs and the source
trees used for formatting and bundling were generated for repeatability.
The checks compared complete outputs and exit status.

#### Zig

Zig 0.17.1 built ZLS 0.17.1 with `build -j2 -Doptimize=fast -Dversion-string=0.17.1`.
The first series set `FORGE_ZIG_DEBUG_LINES=1` to let Forge compile the
[host tools](zig.md) with line tables. The second kept Zig's default host
tools. The server used the same optimization setting in both series.

| ZLS 0.17.1 | Operation | Zig | Forge | Change | Wins |
|---|---|---:|---:|---:|---:|
| Host line tables | Cold build | 77246.596 | 19336.892 | -74.97% | 6/6 |
| Host line tables | Edit | 37261.631 | 4703.707 | -87.38% | 10/10 |
| Host line tables | Warm build | 137.479 | 104.719 | -23.83% | 10/10 |
| Host line tables | LSP session | 68.595 | 67.636 | -1.40% | 20/30 |
| Default host tools | Cold build | 75872.122 | 43428.687 | -42.76% | 5/5 |
| Default host tools | Edit | 41434.873 | 5145.172 | -87.58% | 8/8 |
| Default host tools | Warm build | 133.804 | 128.505 | -3.96% | 7/8 |
| Default host tools | LSP session | 63.413 | 62.656 | -1.19% | 11/20 |

The session checked initialization, formatting edits to a file with
4,096 functions and shutdown. The check reapplied the edits and compared
the resulting source. The small runtime difference varied between runs.

#### Go

Go 1.27.5 built esbuild v0.28.2 with `CGO_ENABLED=0` and
`build -trimpath -buildvcs=false -mod=readonly -o product ./cmd/esbuild`.
The [Go compiler package](go-toolchains.md) was ready before timing.
Forge emitted 245 of the 3,163 functions reported for the cold build.
Go compiled the rest. The executable bundled and minified 256 TypeScript
modules plus their entry point and produced 1,148,350 identical output bytes.

| esbuild v0.28.2 | Go | Forge | Change | Wins |
|---|---:|---:|---:|---:|
| Cold build | 3826.097 | 3847.622 | +0.56% | 4/6 |
| Warm build | 71.350 | 75.456 | +5.75% | 4/10 |
| Bundle | 23.374 | 22.524 | -3.64% | 19/30 |
| Cold build, longer repeat | 3697.798 | 3646.520 | -1.39% | 11/12 |
| Warm build, longer repeat | 69.357 | 69.112 | -0.35% | 16/30 |
| Bundle, repeat | 21.259 | 21.087 | -0.81% | 21/30 |

The warm result depended on tool order. These data do not establish a
consistent advantage for an unchanged Go build. The edit test changed
the version string while keeping its length constant. All 40 edits reused
the link layout, and each binary matched its own full link byte for byte.

| Version string length | Go edit | Forge edit | Change | Wins |
|---|---:|---:|---:|---:|
| 6 bytes | 329.461 | 263.611 | -19.99% | 10/10 |
| 8 bytes | 321.770 | 259.384 | -19.39% | 10/10 |
| 9 bytes | 328.121 | 259.670 | -20.86% | 10/10 |
| 15 bytes | 325.678 | 256.832 | -21.14% | 10/10 |

#### Swift

Apple Swift 6.4.4 built swift-format 6.4.4 in release mode with SwiftPM's
`native` build system, local dependencies and two jobs. Forge compiled 414
Swift objects on a cold build. Changing the executable's version source
rebuilt 18 objects. The runtime command formatted 48 files recursively
and checked all 1,536 functions.

| swift-format 6.4.4 | Swift | Forge | Change | Wins |
|---|---:|---:|---:|---:|
| Cold build | 148424.960 | 116216.464 | -21.70% | 2/2 |
| Edit | 2442.150 | 1685.591 | -30.98% | 10/10 |
| Warm build | 573.408 | 270.273 | -52.87% | 10/10 |
| Format | 321.428 | 315.758 | -1.76% | 27/30 |

The cold result has only two pairs. The edit changed the executable.
Rebuilding a library used by multiple targets can involve more work.

#### Objective-C and Objective-C++

Apple Clang and Clang++ 21.0.0 supplied the native baselines and the
frontends for Forge. Both used `make -j2`, `-O2 -DNDEBUG`, ARC and
Foundation. The Objective-C++ client used C++20.

| Project | Operation | Apple Clang | Forge | Change | Wins |
|---|---|---:|---:|---:|---:|
| FMDB 2.7.12 | Cold build | 643.814 | 569.529 | -11.54% | 6/6 |
| FMDB | Edit | 228.817 | 206.625 | -9.70% | 11/11 |
| FMDB | SQL and FTS5 | 243.477 | 240.866 | -1.07% | 24/30 |
| simdjson 5.6.0 + Foundation | Cold build | 1563.890 | 1164.509 | -25.54% | 6/6 |
| simdjson + Foundation | Edit | 1013.510 | 978.863 | -3.42% | 10/11 |
| simdjson + Foundation | Parse and group | 105.364 | 104.203 | -1.10% | 21/30 |

FMDB used the system SQLite 3.54.0 library. It inserted 50,000 rows,
read them as dictionaries, checked 61 aggregates, ran a full-text search
and verified database integrity. A further 120 pairs gave 243.600 ms with
Apple Clang and 240.961 ms with Forge (-1.08%, 99/120 wins).

The Objective-C++ client converted 250,000 JSON objects into Foundation
values and checked 997 grouped sums. A repeat with other binaries showed
a smaller difference (-0.33%, 16/30 wins).

### Forge Alloc

On the Linux 8700GE, `syn` 2.0.119 parsed 1,132,499 bytes of Rust from
`wrapper.rs` and printed the tokens. All allocators produced the same
counts and output. Thirty rounds covered all six execution orders five
times. Wall time includes startup. Peak RSS comes from `wait4`.

| Allocator | Time (ms) | Peak RSS (MiB) |
|---|---:|---:|
| glibc 2.41 | 86.831 | 52.979 |
| jemalloc 5.3.0 | 56.042 | 61.049 |
| [Forge Alloc](forge-alloc.md) | 55.321 | 49.186 |

The system binary used glibc or jemalloc via `LD_PRELOAD`. A second build
used `--allocator=forge`. Transparent huge pages were set to `always`.
Forge used 7.16% less peak memory than glibc and 19.43% less than jemalloc.
Elapsed time fell by 36.29% and 1.29%, respectively.

### Forge Std

The [eight modules](../crates/forge-std/README.md) work with stock Cargo.
To try all of them from bundled sources, run `forge std add full` and
`forge std warm --release full`. Warming is separate from the cold builds
reported below. See [module selection](cli.md#optional-standard-libraries)
for smaller configurations and [distribution checks](../bench/formats/README.md#distribution-memory-safety-and-abi)
for the registry and store tests.

#### JSON, YAML and TOML

The same Rust compiler built both release clients on the Linux 8700GE.
Times cover decoding only, with 15 pairs per input. Separate instrumented
runs counted allocation and reallocation calls.

| Input | Reference | Native library (ms) | Forge Std (ms) | Change | Calls, reference / Forge |
|---|---|---:|---:|---:|---:|
| GH Archive JSON, 207 MB | `serde_json` 1.0.157 | 104.480 | 55.767 | -46.62% | 411075 / 2 |
| Projected JSON, 10.5 MB | `serde_json` 1.0.157 | 23.892 | 4.314 | -81.94% | 411074 / 2 |
| YAML, 2,048 services | `serde_yaml` 0.9.34 | 9.368 | 3.365 | -64.08% | 194621 / 12314 |
| TOML, 2,048 services | `toml` 1.2.3 | 6.537 | 3.159 | -51.68% | 19813 / 12303 |

The [GH Archive hour](https://data.gharchive.org/2026-01-01-0.json.gz)
contained 137,019 events. Both JSON clients kept `id`, `type` and
`created_at`. The 206,985,271-byte array retained every field in the input.
The 10,522,077-byte projection contained only those three. The first test
therefore includes skipping unused fields. Forge used `CompactStr` and
the reference used owned strings. Both reproduced the projection exactly.

YAML and TOML described the same service inventory in 367,398 and
348,959 bytes. The runners compared all decoded values and reparsed the
serialized output independently. See the [JSON recipe](../bench/json/README.md),
[configuration recipe](../bench/formats/README.md) and
[serialization guide](serialization.md).

Forge recorded a lower decoding time in all 15 pairs for each input.
The median ratios were 1.87x for the complete event array, 5.54x for the
projection, 2.78x for YAML and 2.07x for TOML. This series did not measure
cold compilation of the format crates.

#### Cold Cargo builds

The following library experiments ran on a separate shared Linux x86-64
host with a Ryzen 7 2700X and stock Rust 1.101.0. All builds used cached
sources, existing lockfiles, empty target directories and offline Cargo.
The OS filesystem cache stayed warm. These are measurements of the
individual modules during development of 0.3.0. The workloads and
dependency features differ, so compare entries within a row.

| Cargo dependency | Release (s) | Reference build | Release (s) | Reference / Forge |
| --- | ---: | --- | ---: | ---: |
| [`forge-allocator`](../crates/forge-allocator) | 0.912 | Same engine via `forge-std` with `alloc` alone | 1.073 | 1.18x |
| [`forge-hash`](hash.md) | 0.7823 | `sha2` 0.11.3 + `blake3` 1.8.9 + `ahash` 0.8.17 | 4.8597 | 6.21x |
| [`forge-time`](time.md) | 0.287 | `chrono` 0.4.46 | 2.144 | 7.47x |
| `forge-time` | 0.287 | `time` 0.3.55 with parsing and formatting | 3.082 | 10.74x |
| [`forge-log`](log.md) with `time` | 0.490 | `tracing` 0.1.45 + `tracing-subscriber` 0.3.24 | 9.112 | 18.6x |
| `forge-log` with `time` | 0.490 | `env_logger` 0.11.13 + `log` 0.4.35 + Serde JSON | 11.614 | 23.7x |
| [`forge-regex`](regex.md) | 0.976 | `regex` 1.13.2 | 4.932 | 5.06x |

The allocator builds alternated over six rounds. The hashing test linked
an application using all three operations in five rounds. Time and logging
used small re-exporting libraries in three rounds. The logging stacks
included JSON and filtering. `forge-log` without timestamps built in 0.388 s.
Regex used five library builds. In dev, the hash application took 0.7204 s
against 4.7565 s, and regex took 0.552 s against 2.643 s.

#### Allocator with stock Cargo

On the 2700X, `syn` 2.0.119 parsed 1,138,827 bytes of Rust and `quote` 1.0.47
printed the tokens. A release client installed `ForgeAlloc` from
`forge_std::alloc` with `#[global_allocator]`. It used the same engine as
`forge-allocator`. This run used `panic = "abort"` and no Forge backend.
All three outputs were byte-identical. Thirty rounds covered the six
execution orders five times each on one logical CPU. Wall time includes
process startup and exit. Peak RSS comes from `wait4`.

| Allocator | Wall time (ms) | Peak RSS (MiB) |
| --- | ---: | ---: |
| glibc 2.41 | 172.285 | 53.389 |
| jemalloc 5.3.0 | 130.897 | 60.938 |
| Forge Alloc | 126.958 | 49.143 |

Forge used 26.31% less time and 7.95% less peak memory than glibc.
Against jemalloc the differences were 3.01% and 19.36%. The
[compiler-selected allocator run](#forge-alloc) used a different CPU and
source file, so the two series cannot isolate the effect of code generation.

#### Hash throughput and table lookups

Each digest test ran on a pinned thread with pre-generated input. The table
shows the median of three process medians, each based on 21 samples after
warmup. The runners compared digests before timing and alternated order.
Higher throughput is better.

| Operation | Forge (MiB/s) | Reference (MiB/s) |
| --- | ---: | ---: |
| BLAKE3, 64 B | 988.0 | 936.8 |
| BLAKE3, 4 KiB | 1,831.7 | 1,735.0 |
| BLAKE3, 1 MiB | 2,750.9 | 2,651.3 |
| BLAKE3, 64 MiB | 2,732.4 | 2,217.0 |
| SHA-256, 64 B | 922.2 | 794.6 |
| SHA-256, 64 MiB | 1,970.7 | 1,951.5 |

The AVX2 BLAKE3 path reached 1.23x the reference throughput at 64 MiB.
SHA-NI reached 1.16x for a 64-byte message, with larger inputs close to
parity. Successful lookups in a pre-sized table of 100,000 integer keys
took 4.525 ns per key against 4.707 ns for `ahash`. A run under competing
load reversed that ordering at 12.260 ns against 10.276 ns.

#### RFC 3339 and structured logging

The time and logging tests used seven runs on a pinned thread after 2,048
warmup operations. Each time measurement cycled through eight dates,
including positive and negative offsets, instants before and after 1970,
and fractional seconds with zero to nine digits.

| One million operations | Forge (ms) | `chrono` (ms) | `time` (ms) |
| --- | ---: | ---: | ---: |
| Parse RFC 3339 | 24.013 | 43.112 | 24.934 |
| Format into a buffer | 27.234 | 230.326 | 65.724 |
| Format into an owned result | 21.560 | 68.137 | 33.952 |

Forge owns its formatted value inline. In the buffer test `chrono` renders
UTC as `+00:00` and Forge uses `Z`. Parsing preserved offsets. Converting
directly to a UTC `Timestamp` took 31.457 ms for one million inputs.

| Logging stack | 100,000 JSON records (ms) | 1M filtered calls (ms) |
| --- | ---: | ---: |
| `forge-log` | 19.584 | 0.527 |
| `forge-log` with `time` | 31.448 | 0.251 |
| `tracing` + `tracing-subscriber` | 100.998 | 0.251 |
| `env_logger` + `log` + `serde` + `serde_json` | 89.328 | 0.251 |

Each event included a method, status and latency. A byte-counting sink
checked the number of lines without terminal or disk I/O. Only the second
row included a clock read and RFC 3339 timestamp. Without timestamps the
reference stacks emitted the same volume of data as Forge. The reference
times were 5.16x and 4.56x the Forge time. The filtered-call column measures
loop throughput. These short-record measurements preceded the change to
buffer oversized records before locking the writer.

#### UTF-8 regex search

The search test compared `forge-regex` with `regex` 1.13.2 on 297 Rust
files (8,414,054 bytes) and 50,000 synthetic HTTP log lines (7,722,169 bytes).
It compiled patterns before timing, compared spans and captures, and ran
11 alternating trials on one logical CPU. Times are per traversal.

| Workload | Forge (ms) | `regex` (ms) | Reference / Forge |
| --- | ---: | ---: | ---: |
| Rust keywords | 8.068 | 13.853 | 1.72x |
| Rust identifiers | 58.680 | 91.042 | 1.55x |
| HTTP captures | 14.953 | 21.184 | 1.42x |
| Dates | 3.490 | 4.461 | 1.28x |
| IP addresses | 11.564 | 14.544 | 1.26x |
| Apache log captures | 31.630 | 37.033 | 1.17x |
| Email addresses | 5.238 | 6.079 | 1.16x |

Forge recorded lower medians for all 14 tested cases. The Unicode word
pattern differed by less than 1%, close to measurement noise. A separate
comparison found no differences over 4,352,818 pattern and input pairs.
The [syntax guide](regex.md#syntax) lists the supported subset.
