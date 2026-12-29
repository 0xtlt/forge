# Reproduce the JSON experiment

These scripts create independent Rust consumers. The main workspace and the
optional JSON libraries acquire no benchmark dependencies. Run on x86-64 Linux
with Python 3.11 or later, rustup, a system C and C++ toolchain, Git, GNU
binutils, taskset, curl and tar. Use a free logical CPU in place of `10`.
The full run downloads GH Archive and the reference libraries. The optional
Blood build uses Clang. Use a disposable working directory for build outputs.

## Build and run

From the checkout root, build the CLI and backend once. The repository pins
the required nightly and rustc components. Toolchain installation and the
initial CLI build are outside the consumer timings.

```sh
export CARGO_BUILD_JOBS=2
export RUSTUP_TOOLCHAIN=nightly-2026-11-13
rustup toolchain install "$RUSTUP_TOOLCHAIN" --profile minimal \
    --component rustc-dev,llvm-tools,rust-src,clippy
nice -n 10 cargo build --locked --release -p forge-tool -p rustc_codegen_forge
results="$PWD/target/json-results"
mkdir -p "$results"
nice -n 10 bench/json/build-blood.sh "$PWD/target/blood-events"
nice -n 10 python3 -B bench/json/run.py --out "$results" \
    --blood "$PWD/target/blood-events" --cpu 10 \
    --blocks 5 --rounds 9 --build-rounds 5 --cases std-compact all-compact serde-owned
```

`build-blood.sh` checks the Linux release archive for Blood v0.0.25 by
SHA-256 and removes its temporary project and database. `BLOOD_ARCHIVE` may
point to a previously downloaded copy. Omit the build and `--blood` for a
Rust-only run. `--locks PATH` reuses a saved `locks/` directory. The scripts
pin the direct dependency versions even when no previous lockfiles exist.

Use `--repo /path/to/checkout` when running a copy of the scripts outside
the checkout. `--forge PATH` selects another build of this CLI. By default
all clients, targets, stores and data files live in a temporary directory
removed on exit. `--data DIR` keeps the archive and derived inputs for
repeated runs. `--work DIR` keeps a dedicated working directory so that
`--stages instrument`, `--stages runtime` and `--stages builds` can run
separately. Start with a new directory for the instrument stage. Delete
only the dedicated work and data directories after the final run.
`python3 -B bench/json/summarize.py "$results"` regenerates the median
tables from the raw CSV files without a compiler or network access.

## Inputs and equality

[GH Archive](https://www.gharchive.org/) publishes hourly event streams.
`corpus.py` verifies the SHA-256 of the
[2026-01-01 00:00 UTC archive](https://data.gharchive.org/2026-01-01-0.json.gz)
and checks for exactly 137,019 events. It retains each original object byte
for byte when converting the line framing to a JSON array (`full.json`).
The original lines are also tested as `events.ndjson`. Python's JSON library
independently constructs `projected.json`, a compact array containing only
`id`, `type` and `created_at` in declaration order. The expected output is
this projection, including when reading the full events. Every timed
iteration checks its row count and compares **all output bytes** with that
reference. The build probes also read the full array and compare their
output after each cold, edited and warm build. Only scripts, checksums and
aggregate metadata need to be distributed.

## Measurement protocol

- `model.rs` fixes the event shape. `json` uses the direct crate. `std`
  exercises `forge std add json`. `all` exercises the default `forge std add`.
  Both use `forge_std::{Serialize, Deserialize}`. `compact`, `owned` and `borrow` mean
  `CompactStr`, `String` and `&str`. `simd` uses the typed serde adapter
  of simd-json. Blood uses `std.json`, `str` and the native heap counter.
- Both Rust compilers build release binaries. Forge uses
  `--no-llvm-fallback`. Its ordinary host build scripts still use LLVM.
  One dedicated Rust build counts `GlobalAlloc::alloc` and `alloc_zeroed`
  together and `realloc` separately, using the system allocator. The total
  is the sum of these columns. The benchmark checks three repetitions and a
  limit of three calls across decoding and encoding for the compact cases. A second build removes
  the counter for timing. Rust live bytes measure the change in outstanding
  requested sizes, including unused capacity, after each phase. Input buffers,
  allocator overhead and temporary peaks are excluded. Borrowed rows still
  need their backing input. Blood reports the difference of the current
  thread's `std.perf.heap_allocs()` directly. Its realloc and live byte columns are blank.
- Input reads, validation for the string API, output comparisons, printing
  and destruction are outside the measured intervals. The primary byte
  slice API receives the full input with no prior validation assumption.
  simd-json gets a fresh copy outside each timed interval because its API
  mutates the input. All programs use one thread. A seeded shuffle changes
  the order every block. Iteration zero is a warm-up kept in the raw logs.
  The example runs five blocks of nine measured repetitions per case.
  Throughput uses decimal MB, with input size for decoding and projection
  size for encoding. The combined median uses each paired decode plus encode.
- `probe.rs` is a plain stdin/stdout filter for build time and size.
  Resolution and downloads happen before timing. Each repetition begins
  with an empty target and an empty Forge store. The edit changes the
  initial capacity of the input vector, then rebuilds the same target.
  A second edit (`schema`) renames the Rust field `created_at` to `timestamp`
  and updates the derive input to preserve its JSON spelling.
  The warm trial builds a second package with a different name and an
  empty target. Serde and direct JSON reuse dependencies from the first
  build. The bundled trials start with a **separate empty store** and
  record `forge std warm --release [json]` as `prime`. The second package
  must hit five units for JSON alone and seven with all default formats.
  `add` times installation separately.
  The CLI is invoked as a subprocess. Times include process startup and
  linking, with two jobs and a warm OS file cache. `bytes` measures the
  original executable and `stripped_bytes` a separate copy made by GNU
  strip. Use the same build stage for size comparisons.

## Validation

The verifier runs Rust tests, including the 318 parsing cases in
[JSONTestSuite](https://github.com/nst/JSONTestSuite/tree/1ef36fa01286573e846ac449e8683f8833c5b26a/test_parsing),
the portable scanner, a build without derives, Clippy, the native Forge
backend, C11 dynamic linking, C++11 static linking, and a stand-alone
consumer of the public documentation. A deterministic differential test
uses serde_json with `arbitrary_precision` for syntax comparisons so that
a large exponent requires no machine float. Timing uses serde_json's
default numeric settings.

```sh
rustup toolchain install 1.100.1 --profile minimal
rustup component add miri
rustup target add aarch64-unknown-linux-musl aarch64-apple-darwin i686-unknown-linux-gnu
nice -n 10 python3 -B bench/json/verify.py --out "$results/verification" \
    --avx2 --arm-runner "$(command -v qemu-aarch64)" --stable 1.100.1 \
    --check-target aarch64-apple-darwin --check-target i686-unknown-linux-gnu --miri
nice -n 10 cargo test --locked
nice -n 10 cargo clippy --locked --all-targets -- -D warnings
```

Use `--suite PATH` for a local checkout of JSONTestSuite at the pinned
revision. Omit optional target and interpreter flags when their respective
components are unavailable. AVX2 requires an AVX2 host. QEMU verifies the
AArch64 NEON path without estimating Apple hardware speed. `--check-target`
only type-checks. Miri uses strict provenance. The native suite also runs
the filesystem corpus and a large byte-edit test that are skipped by the
default Miri run. The whole Forge workspace additionally requires Node.js
for its WebAssembly tests. Keep Cargo's development and test debug
settings consistent for the dynamic library tests.

## Additional checks

Retain the data and work directories with `run.py --data DIR --work DIR`
when running the measurements above. The following optional check uses the
same counter executables. It varies field order, escapes, surrogate pairs and
the number of distinct long strings in the independent projection. All cases
keep the row count and compare every encoded byte. The generated inputs are
temporary. Do not mix these allocation checks with the original archive timings.

```sh
nice -n 10 python3 -B bench/json/profiles.py --data "$data" --work "$work" \
    --out "$results/profiles.csv"
```

The extended suite needs the pinned JSONTestSuite checkout, Miri and a C
compiler with AddressSanitizer and UndefinedBehaviorSanitizer. It instruments
the C caller and runs the two large Rust checks under Miri with strict
provenance. Test files are embedded at compile time for the interpreter.

```sh
nice -n 10 python3 -B bench/json/extended.py --repo . --suite "$suite" \
    --out "$results/verification"
```

To exercise the C header from additional languages on Linux, put Go with cgo,
Swift, Zig, Blood and Clang on PATH. The clients were checked with Go 1.24.4,
Swift 6.0.3, Zig 0.14.1 and Blood 0.0.25. Go, Swift and Zig import the header.
Blood imports the version symbol and uses a small C adapter to pack its
pointer and length arguments into the C struct. All clients link to the same
Rust library. They exercise field lookup, strings and error handling. They do
not participate in the comparison with Blood's own JSON implementation.

```sh
nice -n 10 bench/json/clients/run.sh "$PWD"
```
