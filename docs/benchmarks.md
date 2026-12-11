# Benchmarks

The headline numbers below are the ones published on [forge.prismsdk.dev](https://forge.prismsdk.dev/), which has interactive charts. The detailed tables after them come from measurements recorded in this repository, with the scripts that reproduce them.

## Method

- **Machine:** Apple M4 Pro (14 cores) for the headline results and the detailed measurements. The [Linux x86-64 section](#linux-x86-64-amd-ryzen-7-pro-8700ge-zen-4-16-threads) was measured on an AMD Ryzen 7 PRO 8700GE and states its own method.
- **Toolchain:** `nightly-2026-11-13` (`rustc 1.102.0-nightly (8eb778d04 2026-11-12)`). Its LLVM is **23.1.5**, so "LLVM" below means the same rustc with its default backend.
- **Runs:** interleaved (Cargo, then Forge, then Cargo, and so on), so machine load affects both sides equally. The headline numbers are medians. The in-repo tables give the minimum of N runs, as noted.
- **Workloads:**
  - `synbench` ([`bench/compile/synbench`](../bench/compile)): `syn` parsing and printing Rust sources.
  - `realworld` ([`bench/realworld`](../bench/realworld)): a `regex` + `serde_json` program.
  - The single-file programs in [`bench/programs`](../bench/programs).
- **Correctness:** every benchmark program prints the same output with both backends.

## Headline results (Apple M4 Pro)

### Build times: Cargo vs MBX vs Forge

MBX 1.32 is a build cache for Cargo/LLVM outputs.

| Scenario | Cargo | MBX 1.32 | **Forge** |
|---|---:|---:|---:|
| 2nd git worktree, `synbench` | 7.11 s | 0.44 s | **0.17 s** (0 units rebuilt) |
| Cold build CPU, `synbench` | 15.4 s (7.43 s wall) | 14.9 s (5.07 s wall) | **4.92 s** (4.13 s wall) |
| Warm 1-line edit, `realworld` | 0.55 s | 0.54 s | **0.25 s** |
| No-op rebuild, `realworld` | 103 ms | 61 ms | **34 ms** |

Forge is 42× faster than Cargo and 2.6× faster than MBX on the second worktree. It uses 3.1× less CPU on a cold build, and warm edits are 2.2× faster.

### Binary size vs LLVM 23.1.5

| Binary | LLVM 23.1.5 | **Forge** | Change |
|---|---:|---:|---:|
| `synbench`, Windows `.exe` | 3.43 MB | **1.64 MB** | **−52.1%** |
| `realworld`, macOS | 2.07 MB | **1.64 MB** | **−20.8%** |

### Run time vs LLVM 23.1.5

| Program | Forge run time (LLVM = 100%) |
|---|---:|
| `hashmap` | **72%** (−28%) |
| `synbench` | **75%** (−25%) |
| `realworld` | **79%** (−21%) |

### `rustc`, compiled by Forge

Forge has compiled `rustc` itself:

| | LLVM | **Forge** |
|---|---:|---:|
| Build and link | — | **72 s** |
| Binary size | 232 MB | **89 MB** (−61%) |
| `libLLVM` linked | yes | **0 MB** |
| Startup | 22 ms | **10 ms** |

## Detailed measurements (Apple M4 Pro)

These tables come from the [engineering notes](engineering-notes.md), which have the full context. Each was measured on its own date, so results move between tables as the backend improves.

### `forge` vs `cargo` (`bench/forge_cargo.py`)

Minimum of 5 interleaved runs on a busy machine (load average about 30, so expect ±10%). `cargo` means `cargo +nightly build --release`. CPU is user + sys time of Cargo and every rustc.

| `--release` build | cargo: wall / CPU | forge: wall / CPU | forge vs cargo |
|---|---:|---:|---:|
| `synbench`, cold, empty store | 3.94 s / 13.49 s | 1.83 s / 4.59 s | **2.15× / 2.94×** |
| `realworld`, cold, empty store | 3.03 s / 19.85 s | 1.95 s / 12.46 s | **1.55× / 1.59×** |
| `realworld` copied to another directory | 3.03 s / 20.20 s | 0.39 s / 0.71 s | **7.8× / 28×** |

Disk use for `realworld` built in 6 directories:

| | cargo | forge |
|---|---:|---:|
| 6 `target/` directories | 226.8 MB | 5.6 MB (0.93 MB each) |
| Store | — | 39.9 MB |
| **Total** | **226.8 MB** | **45.5 MB (5.0× less)** |

### Compile time vs LLVM (CPU time)

| What | LLVM | Forge | Speedup |
|---|---:|---:|---:|
| `regex-automata` crate, -O0 (rustc CPU) | 1.99 s | 1.16 s | **1.7×** |
| `regex-automata` crate, -O3 (rustc CPU) | 8.63 s | 1.93 s | **4.5×** |
| `syn` + deps, release (CPU / wall) | 15.3 s / 12.3–13.0 s | 4.0 s / 5.7–5.9 s | **3.8× / 2.1–2.3×** |
| `regex` + `serde_json`, release (CPU / wall) | 23.2 s / 8.7 s | 11.8 s / 6.4 s | 2.0× / 1.3× |

All numbers include rustc's own frontend (parsing, type checking, borrow checking), which costs the same with both backends. Forge's code generation alone is about 5× faster than LLVM's, so a Forge release build costs about as much as an LLVM debug build.

### Run time on single-file programs (`bench/run.py --opt 3`)

An earlier run of the ten programs in `bench/programs`. Each range covers two runs, each the best of 3–5:

| Program | Forge / LLVM |
|---|---:|
| `binary_trees` | 0.83–0.99× |
| `hashmap` | 0.90–0.97× |
| `matmul` | 0.99–1.06× |
| `spectral_norm` | 1.03–1.05× |
| `mandelbrot` | 1.04–1.06× |
| `nbody` | 1.09–1.21× |
| `fannkuch` | 1.09–1.13× |
| `sieve` | 1.10–1.16× |
| `strings` | 1.19–1.20× |
| `sort` | 1.19–1.26× |
| **geometric mean** | **≈1.07×** |

Results depend on the workload. On `syn` (parsing 11 MB of Rust), the same measurement series had Forge executing 15% fewer instructions than LLVM, at 0.89–0.92× LLVM's cycles. The [engineering notes](engineering-notes.md#runtime-on-real-crates--o3) trace each change.

### Linux containers on the M4 Pro

From containers on the same M4 Pro, minimum of 7 interleaved runs:

- **aarch64 Linux:** the ten benchmarks run at 0.97× LLVM's time (geometric mean). `syn` runs 1.14× faster and compiles with 3.5× less CPU.
- **x86-64 Linux** (emulated, so indicative only): `syn` compiles with 3.3× less CPU and runs 1.10× faster.

## Linux x86-64 (AMD Ryzen 7 PRO 8700GE, Zen 4, 16 threads)

Measured on **2026-12-10** on the `v0.2.0` release candidate (`main` at `1b063eb`, #1123), built with `cargo build --workspace --release --locked` and installed with `forge setup --backend`.

- **Machine:** AMD Ryzen 7 PRO 8700GE (Zen 4, 16 threads), Linux 6.12, in an Ubuntu 24.04 container (`podman`) with no network during builds and runs.
- **Toolchain:** `nightly-2026-11-13` (`rustc 1.102.0-nightly (8eb778d04 2026-11-12)`, LLVM 23.1.5), target `x86_64-unknown-linux-gnu`, default target CPU.
- **Runs:** interleaved between the two sides. The tables give medians, with the number of samples.
- **Correctness:** every program and kernel below prints the same output with both backends.

### Run time on single-file programs

The 13 programs in [`bench/programs`](../bench/programs), each compiled once per backend with `rustc -Copt-level=3 -Cpanic=abort -Cdebuginfo=0` (the flags of `bench/run.py --opt 3`), then run 7 times. Median wall time:

| Program | LLVM | Forge | Forge / LLVM |
|---|---:|---:|---:|
| `fannkuch` | 153.29 ms | 128.82 ms | 0.84× |
| `binary_trees` | 881.96 ms | 802.87 ms | 0.91× |
| `push_bytes` | 370.07 ms | 354.49 ms | 0.96× |
| `spectral_norm` | 153.61 ms | 148.39 ms | 0.97× |
| `hashmap` | 108.04 ms | 105.20 ms | 0.97× |
| `strings` | 54.09 ms | 53.21 ms | 0.98× |
| `sieve` | 180.06 ms | 177.88 ms | 0.99× |
| `dyn_dispatch` | 348.57 ms | 344.62 ms | 0.99× |
| `sort` | 340.15 ms | 337.60 ms | 0.99× |
| `matmul` | 71.56 ms | 71.75 ms | 1.00× |
| `threaded_interp` | 51.72 ms | 54.78 ms | 1.06× |
| `mandelbrot` | 669.24 ms | 712.81 ms | 1.07× |
| `nbody` | 146.58 ms | 161.11 ms | 1.10× |
| **geometric mean** | | | **0.985×** |

Forge's binaries take 1.5% less time than LLVM 23.1.5's (geometric mean, 0.983× on the minimum of the 7 runs). Compiling each file took LLVM 1.42× as long as Forge (geometric mean, one compilation per program and backend).

### Build time on `ripgrep`

`ripgrep` 14.1.1 (`4649aa9`), built with `-j16 --locked`. `cargo` is the same nightly with its LLVM backend. Wall time, and CPU time (user + sys of the command and its children) where given.

Cold builds, with `target/` removed before each one and `forge` run with `--no-store` (median of 2):

| Command | cargo: wall / CPU | forge: wall / CPU | forge vs cargo (wall) |
|---|---:|---:|---:|
| `build` | 4.158 s / 18.4 s | 2.806 s / 17.4 s | **1.48×** |
| `build --release` | 6.973 s / 63.8 s | 3.771 s / 25.2 s | **1.85×** |
| `check` | 2.306 s / 7.3 s | 1.549 s / 10.2 s | **1.49×** |

`forge check` finishes sooner but uses more CPU than `cargo check`.

A fresh copy of the sources in another directory, with the store on:

| Checkout | `forge build` | `forge build --release` |
|---|---:|---:|
| First, empty store (1 sample) | 2.440 s (40 units compiled) | 3.694 s (40 units compiled) |
| Second and later, warm store (median of 3) | **0.111 s** (40 of 40 units from the store) | **0.093 s** (40 of 40 units from the store) |
| Cold `cargo`, from the table above | 4.158 s | 6.973 s |

A second checkout builds 37× (dev) and 75× (release) faster than a cold Cargo build, and compiles nothing. This filesystem cannot clone files, so the store hardlinked and copied its files into `target/` (98.0 MB for dev, 49.7 MB for release).

Edit loop in one checkout, store on, one line appended to `crates/core/main.rs` before each edit step (median of 7, release median of 3):

| Step | cargo | forge | forge vs cargo |
|---|---:|---:|---:|
| No-op `build` | 0.024 s | 0.024 s | 1.0× |
| Edit, `build` | 0.300 s | 0.276 s | 1.09× |
| Edit, `build --release` | 2.150 s | 0.639 s | **3.4×** |
| Edit, `check` | 0.118 s | 0.124 s | 0.95× |
| `build` after that `check` | 0.297 s | 0.269 s | 1.10× |
| `check` again, no edit | 0.024 s | 0.024 s | 1.0× |

Alternating `build` and `check` recompiles no dependency with either tool: each step after an edit compiles the edited crate only. The four `rg` binaries (dev and release, both tools) return the same counts for `rg -c 'fn ' crates`.

### Crypto, hash and auto-vectorization kernels

20 kernels over published crates (`sha2` 0.10.9, `sha1` 0.10.7, `blake3` 1.8.9 with its `pure` feature, `memchr` 2.8.4, `rand_chacha` 0.3.1, `chacha20` 0.9.1, `xxhash-rust` 0.8.21, `ahash` 0.8.17, `crc32fast` 1.5.6, `curve25519-dalek` 4.1.3, `miniz_oxide` 0.8.9) and seven iterator loops over a slice. `cargo build --release` against `forge build --release --no-store --no-llvm-fallback`, with the prebuilt standard library in both. One process pinned to one core, 4 interleaved runs of 7 repetitions, median. The checksums of every kernel are the same with both backends.

This harness was written for this measurement and is self-contained. It is not in the repository, so these numbers have no script here to reproduce them.

| Kernel | Forge / LLVM |
|---|---:|
| `av_min_u32` (`iter().copied().min()`) | 0.30× |
| `av_max_u32` (`iter().copied().max()`) | 0.39× |
| `av_fold_u32` (`fold(0, u32::wrapping_add)`) | 0.51× |
| `av_sum_u32` (`iter().sum()`) | 0.51× |
| `av_sum_u8` (`iter().sum()`) | 0.52× |
| `blake3` | 0.94× |
| `ahash` | 0.95× |
| `sha256` | 1.00× |
| `av_for_sum_u32` (a `for` loop) | 1.00× |
| `memchr` | 1.00× |
| `xxh3_128` | 1.00× |
| `sha1` | 1.00× |
| `xxh3_64` | 1.01× |
| `sha512` | 1.02× |
| `chacha20_rng_fill` (`rand_chacha`) | 1.11× |
| `inflate` (`miniz_oxide`) | 1.55× |
| `av_sum_u8_widen_u32` (`map(\|&x\| x as u32).sum()`) | 2.58× |
| `ed25519_mul` (`curve25519-dalek`) | 2.77× |
| `crc32` (`crc32fast`) | 3.92× |
| `chacha20_cipher` (`chacha20`) | 4.37× |
| **geometric mean** | **1.06×** |

The SHA-1, SHA-2, BLAKE3, `memchr`, XXH3 and `ahash` kernels are at parity with LLVM or faster, and the integer `sum`, `min` and `max` iterator folds run in 0.30–0.52× of LLVM's time. Six kernels are slower than with LLVM: `chacha20_cipher` (4.37×), `crc32` (3.92×), `ed25519_mul` (2.77×), the widening `u8` to `u32` sum (2.58×), `inflate` (1.55×) and `chacha20_rng_fill` (1.11×).

The same harness on the two commits before this tree gives a geometric mean of 2.00× before #1122 (`efadc75`) and 1.16× with #1122 (`10b3363`). #1122 brought five of the iterator folds from 2.8–11.4× to 0.30–0.52×, and #1123 brought `xxh3` from 1.70–1.72× and `ahash` from 1.87× to parity.

## Reproduce

```sh
bench/run.py --opt 3                       # run time + compile time, 13 programs
bench/compile.py                           # syn, dev + release, both backends
bench/compile.py --crate bench/realworld --run-args
bench/forge_cargo.py --forge target/release/forge --plugin target/release/librustc_codegen_forge.dylib
bench/cargo_vs_forge.py --runs 3           # release build, install, size, run time
bench/worktree_cache.py --help             # second-checkout builds with a shared store
tests/corpus/run.py                        # 185 registry crates + 13 programs, LLVM vs Forge
```

[`bench/frontend-overhead.md`](../bench/frontend-overhead.md) explains how to separate frontend cost from backend cost. The `bench/*.md` reports hold the per-change measurements behind recent optimizations.
