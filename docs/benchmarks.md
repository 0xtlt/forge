# Benchmarks

The headline numbers below are the ones published on [forge.prismsdk.dev](https://forge.prismsdk.dev/), which has interactive charts. The detailed tables after them come from measurements recorded in this repository, with the scripts that reproduce them.

## Method

- **Machine:** Apple M4 Pro (14 cores).
- **Toolchain:** `nightly-2026-11-13` (`rustc 1.102.0-nightly (8eb778d04 2026-11-12)`). Its LLVM is **23.1.5**, so "LLVM" below means the same rustc with its default backend.
- **Runs:** interleaved (Cargo, then Forge, then Cargo, and so on), so machine load affects both sides equally. The headline numbers are medians. The in-repo tables give the minimum of N runs, as noted.
- **Workloads:**
  - `synbench` ([`bench/compile/synbench`](../bench/compile)): `syn` parsing and printing Rust sources.
  - `realworld` ([`bench/realworld`](../bench/realworld)): a `regex` + `serde_json` program.
  - The single-file programs in [`bench/programs`](../bench/programs).
- **Correctness:** every benchmark program prints the same output with both backends.

## Headline results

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

## Detailed measurements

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

### Linux

From containers on the same M4 Pro, minimum of 7 interleaved runs:

- **aarch64 Linux:** the ten benchmarks run at 0.97× LLVM's time (geometric mean). `syn` runs 1.14× faster and compiles with 3.5× less CPU.
- **x86-64 Linux** (emulated, so indicative only): `syn` compiles with 3.3× less CPU and runs 1.10× faster.

## Reproduce

```sh
bench/run.py --opt 3                       # run time + compile time, 10 programs
bench/compile.py                           # syn, dev + release, both backends
bench/compile.py --crate bench/realworld --run-args
bench/forge_cargo.py --forge target/release/forge --plugin target/release/librustc_codegen_forge.dylib
bench/cargo_vs_forge.py --runs 3           # release build, install, size, run time
bench/worktree_cache.py --help             # second-checkout builds with a shared store
tests/corpus/run.py                        # 185 registry crates + 13 programs, LLVM vs Forge
```

[`bench/frontend-overhead.md`](../bench/frontend-overhead.md) explains how to separate frontend cost from backend cost. The `bench/*.md` reports hold the per-change measurements behind recent optimizations.
