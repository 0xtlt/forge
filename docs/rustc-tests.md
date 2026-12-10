# Official rustc and standard library test suites

Forge is tested directly against the upstream Rust standard library suites (`core`, `alloc`, `std`) and the `rust-lang/rust` compiler UI suite (`tests/ui`, driven by upstream `compiletest`) at the exact pinned nightly commit from [`rust-toolchain.toml`](../rust-toolchain.toml).

## Baseline measurements

Measured on **2026-12-09** against Forge commit `56f29b7` with `librustc_codegen_forge.so` (release build):

- **Toolchain:** `nightly-2026-11-13` (`rustc 1.102.0-nightly`, commit `8eb778d04094d3af4b26580cab327e0413eb1e02`, `2026-11-12`)
- **Host / target:** `x86_64-unknown-linux-gnu` (16-core AMD Ryzen, Ubuntu 24.04 container, `CC=clang`)

### Standard library suites (`core`, `alloc`, `std`)

All standard library tests below run in `--release` mode (`panic = "unwind"`) against a Forge-compiled sysroot (`library/sysroot` built with `-Zcodegen-backend=librustc_codegen_forge.so`, `crate-type = ["rlib"]`), so both the library under test and the test binaries are compiled by Forge.

| Suite | Harnesses | Passed | Failed | Ignored | Pass rate |
|---|---:|---:|---:|---:|---:|
| `libcore` (`coretests` + `corebenches` in test mode) | 2 | 3,484 | 0 | 2 | **100.00%** |
| `liballoc` (`alloctests` lib + tests + `allocbenches`) | 5 | 2,585 | 0 | 0 | **100.00%** |
| `libstd` (`std` unit + integration + `stdbenches`) | 30* | 986 | 0 | 2 | **100.00%** |
| **Total stdlib** | **37*** | **7,055** | **0** | **4** | **100.00%** |

\* `libstd` also builds and passes the `harness = false` integration binary `tests/pipe_subprocess.rs` (bringing total passing items to 987 for `libstd` and 7,056 overall). The 4 ignored tests are ignored upstream (`shortest_f32_exhaustive_equivalence_test`, `shortest_f64_hard_random_equivalence_test`, `fs::tests::recursive_rmdir_toctou`, `oneshot::recv_timeout_before_send`).

Notes from the stdlib runs:

- **Linux `global_asm!` assembler:** `compiler_builtins` emits Intel-syntax `global_asm!` (`___rust_probestack`) containing `//` line comments. Default GNU `as` (invoked through `gcc`) rejects `//` comments; setting `CC=clang` uses Clang's integrated assembler and builds the full sysroot cleanly.
- **`libstd` shared library (`dylib`):** Linking `libstd.so` (`-shared`) on Linux x86-64 currently fails with `R_X86_64_PC32` relocations against non-hidden symbols in `libcore.rlib`. Patching `std/Cargo.toml` to `crate-type = ["rlib"]` (matching `-Zbuild-std`) builds and passes all `libstd` tests cleanly.
- **Unoptimized debug mode:** In `--release` mode all 3,484 `coretests` and 2,585 `alloctests` pass. In unoptimized debug mode, 3 `alloctests` fail due to cross-CGU constant `&str`/`RawWakerVTable` pointer identity (`str::const_str_ptr`, `task::test_waker_will_wake_clone`, `task::test_local_waker_will_wake_clone`), and 6 `usize::MAX` zero-sized slice tests in `coretests` time out without optimization (as noted by upstream's own comment in `library/coretests/tests/slice.rs`).

### Compiler UI suite (`rust-lang/rust` `tests/ui`, 22,954 tests)

Run with unmodified upstream `compiletest` built from commit `8eb778d04`, 16 parallel jobs, 30s per-test execution timeout, `librust_test_helpers.a`, and a clean sysroot view (symlinking `lib/rustlib/src` and excluding `rustc-dev`-only `.rmeta` duplicates).

| Configuration | Passed | Failed | Ignored | Executed | Overall pass rate | Codegen + exec (`run-*`, `build-pass`) | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLVM baseline (`rustc 1.102.0-nightly`) | 22,098 | 38 | 818 | 22,136 | 99.83% | 4,805 / 4,809 (99.92%) | 79 s |
| Forge (unmodified `compiletest`, `-C prefer-dynamic`) | 21,193 | 943 | 818 | 22,136 | **95.74%** | 3,983 / 4,809 (82.82%) | 71 s |
| Forge (`-C prefer-dynamic=no`, static `std`) | 21,474 | 662 | 818 | 22,136 | **97.01%** | 4,297 / 4,809 (89.35%) | 80 s |
| Forge (LLVM-passing tests passing in default **or** static mode) | 21,837 | 261 | — | 22,098 | **98.82%** | 4,627 / 4,805 (96.30%) | — |

The LLVM baseline row, the combined default-or-static row, and the cross-mode overlap analysis below come from a separate baseline comparison run alongside `tests/run_rustc_suite.sh --suite ui --ui-mode both`.

Per-mode breakdown of the 22,136 executed `tests/ui` tests (22,954 total minus 818 ignored):

| UI test directive | LLVM baseline | Forge (`default`) | Forge (`static`) |
|---|---:|---:|---:|
| `run-pass` | 3,956 / 3,960 (99.90%) | 3,209 / 3,960 (81.04%) | 3,522 / 3,960 (88.94%) |
| `run-fail` | 187 / 187 (100.00%) | 157 / 187 (83.96%) | 184 / 187 (98.40%) |
| `run-crash` | 92 / 92 (100.00%) | 85 / 92 (92.39%) | 91 / 92 (98.91%) |
| `build-pass` | 570 / 570 (100.00%) | 532 / 570 (93.33%) | 500 / 570 (87.72%) |
| `build-fail` | 236 / 245 (96.33%) | 192 / 245 (78.37%) | 185 / 245 (75.51%) |
| `check-pass` | 4,722 / 4,732 (99.79%) | 4,698 / 4,732 (99.28%) | 4,695 / 4,732 (99.22%) |
| `check-fail` (explicit directive) | 296 / 296 (100.00%) | 290 / 296 (97.97%) | 290 / 296 (97.97%) |
| Default UI error tests (implicit `check-fail`) | 12,039 / 12,054 (99.88%) | 12,030 / 12,054 (99.80%) | 12,007 / 12,054 (99.61%) |

#### Root-cause breakdown of `tests/ui` failures

1. **Dynamic `std` allocator shim (`688` tests in `default` mode):** `compiletest` passes `-C prefer-dynamic` by default so UI tests link dynamically against `libstd-*.so`. Under `-C prefer-dynamic`, Forge-compiled objects fail to link heap-allocating tests with `undefined symbol: __rustc::__rdl_alloc` / `__rdl_alloc_zeroed`.
2. **Static-mode auxiliary dylib conflict (`400` tests in `static` mode):** Passing `-C prefer-dynamic=no` resolves the allocator-shim issue for standalone tests (lifting `run-pass` by +313), but `compiletest` still compiles `aux-build` crates as `dylib`s against `libstd.so`, causing rustc to reject mixing dynamic and static `std` (`cannot satisfy dependencies so std only shows up once`). 44 tests hit both `#1` in default mode and `#2` in static mode.
3. **Remaining `217` non-harness failures across both modes** (excluding the 44 `#1`+`#2` overlap and the 38 tests that also fail on LLVM):
   - **61** — LLVM-specific sanitizer / CFI / kCFI / Control Flow Guard target-modifier tests (`allow-partial-mitigations/`, `target_modifiers/`).
   - **33** — Diagnostic differences (`stderr` mismatches or expected LLVM-backend compile errors not emitted, e.g. `asm/x86_64/type-check-3.rs`, `duplicate/dupe-symbols-7.rs`).
   - **28** — Externally implementable items (`tests/ui/eii/`) symbol linkage / version-script errors.
   - **22** — Unsupported SIMD widths/intrinsics (`4-byte SIMD vectors`, `simd_gather`) and invalid-monomorphization SIMD tests.
   - **18** — Runtime execution failures across all 4,235 executed tests (4,805 codegen+exec tests including 570 `build-pass`; zero `SIGSEGV`, zero `SIGILL`, zero timeouts):
     - **12** in `tests/ui/codegen/equal-pointers-unequal/*`, expected: these `known-bug` tests (rust-lang/rust#107975) record what LLVM does with the addresses of two locals whose scopes ended. 9 of them pass only when the compiler contradicts itself (`a == b` folded to `false`, then both locals given one address); Forge gives every comparison the same answer. The 3 `inline2.rs` tests assert that both locals share one address, and Forge gives each local its own stack slot.
     - **1** `SIGABRT` stack overflow in `tests/ui/explicit-tail-calls/recursion-etc.rs`, fixed since this measurement: `become` left its call and return in two blocks at opt-level 0, which kept the backends from emitting the jump.
     - **5** individual runtime assertion/panic mismatches: `asm/x86_64/may_unwind.rs`, `attributes/fn-align-dyn.rs`, `lto/thin-lto-inlines2.rs`, `mir/mir_raw_fat_ptr.rs`, `statics/const_generics.rs#opt`.
   - **12** — C-variadic function definitions (`c-variadic/`, `abi/variadic-ffi.rs`), explicitly unsupported by Forge.
   - **8** — Explicit LLVM-only CLI/remark tests (`-Cllvm-args`, `-Zremark`, `--emit=llvm-ir`).
   - **6** — Unsupported inline/global assembly features (`asm_goto`, `sym`, `const` refs, assembler escape sequences).
   - **6** — Compiler ICEs/panics (`async-drop-async-gen-return-pending.rs`, `dupe-symbols-8.rs`, `E0511.rs`, `bad-intrinsic-monomorphization.rs`, etc.).
   - **4** — Unsupported calling conventions (`RustTail`, `RustPreserveNone`, `vectorcall`).
   - **3** — `-C lto` requested on non-executable crate types.
   - **16** — Other individual compile/link failures (`abi/large-byval-align.rs`, `codegen/huge-stacks.rs`, `linking/executable-no-mangle-strip.rs`, etc.).

## Reproducing locally

Build the release backend plugin and run [`tests/run_rustc_suite.sh`](../tests/run_rustc_suite.sh):

```sh
cargo build --release --locked -p rustc_codegen_forge --target-dir target-plugin

# Run core, alloc, std, and tests/ui (default compiletest mode)
tests/run_rustc_suite.sh --suite all

# Run only standard library suites (fast, ~30-60s, no rust-lang/rust clone needed)
tests/run_rustc_suite.sh --suite core
tests/run_rustc_suite.sh --suite alloc
tests/run_rustc_suite.sh --suite std

# Run tests/ui in both default and static modes, or filter a subdirectory
tests/run_rustc_suite.sh --suite ui --ui-mode both
tests/run_rustc_suite.sh --suite ui --ui-mode static --ui-filter numbers-arithmetic/
```

The script cleans up its temporary working directory automatically on exit (pass `--keep-workdir` to inspect logs).

## CI schedule

[`.github/workflows/rustc-tests.yml`](../.github/workflows/rustc-tests.yml) runs `tests/run_rustc_suite.sh` weekly (Sundays at 04:00 UTC) and on manual `workflow_dispatch` triggers. It is intentionally excluded from pull-request CI to keep PR feedback fast. Standard library suites (`core`, `alloc`, `std`) fail the job on any regression, while `tests/ui` publishes its pass-rate breakdown to the workflow summary and uploads `rustc-tests-summary.md` as an artifact.
