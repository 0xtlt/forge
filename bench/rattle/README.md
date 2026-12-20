# Rattle-style 10x: cold, build and edit — campaign journal

Goal set for this campaign: make `forge build` 10x faster on a cold build, a
full build and an edit-rebuild loop, as Anthropic's Rattle claims against Rust
("10x faster debug builds", "less than 100 ms from an edit to a binary").

Verdict: **not reachable inside rustc's pipeline.** The measurements below put
the ceiling of anything Forge's backend, wrapper or linker can do at ×1.3 on a
cold build, ×1.4 on an edit inside a large crate and ×2.5 on an edit of a
small leaf binary. Rattle reaches its numbers with its own frontend. The rest
of this file is the evidence, in the order it was measured (append only).

## Protocol

- Machine: cloud VM, 4 vCPU (x86-64 with AVX-512), 15 GB RAM, Linux 6.18.
  Noisy: the same configuration drifts by up to 20% between series, so only
  interleaved comparisons inside one series count. Noise threshold: 10%.
- Toolchain: `nightly-2026-11-13`, Forge built from `a1d38e8` in release.
- Fixtures:
  - `realworld` (`bench/realworld`: regex + serde_json, 23 units).
  - `deep`: `realworld` with `regex-automata` 0.4.19 (68 673 lines) vendored
    as a workspace member through `[patch.crates-io]`, and the line
    `let _forge_edit = core::hint::black_box(0u64); // FORGE_EDIT` added to
    `meta::Regex::new`.
- Scripts in this folder:
  - `cold_build_edit.sh <cargo|forge> <dir> [--release]`: cold, no-op, 3 edits, 2nd worktree.
  - `edit_leaf.sh <dir> <n>`: n edits of `realworld`'s `println!` format string.
  - `edit_deep.sh <dir> <file> <n>`: n edits of the `FORGE_EDIT` line.
- Every edit writes a value never built before. Reusing a value is a store hit
  (34 ms), not an edit: the first series made that mistake on one sample.

## Iteration 0: baseline (wall seconds, CPU seconds)

`cold_build_edit.sh` on `realworld`:

| | cold | no-op | leaf edit | 2nd worktree |
|---|---:|---:|---:|---:|
| cargo, dev | 5.72 / 18.6 | 0.065 | 0.25–0.29 | 6.05 / 20.2 |
| forge, dev | 5.06 / 17.0 | 0.033 | 0.24 | **0.16** / 0.35 |
| cargo, release | 11.25 / 40.7 | 0.055 | 0.64–0.70 | 11.68 / 42.7 |
| forge, release | 6.72 / 22.8 | 0.038 | 0.55 | **0.14** / 0.30 |

`edit_deep.sh`, 5 edits: cargo 1028 ms median, forge 928 ms median.

## Iteration 1: where a cold build spends its time

`forge timings` on a cold dev build: frontend 11.6 s, backend 2.84 s, link
0.16 s (summed over crates). Release: frontend 12.3 s, backend 4.13 s.

`-Zself-profile` on every crate of a cold dev build, self time summed by
activity (23.8 s in all):

| Activity | Share |
|---|---:|
| `typeck_root` | 11.8% |
| backend (`LLVM_passes`, `codegen_crate`, `forge compile module`, first CGU batch) | 23% |
| `mir_borrowck` | 7.7% |
| `expand_crate` + `mir_built` + `generate_crate_metadata` | 8.6% |
| lint-only work (`lint_mod`, dead-code liveness, `KnownPanicsLint`) | 2.1% |

Ceiling: with a backend and linker that take no time at all, a cold build is
1 / (1 - 0.23) = **×1.3** faster. A 10x cold build needs a frontend that does
a tenth of rustc's work.

Rejected levers, measured on the cold dev build (base 5.37–5.58 s):
`RUSTFLAGS=-Zthreads=4` 5.72 s, no debug info for dependencies 5.15–5.34 s.
Both are inside the noise: the 4 cores are already 75% busy.

## Iteration 2: where a leaf edit spends its time

`-Ztime-passes` on `realworld` after a leaf edit, 194 ms in rustc:

| Phase | ms |
|---|---:|
| link (`cc` → `collect2` → `ld.lld` → `rust-lld`) | 86 |
| codegen (mono collection, MIR → Forge IR, backend) | 49 |
| frontend (typeck, expansion, resolution, MIR checks) | ~55 |

Cargo and the wrapper add about 10 ms. Starting rustc costs 15 ms, and loading
Forge's 99 MB plugin adds 1 ms.

The link, taken apart on the same objects (best of 5):

| Link | ms |
|---|---:|
| `cc -fuse-ld=lld` (what rustc runs) | 82–85 |
| `rust-lld -flavor gnu`, same arguments, without the `cc` driver | 68 |
| the same, without debug sections (`-S`) | 59 |

Ceiling for a leaf edit: rustc's frontend plus Cargo is ~80 ms of the 205 ms,
so **×2.5** at best. Removing the `cc` driver alone saves 17 ms (8%).

## Iteration 3: Forge's own opt-in modes on the edit loop

Same series, `edit_leaf.sh`, 7 edits, median:

| Configuration | `realworld` (`panic = "abort"`) | same, `panic = "unwind"` |
|---|---:|---:|
| default | 260 ms | 249 ms |
| `FORGE_TURBO=1` | 235 ms | 227 ms |
| `FORGE_TURBO=1 FORGE_DEV_DYLIB=1` | 217 ms | **182 ms** |

`FORGE_DEV_DYLIB` is refused under `panic = "abort"` (`panic != unwind`
in `dev_dylib.rs`). With it, rustc's link phase falls from 86 to 30 ms, but the
edit wall time falls by much less: the unit is relinked by the wrapper.
Verdict: turbo + dev dylib is the best measured configuration (×1.37 over
default), still far from 10x.

## Iteration 4: an edit inside a large crate

`forge timings` on `deep`: 982 ms, 3 rustc runs in a chain (parallelism 1.1):
`regex_automata` 651 ms, `regex` 273 ms, `realworld` 173 ms.

`-Zself-profile` of `regex_automata` after the edit (1.23 s with profiling),
top self times: `generate_crate_metadata` 181 ms, dead-code liveness
(`live_symbols_and_trivial_usage_sites`) 174 ms, `expand_crate` 135 ms,
`lower_to_hir` 103 ms, late lints (`misc_checking_3`) 76 ms, MIR checks 69 ms,
incremental dep graph encode 67 ms and load 68 ms. These are whole-crate passes:
rustc's incremental reuses query results but still parses, expands, lowers and
encodes the whole crate after a one-line change. Rattle's incremental design
works per function.

Dead-code liveness still runs under `--cap-lints=allow` (177 ms) and under
`-Adead_code -Awarnings` (154 ms). Only `check_mod_deathness` asks for it
(`rustc_passes/src/dead.rs`). Since a codegen backend can replace query
providers (`CodegenBackend::provide`, which Forge already uses for
`collect_and_partition_mono_items`), Forge could skip it for crates whose lints
are capped to `allow`. That is 0.7% of a cold build and nothing on an edit of a
workspace crate, whose lints are not capped: not implemented.

### Cross-crate early cutoff

After a body-only edit of `regex_automata`, `regex` is recompiled although it
uses nothing that changed. Measured on the outputs:

- `regex_automata.rmeta` (3.5 MB): 32 bytes differ (the SVH) when no line
  changes length, 4 525 bytes when one does (spans).
- `regex`, recompiled for real: its `.rmeta` differs in 32 bytes and its
  `.rlib` (620 KB) in 16 bytes. Its output is the old output with new hashes.

So the downstream work is wasted, but an input key cannot tell: the upstream
`.rmeta` changes with every span. An output-based cutoff (compile, see that
the result is the old one up to the SVH, then skip every crate further
downstream and relink) only pays in deep crate graphs. Here it saves the
`realworld` compile (173 ms, of which the link must stay), so the ceiling of
this fixture with a perfect cutoff is 930 / (651 + ~90) ≈ **×1.25**.
Not implemented in this branch: it touches Cargo's fingerprints and the SVH
recorded in every rlib, and it needs a design review first.

## What would give 10x

- **Cold**: not doing the work. Forge's store already does it: a second
  worktree builds in 0.16 s against 6.05 s for Cargo (×38). A shared S3 store
  extends that to CI and to a team.
- **Edit**: a frontend whose incremental unit is the function, as Rattle's is.
  Inside rustc, the reachable sum of the measured levers is: `FORGE_TURBO`,
  dev dylib, no `cc` driver and early cutoff, about ×1.5–2 on a leaf edit.

## Iteration 5: databend's selective ThinLTO, transposed to Forge

databend#21529 (merged 2026-12-19) speeds up its release builds with a rustc
wrapper that borrows from Rattle: ThinLTO and `-O3` on about 20 hot crates
only, native `embed-bitcode=no` objects (cached by sccache) for the other 95%,
and `rust-lld` with `--thinlto-jobs` and a ThinLTO cache. Its numbers, on 32
vCPU: cold release build 1199.8 → 673.3 s (×1.78), incremental release relink
514.3 → 22.7 s (×22.7). The relink gain comes from not redoing whole-program
work for unchanged code.

Forge's analogue is its whole-program mode, the default for release
executables. On a release leaf edit of `realworld` (`edit_leaf.sh rw 5
--release`, two interleaved series, median):

| Configuration | Series 1 | Series 2 |
|---|---:|---:|
| default (whole program) | 523 ms | 572 ms |
| `FORGE_LTO=0` | 291 ms | 354 ms |

The whole-program step costs ×1.7 on every release edit. Forge already caches
it per function: `FORGE_TIME=1` on the edit shows `whole-program cache early
384/384 bodies 569/570 codegen 547/548`, yet `optimize` still takes 199 ms of
the 237 ms backend. `FORGE_OPT_TIME=1` shows the late pipelines running on
about 1 164 functions (`cse` 163 ms, `instcombine` 100 ms CPU): the functions
under the cache's `min_insts` (32 instructions) are never keyed, so they are
optimized again on every build.

Lowering `min_insts` to 1 (a local experiment through an environment
variable, not kept): 754 and 862 ms against 495 and 461 ms. Keying and
storing hundreds of small functions costs more than optimizing them again.
**Rejected**: the threshold is tuned.

Verdict: databend's two levers already exist in Forge. Tiering matches
`FORGE_LTO=0` (×1.7 on a release edit, at the cost of the whole-program
binary), and the LTO cache matches the body cache (99.8% hits). What is left
is the uncached small functions. Two options, neither tried: run whole-program
work only for crates listed as hot, as databend does, or key small functions
by crate instead of one by one.
