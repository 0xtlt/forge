# CI

Forge in CI is a two-run story. The first run, with an empty store, is a cold
build: it does everything Cargo does and is not guaranteed to be faster. Later
runs restore the store and skip most compilation, which is where the large wins
are. Cache the store between runs, save it only from trusted runs, and pin the
toolchain.

## Cold builds

A cold build starts with an empty store. Every unit is a miss, so Forge
compiles it and then hashes the outputs, writes them to the store, and copies
or clones them into `target/`. Cargo only writes them to `target/`. On a small
workspace the extra work is visible even when Forge wins. Measured on
[`synbench`](../bench/compile/synbench) (8 units) on a 4-vCPU x86_64 Linux
machine with 7.8 GiB RAM, Forge v0.2.0, `rustc 1.102.0-nightly (8eb778d04)`,
`--release --jobs 2`:

| Build | Wall | User CPU | Sys CPU |
|---|---:|---:|---:|
| `cargo build --release`, fresh target | 7.82 / 8.15 s | 12.45 / 12.88 s | 0.81 / 0.80 s |
| `forge build --release`, empty store | 5.32 / 4.62 s | 4.91 / 4.80 s | 3.24 / 1.87 s |
| `forge build --release --llvm`, empty store | 9.72 s | 13.72 s | 3.50 s |
| `forge build --release --no-store` | 3.60 s | 4.16 s | 1.06 s |
| `forge build --release`, warm store, fresh target | 0.13 s | 0.02 s | 0.10 s |

Two runs for the repeated rows, one for the controls; the machine is shared, so
read differences under about 10% as noise. `--llvm` keeps the store and the
parallel frontend but uses LLVM's backend, the control for "what does the store
cost with the same code generation?". `--no-store` is the Forge backend without
store reads or writes.

The store's writes show up as system time: 1.06 s with `--no-store`, 1.87 to
3.24 s with an empty store. With the same LLVM backend, the store and wrapper
took 9.72 s against Cargo's 7.82 to 8.15 s.

Wall time is not CPU time. A cold build's critical path is mostly the serial
chain of build scripts, proc-macros, LLVM-compiled host code and link steps,
and Forge's backend does not shorten that chain ("Forge's code generation is
not on that path, apart from the executable", [engineering notes](engineering-notes.md)).
Forge can spend much less CPU and still finish later. That is what
[issue #674](https://github.com/0xtlt/forge/issues/674) reports on a 217-unit
workspace (Apple Silicon, Rust 1.100.1, Forge v0.1.8):

| Command | Wall | User CPU |
|---|---:|---:|
| `forge test --workspace --locked` | 84.8 s | 178 s |
| `cargo +1.100.1 test` | 72.1 s | 268 s |

Forge used 34% less CPU and took 18% more wall time there. The two results are
consistent: the backend is the saving, the cold store is the overhead, and
which one dominates depends on the workspace and the critical path. Do not
treat a cold-cache comparison as Forge's number; measure the second run.

## Warm builds: keep the store

A store hit skips `rustc` entirely and Forge clones or copies the outputs into
`target/`. From [issue #674](https://github.com/0xtlt/forge/issues/674), with
the store warm and a fresh target directory, the same 217-unit workspace built
in 26.3 s against 53.1 s for Cargo. In the `synbench` measurement above, a warm
build with a fresh target directory took 0.13 s against 7.82 to 8.15 s for
Cargo.

The store is content-addressed. Each distinct output is one blob at
`v2/blobs/<aa>/<digest>`, named by the BLAKE3 digest of its content and
sharded by the digest's first two hex characters (`<digest>.zst` once
`forge store gc` has compressed a cold blob). Each unit has a manifest under
`v2/units/`, keyed by the unit's inputs. Entries are reusable only with the
same compiler, target, flags and features, which is why the cache keys below
include the toolchain, the Forge release and the runner.

Sharing between checkouts (git worktrees, or the same repository cloned at
another path) is conditional:

- Registry and git dependencies hit from any checkout that uses the same
  store. `FORGE_STORE` and per-project `[store.projects]` overrides can give
  checkouts different stores.
- Workspace crates are shared by remapping the workspace root to
  `/forge-workspace` in their keys (`FORGE_RELOCATE_WORKSPACE=0`
  turns this off). A unit whose output still embeds the checkout's path, that
  reads `env!("CARGO_MANIFEST_DIR")` (or can load a proc-macro that does), that
  clippy compiles, or that is built with your own `--remap-path-prefix` or with
  coverage stays tied to its checkout. See
  [Workspace crates in several checkouts](engineering-notes.md#workspace-crates-in-several-checkouts).

## What to cache

| Path | Cache it? | Why |
|---|---|---|
| What `forge store path` prints (`$FORGE_HOME/store` by default) | Yes, the one that matters | Compiled units and their output blobs |
| `$FORGE_HOME/native-cache` | For Unix build scripts that use C/C++ or Zig | C/C++ and assembly objects when using the built-in cache, plus private [Zig working caches](cli.md#zig-builds-from-cargo-scripts). `FORGE_NATIVE_CACHE=0` and `--no-store` disable both. This directory stays under `$FORGE_HOME` when the store moves |
| `$FORGE_HOME/cache/toolchain-*` | If the runner image ships the Rust toolchain, as hosted Windows images do | A small record of the digests of the installed toolchain's files. Without it, the first build hashes the whole installation. See [Toolchain already on the runner](#toolchain-already-on-the-runner) |
| The rest of `$FORGE_HOME/cache` | No | `rustc` probe answers and compiler wrappers, keyed by the path, size, inode and timestamps of the installed tools, which a fresh runner changes |
| `$FORGE_HOME/index-cache` | Only for `forge outdated --offline` | crates.io index responses that `forge outdated` saves and reads. `forge audit` does not use it |
| `$FORGE_HOME/advisory-db` | Optional, for `forge audit` | Shallow clone of the RustSec advisory database, refreshed at most hourly (`--no-fetch` stays offline) |
| `target/` | No | The store already makes it disposable; caching it duplicates data |

The default `$FORGE_HOME` is `~/.forge`. If `[store] path` or `FORGE_STORE`
moves the store, cache that path instead: `forge store path` prints the active
one. Do not cache all of `$FORGE_HOME`: the plugins, toolchain markers and
`config.toml` beside the store are toolchain-specific and cheap to reinstall.

## GitHub Actions

The recipe assumes Forge is installed under `~/.forge` with the default store.
Replace `~/.forge/store` with the output of `forge store path` if
`FORGE_HOME`, `FORGE_STORE` or `[store] path` puts it elsewhere. The
[CLI reference](cli.md#caching-the-store-between-ci-runs) has the same recipe
and the reasoning behind each part.

### Restore everywhere, save from `main` only

```yaml
env:
  FORGE_VERSION: v0.2.1 # the release install.sh installs; also part of the cache key

steps:
  # After forge is installed, before the build. Every run restores.
  - name: Restore the Forge store
    id: forge-store
    uses: actions/cache/restore@v4
    with:
      path: ~/.forge/store
      key: forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-${{ github.run_id }}-${{ github.run_attempt }}
      restore-keys: |
        forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-
        forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-

  - run: forge build --workspace --locked

  # Only trusted runs trim and save: pushes to the default branch, never pull requests.
  - name: Trim the Forge store
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    run: forge store gc --max-size 2G
  - name: Save the Forge store
    if: github.event_name == 'push' && github.ref == 'refs/heads/main'
    uses: actions/cache/save@v4
    with:
      path: ~/.forge/store
      key: ${{ steps.forge-store.outputs.cache-primary-key }}
```

Restore and save are separate steps on purpose. A single `actions/cache` step
saves from every run that uses it, pull requests included, and a later run
would then restore a store that untrusted code wrote. BLAKE3 detects
corruption, not forgery: manifests are unsigned and trust relies on the store
being private (see [Security](security.md#store-integrity)). Save only from
trusted runs, as the recipe does, and never from `pull_request_target` or any
job that runs untrusted pull-request code. Pull requests still restore
`main`'s store; they never write one.

If build scripts use C/C++ or Zig, add `~/.forge/native-cache` to `path` in both
the restore and the save step, and read [Trimming](#trimming) for what that
does to the cache size.

This writes one entry per main run. GitHub evicts the least recently used
entries when the repository reaches its cache limit (10 GB by default).

### Toolchain already on the runner

Before the first build that uses the store, Forge hashes the files of the Rust
installation, so that two installations with the same contents share their
units. It keeps the digests in `$FORGE_HOME/cache/toolchain-*`, and later
builds only check that the files are the same. A fresh runner has no such
record: on hosted Windows runners, the startup step that includes the hashing
took 25 to 39 s, and 0.04 to 0.39 s with the record of an earlier run
([issue #1808](https://github.com/0xtlt/forge/issues/1808), nine runners each).

If the runner image ships the toolchain you build with, add
`~/.forge/cache/toolchain-*` to `path` in both the restore and the save step.
The record can be stale without harm: Forge uses a digest only for a file that
still has the recorded size, inode and timestamps, and hashes the others again.
Save it from trusted runs only, like the store.

It does not help when the job installs the toolchain itself, or after an update
of the runner image: the files are new, so Forge hashes them again. `FORGE_TRACE=front` prints the time as
`toolchain_identity`.

### Key design

- `FORGE_VERSION`: a store written by another Forge release can hold units the
  new one never reuses. Pin the release (which `install.sh` reads) rather than
  `latest`, so an upgrade starts a new lineage.
- `runner.os` and `runner.arch`: compiled outputs are specific to the
  platform.
- `rust-toolchain.toml`: the plugin matches an exact rustc, and a different
  toolchain misses every unit. Pin the toolchain in the repository instead of
  following a floating `stable` (see the [CLI reference](cli.md)).
- `Cargo.lock`: dependency changes invalidate what matters.
- `github.run_id` and `github.run_attempt`: a saved key is immutable, so each
  saving run needs a new one or the store freezes at its first save. A re-run
  keeps `run_id` and gets a new `run_attempt`, so its save does not collide
  with the first attempt's key.
- The prefixes in `restore-keys`: a new run, lockfile or toolchain still
  restores the closest older store and misses only the units that changed.

### Trimming

`forge store gc` without flags drops units unused for 30 days, which does
nothing to a fresh CI store, unless `[store] max_size` is set in
`$FORGE_HOME/config.toml`: without `--max-size`, `gc` enforces that configured
cap. Above the cap, it evicts final links (binaries, test harnesses, examples,
benchmarks, `cdylib` and `staticlib` outputs) first, least recently used
first, then the other units in least-recently-used order, then the files no
remaining unit refers to. Before evicting, it can compress cold blobs that are
not hardlinked or CoW-shared on the filesystem to `<digest>.zst`. `--max-size`
keeps the 30-day limit too.

The cap applies to each store on its own. One `forge store gc` collects the
active store (what `forge store path` prints) and then, on Unix, the C/C++
object cache in `$FORGE_HOME/native-cache`, the Zig cache and the
[Blood databases](blood.md#disk-space) in the store's `blood/`, each down to
the cap. With all four in the cache entry, `--max-size 2G` can leave up to
8 GB, plus active working directories. Stores of other projects (`[store.projects]`, another `FORGE_STORE`) are
not collected by that call. Sizes are decimal: `2G` is 2,000,000,000 bytes.

Choose `--max-size` so that the stores you save, added together, fit the
repository's cache limit divided by the number of saved lineages. Leave
`[store] max_size` unset in these jobs: a build above it starts a background
collection that can race with the cache save, while the explicit
`forge store gc --max-size` is deterministic. Never use `--all` in CI (it also
clears `v2/stats.log`). Check with `forge store status` before and after. Do
not trim when the budget is not a constraint: every dropped unit is a future
miss.

## Migrating with split Cargo and Forge jobs

Do not mix plain `cargo` and `forge` in the same `target/` directory
([issue #1202](https://github.com/0xtlt/forge/issues/1202)). Cargo keeps
`RUSTC_WRAPPER` out of a unit's `-C metadata` hash on purpose so wrappers share
output paths in `target/<profile>/deps/`. Because `forge` runs as
`RUSTC_WRAPPER`, plain `cargo` and `forge` write to the same filenames and share
the same Cargo fingerprints:

- `forge` records a per-scope configuration ID environment dependency
  (`__FORGE_CONFIG_ID` for Forge-compiled target and host code and builds that
  do not use the Forge backend, `__FORGE_HOST_CONFIG_ID` for LLVM-compiled host
  code, `__FORGE_CHECK_CONFIG_ID` for metadata-only checks) in each unit's `.d`
  dep-info file.
- Before a codegen command (`build`, `test`, `run`), Forge's front-end
  invalidates plain-Cargo LLVM target codegen fingerprints in that profile
  directory (those lacking a Forge configuration ID) so Forge does not reuse
  LLVM target artifacts.
- Going the other way, when plain `cargo` runs after `forge` in the same
  `target/` (for example a `cargo xtask` alias, `cargo build`, or
  `cargo clippy`), those configuration ID variables are unset, so Cargo treats
  the units `forge` compiled (including shared build and proc-macro
  dependencies such as `syn`, `proc-macro2`, and `quote`, plus target codegen
  units) as stale and overwrites them. The next `forge` build then invalidates
  and re-populates its target units again.

While `forge` preserves plain-Cargo check `.rmeta` files and plain-Cargo host
units so a local `cargo check` loop settles after one round, alternating plain
`cargo` and `forge` inside a CI job with a shared `target/` thrashes shared
dependencies and duplicates cached artifacts. Either keep them in separate jobs,
give plain `cargo` its own `CARGO_TARGET_DIR` (for example
`CARGO_TARGET_DIR=target-cargo`), or invoke Cargo aliases such as `xtask`
through `forge` (`forge xtask`, which expands Cargo aliases) instead of plain
`cargo`.

If your CI already serves a warm Cargo cache (such as `Swatinem/rust-cache`),
you can trial `forge build` and `forge test` in their own job while keeping
cached `cargo clippy` untouched in its existing job:

```yaml
env:
  FORGE_VERSION: v0.2.1

jobs:
  clippy:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      # Install your pinned Rust toolchain (from rust-toolchain.toml)
      - uses: Swatinem/rust-cache@v2
      - run: cargo clippy --workspace --all-targets --locked -- -D warnings

  build-and-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      # Install your pinned Rust toolchain and Forge ${{ env.FORGE_VERSION }}
      - name: Restore the Forge store
        id: forge-store
        uses: actions/cache/restore@v4
        with:
          path: ~/.forge/store
          key: forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-${{ github.run_id }}-${{ github.run_attempt }}
          restore-keys: |
            forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-
            forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-
      - run: forge build --workspace --locked
      - run: forge test --workspace --locked
      - name: Trim the Forge store
        if: github.event_name == 'push' && github.ref == 'refs/heads/main'
        run: forge store gc --max-size 2G
      - name: Save the Forge store
        if: github.event_name == 'push' && github.ref == 'refs/heads/main'
        uses: actions/cache/save@v4
        with:
          path: ~/.forge/store
          key: ${{ steps.forge-store.outputs.cache-primary-key }}
```

Both caches share the repository's GitHub Actions cache limit (10 GB by
default), so size `--max-size` with `Swatinem/rust-cache` in mind. If plain
`cargo` and `forge` must run inside the same job, isolate plain `cargo` with a
dedicated `CARGO_TARGET_DIR` (for example
`CARGO_TARGET_DIR=target-cargo cargo clippy --workspace --locked`) and do not
cache Forge's `target/`. Once the Forge store is warm and fits your cache
budget, use [Cache-matched Clippy benchmarks](#cache-matched-clippy-benchmarks)
before deciding whether to move Clippy onto `forge clippy`.

## Recommended configuration

| Setting | Recommendation | Why |
|---|---|---|
| Toolchain | Commit `rust-toolchain.toml`; do not float `stable` | The plugin is built for an exact rustc; an unpinned toolchain changes it or disables it |
| Forge release | Pin `FORGE_VERSION` and put it in the cache key | Another release can store units this one never reuses |
| Lockfile | `--locked` | Reproducible dependency set and stable cache keys |
| Jobs | `--jobs` (or `FORGE_JOBS`) set to the runner's cores | Forge shares one CPU budget across builds on the machine |
| Store | Cache what `forge store path` prints between runs | Turns the second run into hits |
| Native caches | Cache `$FORGE_HOME/native-cache` for C/C++ or Zig build scripts | Unix only. Keep absolute project and toolchain paths stable across runs |
| Toolchain record | Cache `$FORGE_HOME/cache/toolchain-*` if the runner image ships the toolchain | The first build does not hash the whole Rust installation again, which takes the longest on Windows |
| `target/` | Do not cache it | The store already makes it disposable, and caching it duplicates data |
| Cache save | Trusted runs on the default branch only | Manifests are unsigned; a store written by pull-request code must not be restored |
| GC | `forge store gc --max-size` before saving; leave `[store] max_size` unset | Deterministic, and fits the cache budget; the cap applies to each store separately |
| Mixed Cargo and Forge | Separate CI jobs, or a separate `CARGO_TARGET_DIR` for plain `cargo` | Sharing `target/` makes plain `cargo` and `forge` invalidate each other's fingerprints |
| First run | Expect it to be slow | Judge Forge on the second run |

## Measuring your own CI

The recipe gives every cold build a new, empty store and target directory
under one temporary directory, and removes only that directory at the end. It
never touches your configured store. It needs GNU `time` for `-f`:
`/usr/bin/time` on Linux, `gtime` on macOS (`brew install gnu-time`), whose
own `/usr/bin/time` is BSD `time` and rejects `-f`.

```sh
gnu_time=/usr/bin/time # gnu_time=gtime on macOS
fmt='%e s wall, %U s user, %S s sys'
# On the filesystem of your usual store (~/.forge/store): cloning and copying
# cost differently across filesystems.
base=$(mktemp -d "$HOME/forge-measure.XXXXXX")

# Prefetch crates so timed runs stay offline and cannot hit an S3 remote store.
cargo fetch --locked

# cold: an empty store and a fresh target
FORGE_OFFLINE=1 FORGE_STORE="$base/store" CARGO_TARGET_DIR="$base/cold" \
  "$gnu_time" -f "forge cold: $fmt" forge build --workspace --locked

# warm: the same store, a fresh target
FORGE_OFFLINE=1 FORGE_STORE="$base/store" CARGO_TARGET_DIR="$base/warm" \
  "$gnu_time" -f "forge warm: $fmt" forge build --workspace --locked

# control: LLVM backend, with an empty store and a fresh target of its own
FORGE_OFFLINE=1 FORGE_STORE="$base/llvm-store" CARGO_TARGET_DIR="$base/llvm" \
  "$gnu_time" -f "forge --llvm cold: $fmt" forge build --workspace --locked --llvm

# control: Forge backend without the store, in a fresh target
FORGE_OFFLINE=1 FORGE_STORE="$base/no-store-store" CARGO_TARGET_DIR="$base/no-store" \
  "$gnu_time" -f "forge --no-store: $fmt" forge build --workspace --locked --no-store

# baseline: Cargo in a fresh target
CARGO_TARGET_DIR="$base/cargo" \
  "$gnu_time" -f "cargo cold: $fmt" cargo build --workspace --locked --offline

rm -rf -- "$base"
```

`FORGE_STORE` only redirects the local store (including LLVM fallback markers
under `v2/llvm-only/`, which is why the `--no-store` control also sets a
temporary `FORGE_STORE`): `FORGE_OFFLINE=1` keeps any configured S3 remote store
out of the measurement (after `cargo fetch --locked` prefetches dependencies),
and `FORGE_STORE` does not move the native caches in
`$FORGE_HOME/native-cache`. If build scripts use C/C++ or Zig, run the whole recipe
with `FORGE_NATIVE_CACHE=0` so an earlier run cannot warm a later one.

Pass the same `--jobs` to every build. Interleave the runs so machine load
affects both sides equally.

### Cache-matched Clippy benchmarks

Comparing a cold `forge clippy` run (empty store and empty `target/`) against a
cached `cargo clippy` job (for example one restoring `target/` via
`Swatinem/rust-cache`) measures cache state rather than Clippy speed
([issue #1351](https://github.com/0xtlt/forge/issues/1351)): the cold Forge run
compiles and checks every dependency and workspace unit from scratch with zero
store hits, while the cached Cargo job reuses cached dependency artifacts and
re-checks only the workspace crates.

Keep three details of how `forge clippy` uses the store in mind:

- `forge clippy` generates no target code: it checks crates by emitting `.rmeta`
  metadata and diagnostics (running `forge clippy-driver rustc ...` for
  workspace crates, without the parallel frontend), while compiling host code
  (build scripts, proc-macros, and their host libraries) with the same
  configuration as `forge build`.
- Dependency `.rmeta` units, workspace `clippy-driver` units, and host code are
  stored in the Forge store (check units even when Cargo requests incremental
  compilation; workspace host units on a fresh target). On a warm store with a
  fresh `target/`, `forge clippy` restores `.rmeta` and dep-info files from the
  store and replays saved diagnostics for successful runs.
- Clippy units are separate from `forge build` units. Target codegen units
  (which include `link` in `--emit`) cannot satisfy metadata-only check units
  (`--emit=dep-info,metadata`), and workspace `clippy-driver` units include an
  extra Clippy key (the canonical `clippy-driver` binary path and hash,
  `CLIPPY_ARGS`, `CLIPPY_CONF_DIR`, `CLIPPY_DISABLE_DOCS_LINKS`, `SYSROOT`, the
  nearest `.clippy.toml` or `clippy.toml`, and the package's `Cargo.toml`).
  `clippy-driver` units stay tied to their checkout path rather than remapping
  to `/forge-workspace`, and units that enable `clippy::cargo` lints, pass
  `@file` response files in `CLIPPY_ARGS`, or run through an unidentifiable or
  rustup-proxy `clippy-driver` are not stored. Warming the store with
  `forge build` alone only warms shared host code, not `forge clippy`'s
  metadata or `clippy-driver` units.

To compare `forge clippy` and `cargo clippy` fairly, match cold against cold and
warm against warm in isolated temporary directories:

```sh
gnu_time=/usr/bin/time # gnu_time=gtime on macOS
fmt='%e s wall, %U s user, %S s sys'
base=$(mktemp -d "$HOME/forge-clippy-measure.XXXXXX")

cargo fetch --locked

# cold: empty store and fresh target vs Cargo in a fresh target
CARGO_INCREMENTAL=0 FORGE_OFFLINE=1 FORGE_NATIVE_CACHE=0 \
  FORGE_STORE="$base/store" CARGO_TARGET_DIR="$base/forge-cold" \
  "$gnu_time" -f "forge clippy cold: $fmt" forge clippy --workspace --locked
CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$base/cargo-cold" \
  "$gnu_time" -f "cargo clippy cold: $fmt" cargo clippy --workspace --locked --offline

# warm (no source changes): warm Forge store with a fresh target (CI store restore)
# vs warm Cargo with a full target cache and preserved mtimes (Cargo's best case)
CARGO_INCREMENTAL=0 FORGE_OFFLINE=1 FORGE_NATIVE_CACHE=0 \
  FORGE_STORE="$base/store" CARGO_TARGET_DIR="$base/forge-warm" \
  "$gnu_time" -f "forge clippy warm: $fmt" forge clippy --workspace --locked
CARGO_INCREMENTAL=0 CARGO_TARGET_DIR="$base/cargo-cold" \
  "$gnu_time" -f "cargo clippy warm: $fmt" cargo clippy --workspace --locked --offline

rm -rf -- "$base"
```

Pass the same Clippy flags (such as `--all-targets -- -D warnings`) and `--jobs`
to every command. `CARGO_INCREMENTAL=0` matches `Swatinem/rust-cache` in CI, and
`FORGE_NATIVE_CACHE=0` keeps any pre-populated `$FORGE_HOME/native-cache` out of
the cold measurement. The warm Forge command uses a fresh `CARGO_TARGET_DIR`
(`$base/forge-warm`) to match a CI runner restoring `~/.forge/store`. Reusing
`$base/cargo-cold` directly models a full `target/` cache with preserved file
mtimes (Cargo's best case, close to a no-op); in GitHub Actions,
`Swatinem/rust-cache` omits workspace crates and `actions/checkout` gives files
fresh mtimes, so Cargo re-checks all workspace crates. To approximate a CI
`rust-cache` restore or a pull-request edit, touch or edit workspace `.rs` files
in a copy of `$base/cargo-cold` (and a fresh target directory for Forge) and
interleave the runs so machine load affects both sides equally.
