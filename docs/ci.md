# CI

Forge in CI is a two-run story. The first run, with an empty store, is a cold
build: it does everything Cargo does and is not guaranteed to be faster. Later
runs restore the store and skip most compilation, which is where the large wins
are. Cache `$FORGE_HOME/store` between jobs and pin the toolchain.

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

A store hit skips `rustc` entirely and Forge copies the outputs into `target/`.
From [issue #674](https://github.com/0xtlt/forge/issues/674), with the store
warm and a fresh target directory, the same 217-unit workspace built in 26.3 s
against 53.1 s for Cargo. In the `synbench` measurement above, a warm build
with a fresh target directory took 0.13 s against 7.82 to 8.15 s for Cargo.

The store is content-addressed (`v2/blobs/<blake3>` plus a manifest per unit),
so an unchanged dependency is a hit regardless of the directory it is built
in, and git worktrees share it. Entries are reusable only with the same
compiler and target, which is why the cache keys below include the toolchain
and the runner.

## What to cache

| Path | Cache it? | Why |
|---|---|---|
| `$FORGE_HOME/store` | Yes, the one that matters | Compiled units and their output blobs |
| `$FORGE_HOME/native-cache` | Yes, same key | C/C++ and assembly objects from build scripts |
| `$FORGE_HOME/cache` | Optional | Cached `rustc -vV` / `--print=cfg` probe answers; small |
| `$FORGE_HOME/index-cache` | Only for offline `forge outdated` / `audit` | Cached crates.io index |
| `$FORGE_HOME/advisory-db` | Only for `forge audit` | Cloned RustSec advisory database |
| `target/` | No | The store already makes it disposable; caching it duplicates data |

The default `$FORGE_HOME` is `~/.forge`. If `[store] path` or `FORGE_STORE`
moves the store, cache that path instead: `forge store path` prints the active
one.

## GitHub Actions

The recipes assume Forge is installed under `~/.forge`. Replace `~/.forge`
with `FORGE_HOME` if it is elsewhere.

### Minimal recipe

```yaml
- uses: actions/cache@v4
  with:
    path: |
      ~/.forge/store
      ~/.forge/native-cache
    key: forge-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('rust-toolchain.toml', 'Cargo.lock') }}
    restore-keys: |
      forge-${{ runner.os }}-${{ runner.arch }}-

- run: forge build --workspace --locked
```

`actions/cache` saves an entry once per key and never updates an exact hit, so
the store grows when the toolchain or `Cargo.lock` changes. That is usually the
right trade-off: dependencies are the expensive part, and a source change
recompiles only your crates.

### Save from `main` only

Cache entries are immutable, and entries saved by pull-request runs are not
visible to other runs. Restore in every job, save only from the main branch,
and give each save a unique key so it can be updated:

```yaml
- uses: actions/cache/restore@v4
  id: forge-store
  with:
    path: |
      ~/.forge/store
      ~/.forge/native-cache
    key: forge-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('rust-toolchain.toml', 'Cargo.lock') }}-${{ github.run_id }}
    restore-keys: |
      forge-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('rust-toolchain.toml', 'Cargo.lock') }}-
      forge-${{ runner.os }}-${{ runner.arch }}-

- run: forge build --workspace --locked

- if: github.ref == 'refs/heads/main'
  run: forge store gc --max-size 2G

- if: github.ref == 'refs/heads/main'
  uses: actions/cache/save@v4
  with:
    path: |
      ~/.forge/store
      ~/.forge/native-cache
    key: ${{ steps.forge-store.outputs.cache-primary-key }}
```

This writes one entry per main run. GitHub's cache evicts the least recently
used entries; use the minimal recipe when one entry per lockfile is enough.

### Key design

- `runner.os` and `runner.arch`: compiled outputs are specific to the
  platform.
- `rust-toolchain.toml` (or `rustc -V`): the plugin matches an exact rustc, and
  a different toolchain misses every unit. Pin the toolchain in the repository
  instead of following a floating `stable` (see the [CLI reference](cli.md)).
- `Cargo.lock`: dependency changes invalidate what matters.
- A prefix in `restore-keys`: a new lockfile or toolchain still restores the
  closest older store and misses only the units that changed.
- A manual version (`forge-v1-...`) if you want to drop a store after a Forge
  upgrade.

### Trimming

`forge store gc` without flags drops units unused for 30 days, which does
nothing to a fresh CI store. Use `--max-size` to fit the repository's cache
budget; it keeps the most recently used units. Check with `forge store status`
before and after. Do not trim when the budget is not a constraint: every
dropped unit is a future miss.

## Recommended configuration

| Setting | Recommendation | Why |
|---|---|---|
| Toolchain | Commit `rust-toolchain.toml`; do not float `stable` | The plugin is built for an exact rustc; an unpinned toolchain changes it or disables it |
| Lockfile | `--locked` | Reproducible dependency set and stable cache keys |
| Jobs | `--jobs` (or `FORGE_JOBS`) set to the runner's cores | Forge shares one CPU budget across builds on the machine |
| Store | Cache `$FORGE_HOME/store` between runs | Turns the second run into hits |
| Native object cache | Cache `$FORGE_HOME/native-cache` with the store | C/C++ and assembly from build scripts |
| `target/` | Do not cache it | The store already makes it disposable, and caching it duplicates data |
| Cache save | Main branch only | Pull-request caches are not shared back |
| GC | `--max-size` before saving | Fits the cache budget without dropping hot units |
| First run | Expect it to be slow | Judge Forge on the second run |

## Measuring your own CI

```sh
# cold: empty store and fresh target
rm -rf target "$(forge store path)"
/usr/bin/time -f 'forge cold: %e s wall, %U s user, %S s sys' forge build --workspace --locked

# warm: same store, fresh target
rm -rf target
/usr/bin/time -f 'forge warm: %e s wall, %U s user, %S s sys' forge build --workspace --locked

# controls: LLVM backend with the store, then the Forge backend without it
rm -rf target
forge build --workspace --locked --llvm
rm -rf target
forge build --workspace --locked --no-store
```

Compare against `cargo build --workspace --locked` in a fresh target
directory, with the same `--jobs`. Interleave the runs so machine load affects
both sides equally.
