# Continuous integration

Forge runs in CI the same way it runs locally: `forge` takes Cargo's command line. One extra directory is worth keeping between runs: the shared store. This page covers what to cache, a GitHub Actions recipe, and how to keep the cached store bounded. The paths apply to any CI system that can save and restore a directory.

## What to keep between runs

| Path | Cache it? | Why |
|---|---|---|
| `~/.forge/store` (`$FORGE_HOME/store`) | **Yes** | Every compiled unit and its output blobs, content-addressed. A later run reuses them instead of recompiling. |
| `~/.forge/native-cache` | Optional | C/C++ objects from build scripts, used when `ccache` is not installed or `FORGE_NATIVE_CACHE=1`. |
| `~/.forge/advisory-db`, `~/.forge/index-cache` | Optional | `forge audit`'s advisory database and `forge outdated`'s sparse-index responses; both are refetched when stale. |
| `~/.forge/bin`, `~/.forge/backend` | **No** | The `forge` binary and the plugin. Install them fresh so they match each other and the toolchain. |
| `target/` | Your call | Cargo's own build artifacts. The store is the part that is shared across checkouts. |

The store root comes from `FORGE_STORE`, then the longest `[store.projects]` prefix, then `[store] path`, and finally `$FORGE_HOME/store` (`FORGE_HOME` defaults to `~/.forge`); [CLI reference → `forge store`](cli.md#forge-store) has the details. `forge store path` prints the active one, so cache that path if you have overridden it. `forge store status` shows its size, unit count and the space hits saved.

## GitHub Actions

```yaml
name: CI

on:
  push:
  pull_request:

permissions:
  contents: read

jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4

      - name: Install Forge
        run: |
          curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
          echo "$HOME/.forge/bin" >> "$GITHUB_PATH"

      - name: Restore the Forge store
        id: store
        uses: actions/cache@v4
        with:
          path: ~/.forge/store
          key: forge-store-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('**/Cargo.lock', 'rust-toolchain.toml') }}
          restore-keys: |
            forge-store-${{ runner.os }}-${{ runner.arch }}-

      - name: Test
        run: forge test --workspace --locked

      - name: Bound the store before it is saved
        if: steps.store.outputs.cache-hit != 'true'
        run: forge store gc --max-size 2G
```

`install.sh` puts `forge` in `$FORGE_HOME/bin` (`~/.forge/bin` by default), so the recipe adds that directory to `PATH` for the following steps.

## Choosing the key

- **OS and architecture first.** A store entry is for one target triple, so keep a separate cache per OS and architecture (`runner.arch`), and add the target triple (`${{ matrix.target }}`) when a job cross-compiles.
- **Hash what changes the compiled units.** `hashFiles('**/Cargo.lock', 'rust-toolchain.toml')` starts a new lineage when a dependency or the pinned toolchain changes. The store key already includes rustc's version and the plugin's hash, so entries from an older toolchain would never be hit; the cache key just avoids restoring them.
- **Restore-keys make small changes cheap.** `actions/cache` falls back to the most recent entry whose key starts with a restore-key. After a one-line dependency bump, the previous store is restored and only the changed crates are rebuilt.
- **Entries are immutable.** GitHub never rewrites a key: when the exact key hits, nothing is saved, and a new store is saved only under a new key. Hashing `Cargo.lock` is what lets the saved store follow the dependency graph.

The store is verified on every hit ([Security → Store integrity](security.md#store-integrity)): an entry that is damaged or truncated is a miss and is compiled again. A stale or partial cache costs time, not correctness. `FORGE_STORE_VERIFY=1` also quarantines entries that fail verification during a build.

## Keeping the cache bounded

Run `forge store gc` after the build and before the job ends, because the cache is saved at the end of the job:

- `forge store gc --max-size 2G` drops the least recently used units above the limit. Sizes are decimal: `2G` is 2,000,000,000 bytes.
- Units unused for 30 days are dropped by default; `--older-than 14` changes that age, and `--all` empties the store.

`gc` also prunes the C/C++ object cache and the store's quarantine. Repositories have a cache size limit and GitHub evicts least-recently-used entries, so an unbounded store can crowd out everything else. `forge store verify [--dry-run]` rehashes the store and quarantines anything that is damaged.

## Other notes

- **Power.** In CI, `--power auto` already uses every core (`CI=true`, `GITHUB_ACTIONS`, ... are detected) with a parallel frontend ([Power and CPU use](cli.md#power-and-cpu-use)). Use `FORGE_POWER=eco` if the runner is shared.
- **Pin the toolchain.** Prebuilt plugins ship for stable `1.100.1`, stable `1.99.1` and `nightly-2026-11-13`. A `rust-toolchain.toml` that matches one of them avoids the per-crate LLVM fallback ([Toolchain selection](cli.md#toolchain-selection)); `forge doctor` reports a plugin that does not match the active rustc.
- **Keep `FORGE_HOME` absolute.** `$FORGE_HOME/config.toml` is ignored when `FORGE_HOME` is a relative path, on purpose ([Security → Store configuration](security.md#store-configuration)).
- **Other CI systems.** Cache the same directory and key it the same way, and set `FORGE_STORE` if the restored cache is outside your home directory.
