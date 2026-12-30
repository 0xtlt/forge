# Reproducing the configuration benchmarks

Run the scripts from a clean checkout on Linux x86-64. They require Python
3.11 or newer, PyYAML, Git, Cargo, util-linux (`taskset`), GNU coreutils and
a working C/C++ toolchain. The comparison crates only enter disposable
clients. The first run downloads their dependencies. Use `--locks PATH` to
reuse dependency locks from a previous result. The sample below uses logical
CPU 10. Select an available core on the test host.

```sh
export RUSTUP_TOOLCHAIN=nightly-2026-11-13
out="$PWD/target/format-results"
mkdir -p "$out"
nice -n 10 python3 -B bench/formats/run.py --out "$out" \
    --cpu 10 --rows 2048 --blocks 5 --rounds 9 --build-rounds 5
```

`run.py` creates a service inventory with names, teams, ports, replicas,
optional contacts, weights and tags. YAML uses block and flow collections.
TOML uses arrays of tables and inline arrays. The two inputs describe the
same data. The generator verifies each input and each implementation's
output against the original Python values with `tomllib` and PyYAML. Every
Rust client round-trips the first result and checks the output bytes in
subsequent iterations. All checking and file I/O occur outside the timer.

- `forge-yaml` and `forge-toml` use `CompactStr` with one format feature.
  `string-yaml` and `string-toml` use the same code and `String`.
  `serde-yaml` uses `serde_yaml`. `serde-toml` uses `toml`. Both use Serde
  derives and `String`. The Rust model is common to all six clients.
- Runtime measurements use release builds, one pinned thread and a seeded
  shuffle for each block. Iteration 0 is retained as a warm-up and excluded
  from summaries. `combined_ms` is the median of per-iteration sums. The
  separate allocator binary uses the counter in [measure.rs](../json/measure.rs).
  Allocation totals include reallocation calls. Live bytes measure the
  change in outstanding requested sizes at each boundary, excluding the
  input and allocator overhead. They do not measure peak memory.
- Compilation measurements use two jobs, an empty target per repetition and
  an offline, locked dependency graph. `cold` includes compilation and linking.
  `noop` repeats the build. `edit` changes the input buffer reservation.
  `schema` renames a field in Rust while preserving its serialized spelling.
  Every resulting executable is run against the same input and checked.
  The OS cache remains warm throughout. Only Cargo runs these configuration
  benchmarks. The [JSON comparison](../json/README.md) also uses Forge.
- Raw measurements are in `runtime.csv`, `allocations.csv` and `builds.csv`.
  Recompute summaries with `--stages summary`. To split stages across runs
  use a new dedicated `--work DIR` and select `--stages instrument` followed
  by `--stages runtime builds`. Remove that directory after the last stage.

## Independent parsers and upstream fixtures

The extra suites can live outside the checkout. The TOML reader checks all
valid and invalid documents in the upstream 1.0 list. The differential test
compares supported values after writing them back, including valid examples
and the manifests and lockfile of this workspace. The YAML reference uses
PyYAML's safe loader with YAML 1.2 Core implicit resolution. The extra YAML
diagnostic checks cases with a single JSON reference or an error marker.
It records individual outcomes, including cases with numerically equivalent
JSON number spellings. The script fails on mismatches.

```sh
git clone https://github.com/toml-lang/toml-test.git "$out/toml-test"
git -C "$out/toml-test" checkout --detach 96fd088448ec0f4d9f061c730ed7854399c46faf
git clone --branch data https://github.com/yaml/yaml-test-suite.git "$out/yaml-suite"
git -C "$out/yaml-suite" checkout --detach 6ad3d2c62885d82fc349026c136ef560838fdf3d
export TOML_TEST_SUITE="$out/toml-test/tests"
cargo test --locked -p forge-toml -p forge-yaml -p forge-std -- --nocapture
python3 -B bench/formats/diff.py --cases 10000 --toml-test "$out/toml-test" \
    --yaml-suite "$out/yaml-suite" --report "$out/yaml-diagnostic.json"
```

## Distribution, memory safety and ABI

Build the release Forge CLI and backend as described in the JSON guide.
Install Rust 1.85.0, stable and the nightly pinned in `rust-toolchain.toml`.
Run the reference clients first to cache their dependencies, including
`serde` 1.0.230 with derives and `serde_json` 1.0.157 for the compatibility
probe. The verification runs offline and never publishes.

`distribution.sh` packages the 16 libraries, checks the licenses, README
files and checksums, and uses Cargo's temporary registry from a clean Cargo
home. It compiles the serialization guide, tries a renamed dependency
without default features, checks diagnostics and combines Serde and Forge
derives. The five direct crates for allocation, hashing, time, logging and
regex must build without a procedural macro. Both `forge-allocator` and
`forge_std::alloc` run in standard and hardened configurations.

The script tests each of these selections in **dev and release**. Each
case warms an empty Forge store, checks that the project stayed untouched,
adds the bundled sources, verifies the dependency graph and store hits,
and runs the program with both Forge and ordinary Cargo.

| Test label | Arguments to `forge std add` and `forge std warm` |
| --- | --- |
| `all` | No arguments, selecting JSON, YAML and TOML |
| `json`, `yaml`, `toml` | One format at a time |
| `alloc`, `alloc-hardened` | One allocator profile at a time |
| `hash`, `time`, `log`, `regex` | One module at a time |
| `time-log` | `time log` |
| `full` | All eight modules |
| `full-hardened` | `full alloc-hardened` |

The output includes a portable `registry/` and `consumer/`. Copy both
directories together, enter `consumer/` and run `cargo run --locked --offline`
to try the packaged sources with a fresh Cargo installation.

```sh
bash bench/formats/distribution.sh "$out/verification"
bash bench/formats/abi.sh
rustup component add miri rust-src
cargo miri setup
python3 -B bench/formats/miri.py --toml-test "$out/toml-test" --yaml-suite "$out/yaml-suite"
CARGO_PROFILE_DEV_OPT_LEVEL=0 MIRIFLAGS=-Zmiri-strict-provenance \
    cargo miri test --locked -p forge-rt -p forge-serde -p forge-json \
    -p forge-yaml -p forge-toml -p forge-std -p forge-std-json --lib --tests
```

To verify the compiler archives as well, run
`cargo package --locked --offline --workspace --exclude forge-cc-native`
from a checkout with Git symlinks enabled. Cargo copies the linked headers,
toolchain, release keys and library sources into the archives as regular
files. The workspace command supplies unpublished dependencies through
Cargo's temporary registry. Packaging `forge-tool` alone requires those
exact versions in the selected registry.

The ABI check uses the Cargo and Forge release libraries plus an ASan build.
Each runs C11 against the dynamic library and C++11 against the static library.
It checks all ten exported names against the v1 header. The instrumented
clients also use UBSan. The extra Miri client embeds the upstream TOML and
YAML inputs to keep filesystem isolation enabled. The larger mutation test
also runs natively and under AddressSanitizer. All temporary clients and stores are removed on exit.
