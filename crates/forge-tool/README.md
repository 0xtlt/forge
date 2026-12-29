# forge-tool

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md)

The `forge` command wraps Cargo, selects a compatible compiler backend and
reuses build artifacts through the Forge store. It also provides native
language drivers and source bundles for [Forge Std](https://crates.io/crates/forge-std).

## Install the CLI

```sh
cargo install --locked forge-tool --version 0.3.0
forge --version
```

This package builds the CLI. Rust code generation also needs a backend for
the exact version of `rustc`. The [installation guide](https://github.com/0xtlt/forge#install)
covers release archives, tool managers, Windows and local builds. For a
local backend, register its path with `forge setup --backend PATH` and run
`forge doctor` to check the installation.

## Use it in a Rust package

```sh
forge build --release
forge test
forge std add json regex
forge std warm --release json regex
```

The last two commands add the JSON and regular expression sources, then
prebuild their release configuration. `forge std add full` enables all
eight modules. With no module names the default is JSON, YAML and TOML.
Commit `forge-libs/`, `Cargo.toml` and `Cargo.lock` so other developers can
build the package with ordinary Cargo.

For the compiler library, see [`forge`](https://crates.io/crates/forge).
For native toolchain requirements and platform limits, see the
[CLI reference](https://github.com/0xtlt/forge/blob/main/docs/cli.md).

Licensed under MIT OR Apache-2.0.
