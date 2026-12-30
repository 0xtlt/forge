# rustc_codegen_forge

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md)

A dynamically loaded Rust compiler backend that lowers MIR to Forge IR,
optimizes it and emits objects through the Forge machine backends.

## Build from the Forge checkout

```sh
rustup toolchain install nightly-2026-11-13 --component rustc-dev,llvm-tools,rust-src
cargo build --locked --release -p rustc_codegen_forge -p forge-tool
target/release/forge setup --no-download
target/release/forge doctor
```

The backend links against private compiler interfaces. Use the exact
toolchain used to build the plugin. A different compiler revision can
require a separately built plugin even when the target triple is the same.

For a prebuilt toolchain, follow the [installation guide](https://github.com/0xtlt/forge#install).
The [CLI](https://crates.io/crates/forge-tool) handles selection and
registration. Ordinary Rust applications that only need the library
modules can depend on [`forge-std`](https://crates.io/crates/forge-std)
with stock Cargo.

Licensed under MIT OR Apache-2.0.
