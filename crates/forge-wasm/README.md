# forge-wasm

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-wasm)

Generate relocatable WebAssembly objects for `wasm32-unknown-unknown` and `wasm32-wasip1` from Forge IR.

## Working with the API

| Entry | Role |
| --- | --- |
| `isa` | Construct the WebAssembly target implementation |
| `features` | Describe WebAssembly target features |
| `lower` | Lower functions and control flow |
| `encode`, `object` | Encode instructions and relocatable sections |

The output follows WebAssembly Linking Convention v2. Link it with `wasm-ld` or `rust-lld -flavor wasm`. An unwinding module requires exception handling support from the target environment.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
