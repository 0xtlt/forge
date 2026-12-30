# forge-codegen

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-codegen)

Implement a machine backend for Forge. This layer defines the contract between a verified IR function and a target-specific instruction selector.

## Working with the API

| Entry | Role |
| --- | --- |
| `TargetIsa` | Compile a function using a target instruction set |
| `CompiledFunction` | Return machine bytes, relocations and unwind data |
| `Triple` | Describe the target platform |
| `regalloc` | Assign registers and spill slots to live ranges |
| `legalize` | Rewrite unsupported operations for machine lowering |

The AArch64, x86-64 and WebAssembly crates implement the target interface. Use the `forge` facade when you want the complete object pipeline.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
