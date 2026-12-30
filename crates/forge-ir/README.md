# forge-ir

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-ir)

Construct and verify the compact SSA representation consumed by Forge. Functions use indexed entities and pass values into blocks through block parameters.

## Working with the API

| Entry | Role |
| --- | --- |
| `Module`, `Function` | Own declarations and function bodies |
| `builder` | Construct instructions and control flow |
| `verify` | Check input and transformed IR |
| `analysis` | Compute control-flow properties |
| `parse`, `print` | Read and inspect the textual representation |

Run verification when introducing a new frontend or optimization. A function can be processed independently while workers share immutable module declarations.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
