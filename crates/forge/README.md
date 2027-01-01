# forge

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge)

Compile a Forge IR module into a relocatable object. This library is the entry point for compiler frontends and tools that already produce Forge IR.

## Working with the API

| Entry | Role |
| --- | --- |
| `ir` | Build a module using the re-exported Forge IR types |
| `lookup_isa` | Select a code generator by target triple |
| `CompileOptions` | Choose verification, optimization level and worker count |
| `compile_module` | Return the object as a byte vector |
| `compile_module_to` | Write the object to a destination |

For the `forge` command, install [`forge-tool`](https://crates.io/crates/forge-tool). For JSON, time and the other Rust libraries, start with [`forge-std`](https://crates.io/crates/forge-std).

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
