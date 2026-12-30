# forge-llvm-ir

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-llvm-ir)

Read opaque-pointer LLVM text IR from Clang and lower supported constructs to Forge IR. The parser and data-layout engine are written in Rust and require no libLLVM.

## Working with the API

| Entry | Role |
| --- | --- |
| `parse_module` | Build the syntax tree for a textual module |
| `DataLayout`, `TypeLayouts` | Resolve target-dependent sizes and alignments |
| `Census` | Count constructs in the input |
| `lower_module` | Translate a parsed module |
| `lower_text` | Parse and lower in one call |

Supply textual `.ll` input. Inspect parse diagnostics and unsupported constructs before sending the lowered module to code generation. The supported subset depends on the target and the operations used.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
