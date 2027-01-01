# forge-object

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-object)

Write relocatable Mach-O, ELF, COFF or WebAssembly objects from compiled functions and Forge declarations.

## Working with the API

| Entry | Role |
| --- | --- |
| `ObjectOptions` | Configure how functions, data and sections are emitted |
| `write_object` | Collect the object in memory |
| `write_object_to` | Stream an object into a writer |
| `read_ir_payload` | Read embedded Forge IR from an object |

Use C-level symbol names in the IR. The writer applies platform conventions such as the leading underscore on Mach-O. Pass the resulting object to a linker for the target.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
