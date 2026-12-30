# forge-x86_64

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-x86_64)

Lower Forge IR to x86-64 machine code. The backend implements the System V conventions used on Linux and macOS and the Win64 calling convention.

## Working with the API

| Entry | Role |
| --- | --- |
| `isa` | Construct the target implementation for a triple |
| `isa_with_options` | Choose TLS and frame-pointer behavior |
| `lower` | Select instructions using virtual registers |
| `emit`, `encode` | Lay out frames and encode machine instructions |

The backend uses the shared Forge register allocator. On MSVC, functions with unwind edges are outlined into a parent and funclets. Use the `forge` crate to assemble the compiled functions into an object.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
