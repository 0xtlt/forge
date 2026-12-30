# forge-lto

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-lto)

Combine Forge IR modules recovered from C and C++ objects for link-time optimization. The analysis can also be used from the Rust backend.

## Working with the API

| Entry | Role |
| --- | --- |
| `symbols` | Track object and module definitions and uses |
| `calls` | Reconcile cross-module function signatures |
| `program` | Combine modules for a link |
| `import` | Select closed scalar functions for one caller |
| `partition` | Partition work for the backend |

The IR payload comes from an object built by `forge cc` or `forge c++`. Retain the native objects as linker inputs. An ordinary object without this payload cannot supply a Forge function body.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
