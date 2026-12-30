# forge-interp

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-interp)

Test a frontend or optimization by interpreting Forge IR before and after a transformation. Execution has a configurable step limit.

## Working with the API

| Entry | Role |
| --- | --- |
| `Val` | Represent typed bit patterns |
| `Memory` | Model data objects, a stack and a heap |
| `Interpreter` | Evaluate a module and observe calls |
| `run_outcome` | Record the outcome of a function call |
| `check_refines` | Compare an original and a transformed outcome |
| `progen` | Generate test programs |

The interpreter models a little-endian address space with synthetic function addresses. Its results are intended for differential tests. Check target ABI and native linking separately.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
