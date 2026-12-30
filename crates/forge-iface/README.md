# forge-iface

[Forge](https://github.com/0xtlt/forge) | [Architecture](https://github.com/0xtlt/forge/blob/main/docs/architecture.md) | [API](https://docs.rs/forge-iface)

Describe synchronous contracts for Forge Hub. The same definition drives data layout, ownership transfer and generated bindings across languages.

## Working with the API

| Entry | Role |
| --- | --- |
| `parse`, `inline` | Read a contract or an inline definition |
| `Type`, `Field`, `Definition` | Describe portable values, views and handles |
| `Function`, `Contract` | Group callable operations and their signatures |
| `Target`, `Layout` | Represent the target and its data layout |

Choose owned types for transferred resources and views for borrowed inputs. The [Hub guide](https://github.com/0xtlt/forge/blob/main/docs/hub.md) shows how a project supplies contracts and uses the generated bindings.

Use matching versions of the Forge compiler crates when exchanging IR or machine-level types.

Licensed under MIT OR Apache-2.0.
