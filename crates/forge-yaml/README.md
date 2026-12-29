# forge-yaml

[![crates.io](https://img.shields.io/crates/v/forge-yaml.svg)](https://crates.io/crates/forge-yaml)
[![docs.rs](https://docs.rs/forge-yaml/badge.svg)](https://docs.rs/forge-yaml)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-yaml/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Read configuration documents with YAML 1.2 Core scalar resolution.
The writer emits block collections and quotes string values.

## Quick start

Add `forge-yaml = "0.3"` under `[dependencies]`. To derive record types
that also work with JSON and TOML, use `forge_std::yaml`.

```rust
fn main() -> forge_yaml::Result<()> {
    let ports: Vec<u16> = forge_yaml::from_str("- 80\n- 443\n")?;
    assert_eq!(ports, [80, 443]);
    let saved = forge_yaml::to_string(&ports)?;
    assert_eq!(forge_yaml::from_str::<Vec<u16>>(&saved)?, ports);
    Ok(())
}
```

## API and scope

| Entry | Use |
| --- | --- |
| `from_str`, `from_slice` | Read one document |
| `stream` | Iterate documents separated by `---` or `...` |
| `get`, `get_path` | Select nested values by key or index |
| `to_string`, `to_vec` | Write YAML as text or UTF-8 bytes |
| `yaml` on `forge-std` | Enable this codec with shared derives |

The reader handles flow and block collections, scalar keys, quoted and
block strings, anchors and backward aliases. Limits are 64 nesting levels,
4,096 anchors and 8 MiB of estimated copying and expansion. Complex keys,
custom tag constructors and YAML merge semantics are outside this subset.

[Schema and format guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | [API](https://docs.rs/forge-yaml)

Licensed under MIT OR Apache-2.0.
