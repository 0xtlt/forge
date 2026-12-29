# forge-toml

[![crates.io](https://img.shields.io/crates/v/forge-toml.svg)](https://crates.io/crates/forge-toml)
[![docs.rs](https://docs.rs/forge-toml/badge.svg)](https://docs.rs/forge-toml)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-toml/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Read and write TOML 1.0 documents with a table at the root. Use maps for
dynamic keys or share a derived schema across JSON, YAML and TOML.

## Quick start

Add `forge-toml = "0.3"` under `[dependencies]`. Applications using the
umbrella crate can import `forge_std::toml`.

```rust
use std::collections::BTreeMap;

fn main() -> forge_toml::Result<()> {
    let mut ports: BTreeMap<String, u16> = forge_toml::from_str("api = 443")?;
    ports.insert("metrics".into(), 9090);
    let text = forge_toml::to_string(&ports)?;
    let saved: BTreeMap<String, u16> = forge_toml::from_str(&text)?;
    assert_eq!(saved["api"], 443);
    assert_eq!(saved["metrics"], 9090);
    Ok(())
}
```

## API and scope

| Entry | Use |
| --- | --- |
| `from_str`, `from_slice` | Decode a TOML table |
| `get`, `get_path` | Select fields or array elements |
| `to_string`, `to_vec` | Encode text or UTF-8 bytes |
| `toml` on `forge-std` | Enable this codec with shared derives |

The reader supports arrays of tables, dotted and quoted keys, multiline
strings, inline tables and mixed arrays. Date and time literals are
validated and exposed as text. Writing that text produces a quoted string.
Map entries with `None` are omitted. Integers must fit in `i64` and nesting
is limited to 64 levels.

[Schema and format guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | [API](https://docs.rs/forge-toml)

Licensed under MIT OR Apache-2.0.
