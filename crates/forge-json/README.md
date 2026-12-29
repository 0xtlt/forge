# forge-json

[![crates.io](https://img.shields.io/crates/v/forge-json.svg)](https://crates.io/crates/forge-json)
[![docs.rs](https://docs.rs/forge-json/badge.svg)](https://docs.rs/forge-json)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-json/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Read and write typed RFC 8259 data, borrow raw JSON tokens and stream
records without collecting an entire file.

## Quick start

Add `forge-json = "0.3"` under `[dependencies]`. For one schema shared with
YAML and TOML, import `forge_std::json` and the `forge-std` derives instead.

```rust
fn main() -> forge_json::Result<()> {
    let ids: Vec<u64> = forge_json::from_slice(b"[1,2,3]")?;
    assert_eq!(ids.iter().sum::<u64>(), 6);
    assert_eq!(forge_json::to_string(&ids)?, "[1,2,3]");
    Ok(())
}
```

## API and features

| Entry | Use |
| --- | --- |
| `from_str`, `from_slice` | Decode borrowed or owned data |
| `to_string`, `to_vec` | Encode compact UTF-8 |
| `stream`, `stream_array` | Iterate borrowed input lazily |
| `stream_reader`, `stream_array_reader` | Read owned items from `BufRead` |
| `validate`, `get_raw` | Validate bytes or extract a raw member |
| `derive` (default) | Provide the `ForgeJson` derive via `forge-serde-derive` |

The decoder validates skipped fields and limits nesting to 128. Use
`from_stream` for whitespace-separated texts, including NDJSON. Disable
default features for a direct dependency without a procedural macro.

[JSON guide](https://github.com/0xtlt/forge/blob/main/docs/json.md) | [Schema guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | [API](https://docs.rs/forge-json)

Licensed under MIT OR Apache-2.0.
