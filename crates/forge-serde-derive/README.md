# forge-serde-derive

[![crates.io](https://img.shields.io/crates/v/forge-serde-derive.svg)](https://crates.io/crates/forge-serde-derive)
[![docs.rs](https://docs.rs/forge-serde-derive/badge.svg)](https://docs.rs/forge-serde-derive)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-serde-derive/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Derive Forge's serialization traits directly from Rust tokens. The macros
use the compiler's `proc_macro` API and have no third-party dependencies.

## Quick start

Add `forge-std = "0.3"` under `[dependencies]`. It re-exports the traits
and macros together, even with its default features disabled. This example
keeps the default `json` feature enabled.

```rust
use forge_std::{json, Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[forge(rename_all = "camelCase")]
struct Job {
    job_id: u64,
    #[forge(default)]
    retries: u8,
}

fn main() -> forge_std::Result<()> {
    let job: Job = json::from_str(r#"{"jobId":42}"#)?;
    assert_eq!(job.retries, 0);
    assert_eq!(json::to_string(&job)?, r#"{"jobId":42,"retries":0}"#);
    Ok(())
}
```

## Macros and attributes

| Entry | Use |
| --- | --- |
| `Serialize`, `Deserialize` | Derive either direction independently |
| `#[forge(rename_all = "camelCase")]` | Share external field names across formats |
| `#[forge(default)]` | Fill missing fields with a default value |
| `#[forge(crate = "my_std")]` | Use a renamed umbrella dependency |
| `ForgeJson` | Derive through the direct `forge-json` crate's `derive` feature |

The macro crate has no feature flags. The supported `#[serde(...)]`
subset maps to Forge traits. Unknown `#[forge(...)]` options fail at compile
time. Serde-specific options under `#[serde(...)]` are ignored.

[Attribute guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | [API](https://docs.rs/forge-serde-derive)

Licensed under MIT OR Apache-2.0.
