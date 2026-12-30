# forge-rt

[![crates.io](https://img.shields.io/crates/v/forge-rt.svg)](https://crates.io/crates/forge-rt)
[![docs.rs](https://docs.rs/forge-rt/badge.svg)](https://docs.rs/forge-rt)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-rt/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Store immutable UTF-8 in a compact value shared by the Forge codecs.
`CompactStr` is 24 bytes. It stores up to 23 bytes inline and shares the
backing storage of longer strings on clone.

## Quick start

Add `forge-rt = "0.3"` under `[dependencies]`. The same type is available
as `forge_std::CompactStr` and `forge_std::str::CompactStr` with every
optional feature disabled.

```rust
use forge_rt::CompactStr;

fn main() {
    let name = CompactStr::from("build");
    assert!(name.is_inline());
    let path = CompactStr::from("events/2026/12/deployments.json");
    let copy = path.clone();
    drop(path);
    assert_eq!(copy.as_str(), "events/2026/12/deployments.json");
}
```

## API and scope

| Entry | Use |
| --- | --- |
| `From<&str>`, `From<String>` | Construct from borrowed or owned UTF-8 |
| `as_str()` | Borrow a string slice |
| `is_inline()` | Check where the bytes live |
| `Eq`, `Hash` | Compare or hash by contents |

There are no feature flags. The representation is private. For a C or
C++ caller, use the opaque type in `forge_std_json.h` from
[`forge-std-json`](https://crates.io/crates/forge-std-json).

[API](https://docs.rs/forge-rt) | [Native interface](https://github.com/0xtlt/forge/blob/main/docs/json.md)

Licensed under MIT OR Apache-2.0.
