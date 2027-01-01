# forge-serde

[![crates.io](https://img.shields.io/crates/v/forge-serde.svg)](https://crates.io/crates/forge-serde)
[![docs.rs](https://docs.rs/forge-serde/badge.svg)](https://docs.rs/forge-serde)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-serde/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

Define a type once and use it with Forge's JSON, YAML and TOML codecs.
The traits dispatch statically and can borrow from the input lifetime.

## Quick start

Add `forge-serde = "0.3"` under `[dependencies]` to implement a custom
representation. This example writes a newtype as its integer payload.

```rust
use forge_serde::{Result, Serialize, Serializer};

struct Port(u16);

impl Serialize for Port {
    fn serialize<S: Serializer>(&self, out: &mut S) -> Result<()> {
        self.0.serialize(out)
    }
}

fn main() {
    fn accepts_record<T: Serialize>(_: &T) {}
    accepts_record(&Port(443));
}
```

## API and scope

| Entry | Purpose |
| --- | --- |
| `Serialize`, `Serializer` | Write typed values through a codec |
| `Deserialize<'de>`, `Deserializer<'de>` | Read values that may borrow from the input |
| `Value<'de>`, `Data` | Navigate a document, including source offsets |
| `Segment` | Select a key or an array element |
| `Tree` | Consume a document while keeping temporary storage scoped |

These are Forge's own traits. The crate has no feature flags. For derive
macros and format entry points, use [`forge-std`](https://crates.io/crates/forge-std).
The derives understand a documented subset of `#[serde(...)]` options.

[Schema and format guide](https://github.com/0xtlt/forge/blob/main/docs/serialization.md) | [API](https://docs.rs/forge-serde)

Licensed under MIT OR Apache-2.0.
