# forge-hash

[![crates.io](https://img.shields.io/crates/v/forge-hash.svg)](https://crates.io/crates/forge-hash)
[![docs.rs](https://docs.rs/forge-hash/badge.svg)](https://docs.rs/forge-hash)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-hash/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std) - use standalone or enable `features = ["hash"]` on `forge-std`.

Compute a checksum as bytes arrive, print a stack-backed digest, or count
trusted keys in a fast hash table.

## Why forge-hash?

- One crate supplies SHA-256, HMAC-SHA256, BLAKE3 and table hashing.
- Incremental and one-shot APIs produce the same 32-byte digest type.
- Use only `core` by turning off the default `std` feature.
- No build script, procedural macro or third-party dependency is required.

| Measurement | forge-hash | Reference |
| --- | ---: | ---: |
| Cold release build | 0.782 s | 4.860 s for the three crates together |
| Cold dev build | 0.720 s | 4.757 s for the three crates together |
| BLAKE3, 64 MiB with AVX2 | 2,732.4 MiB/s | 2,217.0 MiB/s with `blake3` |
| SHA-256, 64 B with SHA-NI | 922.2 MiB/s | 794.6 MiB/s with `sha2` |
| Successful lookup, 100k keys | 4.525 ns | 4.707 ns with `ahash` |

[Measurements](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std) used Rust 1.101.0 on a
shared Linux Ryzen 7 2700X. The build compares applications using all three
operations against `sha2` 0.11.3, `blake3` 1.8.9 and `ahash` 0.8.17. Times
are medians of five builds with cached sources and empty targets. Digest
throughput used three single-threaded runs with 21 samples each.
Large SHA-256 inputs were close to parity. Under competing load, table
lookups were slower than `ahash` in a separate run.

## Install

Choose one dependency in `Cargo.toml`.

```toml
[dependencies]
forge-hash = "0.3"
# Or import through forge_std::hash
# forge-std = { version = "0.3", default-features = false, features = ["hash"] }
```

For a project with bundled sources, run these commands instead.

```sh
forge std add hash
forge std warm --release hash
```

## Quick start

Read chunks from a stream without collecting the entire input.

```rust
use forge_hash::{sha256, Sha256};

fn main() {
    let mut state = Sha256::new();
    for chunk in [b"hello ".as_slice(), b"world"] {
        state.update(chunk);
    }
    let digest = state.finalize();
    assert_eq!(digest, sha256(b"hello world"));
    println!("{}", digest.to_hex());
}
```

Count known labels from an application. The map alias uses
`FastBuildHasher` and supports the usual entry API.

```rust
use forge_hash::HashMap;

fn main() {
    let mut counts = HashMap::default();
    for label in ["hit", "miss", "hit"] {
        *counts.entry(label).or_insert(0_u32) += 1;
    }
    assert_eq!(counts["hit"], 2);
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `sha256`, `Sha256` | One-shot and streaming SHA-256 |
| `hmac_sha256`, `HmacSha256` | One-shot and streaming message authentication |
| `blake3`, `Blake3`, `OutputReader` | Hash, stream and read extended output |
| `Digest`, `Hex`, `constant_time_eq` | Borrow bytes, print lowercase hex or compare byte slices |
| `FastHasher`, `FastBuildHasher` | Hash trusted table keys |
| `std` (default) | Runtime CPU detection and `HashMap` / `HashSet` aliases |

## Scope and limits

- Fast table hashes are for trusted keys. Keep them out of authentication
  and adversarial input paths.
- With `default-features = false` on `forge-hash`, CPU features are chosen
  at compile time. Collection aliases require `std`.
- The three reference crates have different feature sets. Compare the
  operations your application actually uses.

[Hash guide](https://github.com/0xtlt/forge/blob/main/docs/hash.md) | [API](https://docs.rs/forge-hash)

Licensed under MIT OR Apache-2.0.
