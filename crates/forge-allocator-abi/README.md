# forge-allocator-abi

[![crates.io](https://img.shields.io/crates/v/forge-allocator-abi.svg)](https://crates.io/crates/forge-allocator-abi)
[![docs.rs](https://docs.rs/forge-allocator-abi/badge.svg)](https://docs.rs/forge-allocator-abi)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-allocator-abi/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

This crate connects Forge Alloc to Rust's `GlobalAlloc` interface and
exposes optional compiler shims and a C SDK.

## Quick start

For application code, use `forge-allocator` or `forge_std::alloc`. Runtime
integrators can add `forge-allocator-abi = "0.3"` under `[dependencies]` and
inspect the layout selected for the build.

```rust
use forge_allocator_abi::{ForgeAlloc, LAYOUT_ID};

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();

fn main() {
    let data = vec![7_u8; 4096];
    assert_eq!(data.len(), 4096);
    drop(data);
    GLOBAL.collect_thread(false);
    println!("runtime layout = {LAYOUT_ID:016x}");
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `ForgeAlloc` | Install the allocator and inspect statistics |
| `private-shims` | Export the compiler's runtime hooks and layout sentinel |
| `c-sdk` | Export the C SDK symbols |
| `panic-abort` | Supply a panic handler for an aborting standalone runtime |
| `staticlib` | Combine the shims, C SDK and panic handler features |
| `hardened` | Enable checks, scrubbing, guards and bounded quarantine |

Use a consistent profile across linked components. Build standalone runtime
archives with `panic = "abort"`. Keep the two allocation interfaces paired
with their respective release functions.

Windows 11 x64 MSVC passed runtime tests with stock Rust in standard and
hardened profiles, including aligned reallocations and cross-thread frees.
The Forge compiler's Windows backend remains experimental.

[Allocator guide](https://github.com/0xtlt/forge/blob/main/docs/forge-alloc.md) | [Application crate](https://crates.io/crates/forge-allocator)

Licensed under MIT OR Apache-2.0.
