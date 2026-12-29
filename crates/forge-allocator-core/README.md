# forge-allocator-core

[![crates.io](https://img.shields.io/crates/v/forge-allocator-core.svg)](https://crates.io/crates/forge-allocator-core)
[![docs.rs](https://docs.rs/forge-allocator-core/badge.svg)](https://docs.rs/forge-allocator-core)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-allocator-core/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

The platform-independent engine of Forge Alloc manages size classes,
pages, thread-local heaps and returns from other threads. It uses `core`
and obtains virtual memory through its `Os` trait.

## Quick start

For a Rust application, use `forge-allocator` or `forge_std::alloc`.
For an integration that needs the layout policy, add
`forge-allocator-core = "0.3"` under `[dependencies]`.

```rust
use forge_allocator_core::{class_stride, size_class, usable_stride};

fn main() {
    let class = size_class(48, 16).expect("small allocation");
    let stride = class_stride(class);
    assert!(usable_stride(stride) >= 48);
    assert_eq!(stride % 16, 0);
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `size_class`, `class_stride`, `usable_stride` | Map size and alignment to usable capacity |
| `Domain`, `ThreadHeap` | Manage shared state and thread-local pages |
| `Os`, `Platform` | Abstract system services and page geometry |
| `LAYOUT_ID` | Identify the layout shared with the runtime |
| `hardened` | Select extra validation and a distinct layout |

Keep the profile consistent across the engine, OS adapter and ABI.
Global allocator registration belongs in the application.

Windows 11 x64 MSVC passed runtime tests with stock Rust in standard and
hardened profiles, including aligned reallocations and cross-thread frees.
The Forge compiler's Windows backend remains experimental.

[Allocator guide](https://github.com/0xtlt/forge/blob/main/docs/forge-alloc.md) | [Application crate](https://crates.io/crates/forge-allocator)

Licensed under MIT OR Apache-2.0.
