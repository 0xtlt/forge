# forge-allocator-os

[![crates.io](https://img.shields.io/crates/v/forge-allocator-os.svg)](https://crates.io/crates/forge-allocator-os)
[![docs.rs](https://docs.rs/forge-allocator-os/badge.svg)](https://docs.rs/forge-allocator-os)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-allocator-os/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std).

The OS adapter supplies the Forge allocator with virtual memory, a clock,
entropy and thread-local state on Linux, macOS and Windows.

## Quick start

For a Rust application, use `forge-allocator` or `forge_std::alloc`.
To inspect the memory geometry used by the engine, add
`forge-allocator-os = "0.3"` under `[dependencies]`.

```rust
fn main() {
    let system = forge_allocator_os::platform().expect("supported platform");
    assert!(system.page_size.is_power_of_two());
    println!("page size = {} bytes", system.page_size);
}
```

## API and features

| Entry | Purpose |
| --- | --- |
| `SystemOs` | Implement the allocator engine's `Os` trait |
| `platform()` | Read and cache the process platform information |
| `tls` | Store thread state and register a thread-exit hook |
| `hardened` | Forward the hardened layout to `forge-allocator-core` |

The crate uses small native bindings and depends on `forge-allocator-core`.
On Linux with musl, load libraries using the allocator at process startup.
Initial-exec thread-local storage can prevent late `dlopen`.

Windows 11 x64 MSVC passed runtime tests with stock Rust in standard and
hardened profiles, including aligned reallocations and cross-thread frees.
The Forge compiler's Windows backend remains experimental.

[Allocator guide](https://github.com/0xtlt/forge/blob/main/docs/forge-alloc.md) | [Application crate](https://crates.io/crates/forge-allocator)

Licensed under MIT OR Apache-2.0.
