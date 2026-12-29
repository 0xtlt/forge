# forge-allocator

[![crates.io](https://img.shields.io/crates/v/forge-allocator.svg)](https://crates.io/crates/forge-allocator)
[![docs.rs](https://docs.rs/forge-allocator/badge.svg)](https://docs.rs/forge-allocator)
[![MSRV 1.85+](https://img.shields.io/badge/MSRV-1.85%2B-blue.svg)](https://www.rust-lang.org/)
[![MIT OR Apache-2.0](https://img.shields.io/badge/license-MIT%20OR%20Apache--2.0-blue.svg)](https://docs.rs/crate/forge-allocator/latest/source/)

> Part of [`forge-std`](https://crates.io/crates/forge-std) - use standalone or enable `features = ["alloc"]` on `forge-std`.

Install Forge Alloc as the global allocator in a Rust application. It runs
with stock Cargo, with no compiler plugin or third-party dependency.

## Why forge-allocator?

- Thread-local heaps serve small allocations and accept remote frees.
- Large or highly aligned requests use direct reservations when necessary.
- A single application-level declaration covers `Vec`, `String` and `Box`.
- Opt in to extra validation and a bounded quarantine with one feature.

| Workload | Forge Alloc | glibc 2.41 | jemalloc 5.3.0 |
| --- | ---: | ---: | ---: |
| Parse and print a Rust file | 126.958 ms | 172.285 ms | 130.897 ms |
| Peak resident memory | 49.143 MiB | 53.389 MiB | 60.938 MiB |

On this workload, wall time fell by 26.3% against glibc and 3.0% against
jemalloc. Median cold release builds took **0.912 s** for `forge-allocator`
and **1.073 s** for `forge-std` with just `alloc`.

The [benchmark](https://github.com/0xtlt/forge/blob/main/docs/benchmarks.md#forge-std) ran on a Linux Ryzen 7 2700X
with stock Rust 1.101.0. Builds used six empty targets and cached sources.
Each of 30 rounds ran all three allocators in rotating order. The client
used `syn` and `quote` on 1,138,827 bytes of Rust, with identical output.
Runtime used the standard profile via `forge_std::alloc`. Allocation
patterns, OS settings and thread counts can change the result.

## Install

Choose one dependency in `Cargo.toml`.

```toml
[dependencies]
forge-allocator = "0.3"
# Or import through forge_std::alloc
# forge-std = { version = "0.3", default-features = false, features = ["alloc"] }
```

For a project with bundled sources, run these commands instead.

```sh
forge std add alloc
forge std warm --release alloc
```

## Quick start

Declare the global allocator once, in your final binary. Adding the
dependency alone leaves the process allocator unchanged.

```rust
use forge_allocator::ForgeAlloc;

#[global_allocator]
static GLOBAL: ForgeAlloc = ForgeAlloc::new();

fn main() {
    let mut buffer = Vec::with_capacity(64);
    buffer.extend(0_u32..10_000);
    let worker = std::thread::spawn(move || {
        assert_eq!(buffer.last(), Some(&9_999));
        drop(buffer);
    });
    worker.join().unwrap();
}
```

The vector grows on the main thread. The worker releases its allocation
when it finishes. If you use the umbrella crate, change the import to
`use forge_std::alloc::ForgeAlloc;`.

## API and features

| Entry | Purpose |
| --- | --- |
| `ForgeAlloc::new()` | Construct a const `GlobalAlloc` handle |
| `collect_thread(force)` | Request collection on the current thread |
| `collect_domain(force)` | Request collection of shared resources |
| `stats()`, `entropy_quality()` | Inspect allocator state |
| `hardened` | Enable checks, payload scrubbing, guards and bounded quarantine |
| `forge-std/alloc-hardened` | Select the same profile through the umbrella crate |

## Scope and limits

- Windows 11 x64 MSVC passed runtime tests with stock Rust in standard
  and hardened profiles, including aligned reallocation and cross-thread
  frees in release binaries. The Forge compiler's Windows backend is
  experimental.
- On Linux with musl, load a `cdylib` using this allocator at process
  startup. Initial-exec thread-local storage can prevent late `dlopen`.
- The hardened profile costs CPU time and memory. Benchmark it against
  your own allocation sizes and lifetimes.
- To select the allocator through `forge build --release --allocator=forge`,
  remove the explicit global allocator first. Eligible executables can then
  use compiler-selected size classes. `--allocator=forge-hardened` retains
  the full validation path.

[Platform and integration guide](https://github.com/0xtlt/forge/blob/main/docs/forge-alloc.md) | [API](https://docs.rs/forge-allocator)

Licensed under MIT OR Apache-2.0.
