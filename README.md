<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/header-dark.png">
    <img alt="Forge" src="assets/brand/header-light.png" width="420" height="120">
  </picture>
</p>

<h3 align="center">One compiler backend and a shared build cache for nine languages.</h3>

<p align="center">Type <code>forge</code> wherever you'd type <code>cargo</code>.</p>

<p align="center">
  <a href="https://forge.prismsdk.dev/"><img alt="Website: forge.prismsdk.dev" src="https://img.shields.io/badge/website-forge.prismsdk.dev-c2410c?style=for-the-badge&labelColor=1f2430"></a>
</p>

<p align="center">
  <a href="https://github.com/0xtlt/forge/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/0xtlt/forge?style=flat&label=release&labelColor=0d1117&color=c2410c"></a>&nbsp;
  <a href="#install"><img alt="Platforms: macOS arm64 &middot; Linux x86-64 and arm64" src="https://img.shields.io/badge/macOS%20%C2%B7%20Linux-arm64%20%C2%B7%20x86--64-1f2430?style=flat&labelColor=0d1117"></a>&nbsp;
  <a href="#license"><img alt="License: MIT or Apache-2.0" src="https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-1f2430?style=flat&labelColor=0d1117"></a>
</p>

<p align="center">
  <a href="#install">Install</a> &nbsp;&middot;&nbsp;
  <a href="#quick-start">Quick start</a> &nbsp;&middot;&nbsp;
  <a href="#benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#forge-std">Forge Std</a> &nbsp;&middot;&nbsp;
  <a href="#built-in-tools">Tools</a> &nbsp;&middot;&nbsp;
  <a href="#documentation">Docs</a>
</p>

**Forge 0.3.0** compiles **Rust, C, C++, Zig, Go, Swift, Blood, Objective-C, and Objective-C++** through a single native backend (x86-64, AArch64, WebAssembly) and shared content-addressed cache, with **Forge codegen enabled by default** across all nine languages and zero manifest changes.

It also ships [**Forge Allocator**](docs/forge-alloc.md) and [**Forge Std**](#forge-std): eight zero-dependency Rust modules available on crates.io (Rust 1.85+, stock Cargo) or pre-warmed inside Forge.

## Install

**macOS (Apple Silicon) & Linux (x86-64 / arm64):**

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
```

**Windows (PowerShell, experimental native MSVC):**

```powershell
irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1 | iex
```

**Upgrade anytime:** `forge self-update`

Need WSL2, Foundry `rforge` alias, `mise`/`ubi`, Nix Flakes, or building from source? See the [Installation Guide](docs/install.md).

## Quick start

In any Rust project (ships prebuilt plugins for stable Rust `1.101.0`, `1.100.1`, `1.99.1`, and `nightly-2026-11-13`):

```sh
forge build --release                      # Cargo + Forge backend + shared cache
forge build --release --allocator=forge    # opt into Forge Allocator per binary
forge test --fast                          # parallel per-process test runner
forge watch                                # instant re-check on file edits
forge std add full                         # optional: pre-warm all 8 Forge Std modules
```

Other languages (default Forge codegen, no mode flags):

```sh
forge cc -O2 main.c -o app                 # C / Objective-C (-fobjc-arc)
forge c++ -O2 -std=c++20 main.cpp -o app   # C++ / Objective-C++
forge zig build-exe -OReleaseFast main.zig -lc
forge go build ./...
forge swift build -c release               # or: forge swiftc -O main.swift -o app
forge blood run --release
forge hub build --plan                     # multi-language forge.toml workspace
```

See [Toolchain status & Turbo mode](docs/status.md) for `FORGE_TURBO=true`, 20+ Rust cross-compilation targets, and automatic LLVM fallbacks.

## Benchmarks

Real open-source projects, default flags, byte-for-byte verified outputs. Values show **native tool -> Forge** (lower is better).

### Linux x86-64

| Project | Native tool | Cold build | 1-file / warm | Runtime |
| :--- | :--- | ---: | ---: | ---: |
| **Rust** · `ripgrep 15.1.0` | Cargo + LLVM | 7.27 s -> **3.89 s** (**1.87x**) | 2.33 s -> **0.58 s** (**4.00x**) | 83.7 -> **79.8 ms** (**-4.7%**) |
| **C** · `SQLite 3.55.0` (`-O2`) | Clang 23 | 8.80 s -> **2.39 s** (**3.68x**) | **3.57x** (1-file) | 115.4 -> **111.7 ms** (**-3.3%**) |
| **C** · `Zstd 1.6.0` (`-O2`, 41/41) | Clang 23 | 3.03 s -> **2.80 s** (**-7.5%**) | **-25.5%** to **-41.0%** | 120.5 -> **118.7 ms** (**-1.6%**) |
| **C++** · `simdjson 5.6.0` (`-O2`) | Clang++ 23 | 4.41 s -> **1.93 s** (**2.28x**) | **2.24x** (1-file) | 17.67 -> **17.04 ms** (**-3.6%**) |
| **C++** · `Ninja 1.13.2` (32/32) | Clang++ 23 | **-24.1%** paired median | **-32.9%** (1-file) | 126.8 -> **116.1 ms** (**-7.5%**) |
| **Blood** · `bgrep 0.1.9` (106/106) | Blood 0.0.26 | 13.83 s -> **8.97 s** (**1.54x**) | 32.4 -> **13.9 ms** (**2.33x**) | 301.5 -> **261.1 ms** (**-13.4%**) |

`ripgrep 15.1.0` binary size: **11.4 MB** with Forge vs **31.1 MB** with Cargo + LLVM (329/329 upstream integration tests pass).

### macOS arm64 (Apple M4 Pro)

| Project | Native tool | Cold build | 1-file / warm | Runtime |
| :--- | :--- | ---: | ---: | ---: |
| **Zig** · `ZLS 0.17.1` | Zig 0.17.1 | 75.9 s -> **43.4 s** (**1.75x**; **3.99x** w/ line tables) | 37.3 s -> **4.70 s** (**7.92x**) | 63.4 -> **62.7 ms** (**-1.2%**) |
| **Go** · `esbuild v0.28.2` | Go 1.27.5 | 3.70 s -> **3.65 s** (up to **-4.1%**) | **-20.0% to -21.1%** relink | 21.26 -> **21.09 ms** (**-0.8%**) |
| **Swift** · `swift-format 6.4.4` | Swift 6.4.4 | 148.4 s -> **116.2 s** (**-21.7%**) | **-30.5%** 1-file / **-53.3%** warm | 321.4 -> **315.8 ms** (**-1.8%**) |
| **ObjC** · `FMDB 2.7.12` | Apple Clang | 643.8 -> **569.5 ms** (**-11.5%**) | **-9.7%** (1-file) | 243.5 -> **240.9 ms** (**-1.1%**) |
| **ObjC++** · `simdjson` + Foundation | Apple Clang++ | 1.56 s -> **1.16 s** (**-25.5%**) | **-3.4%** (1-file) | 105.4 -> **104.2 ms** (**-1.1%**) |

Full methodology, hardware specs, and sample counts: [docs/benchmarks.md](docs/benchmarks.md).

## Forge Std

[`forge-std`](crates/forge-std/README.md) bundles **eight zero-dependency Rust modules** (Rust 1.85+) under one crate. Use them with standard Cargo from crates.io, or pre-warmed locally via `forge std add` / `forge std warm`:

```toml
[dependencies]
forge-std = { version = "0.3", features = ["full"] }
# Or individual crates: forge-json, forge-yaml, forge-toml, forge-allocator,
# forge-hash, forge-time, forge-log, forge-regex
```

| Module | Standalone crate | Cold release build | Runtime vs reference |
| :--- | :--- | ---: | :--- |
| [`json`](docs/json.md) | [`forge-json`](crates/forge-json) | 0 external deps | **1.87x** on 207 MB GH Archive (**5.54x** 3-field) vs `serde_json` |
| [`yaml`](docs/serialization.md) | [`forge-yaml`](crates/forge-yaml) | 0 external deps | **2.78x** on 2,048-service inventory vs `serde_yaml` |
| [`toml`](docs/serialization.md) | [`forge-toml`](crates/forge-toml) | 0 external deps | **2.07x** on 2,048-service inventory vs `toml` |
| [`alloc`](docs/forge-alloc.md) | [`forge-allocator`](crates/forge-allocator) | **0.91 s** | Beats glibc (**1.57x**, -7.2% RSS) & jemalloc (-1.3%, **-19.4% RSS**) on `syn` |
| [`hash`](docs/hash.md) | [`forge-hash`](crates/forge-hash) | **0.78 s** (**6.21x**) | **1.23x** BLAKE3 AVX2 (2.73 GiB/s) vs `blake3`; **1.16x** SHA-256 64 B |
| [`time`](docs/time.md) | [`forge-time`](crates/forge-time) | **0.29 s** (**7.5x-10.7x**) | **1.80x** RFC 3339 parse & **8.46x** buffer format vs `chrono` |
| [`log`](docs/log.md) | [`forge-log`](crates/forge-log) | **0.49 s** (**18.6x-23.7x**) | **5.16x** on 100k JSON Lines vs `tracing` (0 heap allocs) |
| [`regex`](docs/regex.md) | [`forge-regex`](crates/forge-regex) | **0.98 s** (**5.06x**) | **14/14 wins** vs `regex` (up to **1.72x**), O(n) anti-ReDoS, 4.35M parity |

## Built-in tools

| Command | Replaces | What it does |
| :--- | :--- | :--- |
| [`forge docker`](docs/docker.md) | `cargo-chef` | Multi-stage Dockerfiles with cached Forge dependency layers |
| [`forge watch`](docs/cli.md#forge-watch) | `cargo-watch` | Event-driven rebuilds (FSEvents / inotify / ReadDirectoryChangesW) |
| [`forge test --fast`](docs/cli.md#forge-test---fast) | `cargo-nextest` | Parallel per-process test runner with retries, timeouts, JUnit |
| [`forge size`](docs/cli.md#forge-size--forge-bloat) / `bloat` | `cargo-bloat` | ELF, Mach-O, PE, and Wasm size breakdown and baseline diffs |
| [`forge timings`](docs/cli.md#forge-timings) | `--timings` | Per-crate build timeline, store hits, and critical path (HTML) |
| [`forge audit`](docs/cli.md#forge-audit) | `cargo-audit`, `deny` | RustSec advisories, license checks, CycloneDX / SPDX SBOM |
| [`forge unused`](docs/cli.md#forge-unused) / [`outdated`](docs/cli.md#forge-outdated) | `machete`, `outdated` | Unused dependencies and available crates.io upgrades |
| [`forge dist`](docs/cli.md#forge-dist) / [`cross`](docs/cli.md#forge-cross) | `cargo-dist`, `cross` | Reproducible multi-target archives and `SHA256SUMS` |
| [`forge store`](docs/cli.md#forge-store) / [`du`](docs/cli.md#forge-du) / [`doctor`](docs/cli.md#forge-doctor) | `sccache` | Store verification, GC, S3 remote cache, copy-on-write disk usage |

## Documentation

- **Getting started:** [Install (WSL2, Windows, Nix, source)](docs/install.md) · [CLI reference](docs/cli.md) · [Toolchain status & Turbo mode](docs/status.md) · [Docker](docs/docker.md) · [CI](docs/ci.md) · [Cross-compilation](docs/cross-compilation.md) · [Security](docs/security.md)
- **Languages:** [Forge Hub](docs/hub.md) · [C & C++](docs/cli.md#forge-cc-and-forge-c) · [Objective-C & C++](docs/objc.md) · [Zig](docs/zig.md) · [Go](docs/go.md) ([toolchains](docs/go-toolchains.md)) · [Swift](docs/swift.md) · [Blood](docs/blood.md)
- **Forge Std & Allocator:** [Forge Std](crates/forge-std/README.md) · [Forge Allocator](docs/forge-alloc.md) · [JSON](docs/json.md) · [YAML & TOML](docs/serialization.md) · [Hash](docs/hash.md) · [Time](docs/time.md) · [Log](docs/log.md) · [Regex](docs/regex.md)
- **Internals & verification:** [Benchmarks](docs/benchmarks.md) · [Official rustc tests](docs/rustc-tests.md) · [Architecture](docs/architecture.md) · [Engineering notes](docs/engineering-notes.md) · [Scalar `f16`](docs/f16.md) · [x86-64 CPU features](docs/x86-64-cpu-features.md) · [Design rationale](ARCHITECTURE.md)

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option. Report security issues via [SECURITY.md](SECURITY.md).
