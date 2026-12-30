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
  <a href="#forge-std">Forge Std</a> &nbsp;&middot;&nbsp;
  <a href="#built-in-tools">Tools</a> &nbsp;&middot;&nbsp;
  <a href="docs/benchmarks.md">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#documentation">Docs</a>
</p>

**Forge 0.3.0** compiles **Rust, C, C++, Zig, Go, Swift, Blood, Objective-C, and Objective-C++** with a single native backend and shared build cache, with Forge codegen enabled by default across all nine languages and zero manifest changes.

It also ships [**Forge Allocator**](docs/forge-alloc.md) and [**Forge Std**](#forge-std): eight zero-dependency Rust libraries available on crates.io (Rust 1.85+) or pre-warmed inside Forge.

## Install

**macOS (Apple Silicon) & Linux (x86-64 / arm64):**

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
```

**Windows (PowerShell, experimental native MSVC):**

```powershell
irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1 | iex
```

**Upgrade:** `forge self-update`

For WSL2, Foundry `rforge` alias, `mise`/`ubi`, Nix Flakes, or building from source, see [docs/install.md](docs/install.md).

## Quick start

**Rust** (prebuilt plugins for stable `1.101.0`, `1.100.1`, `1.99.1`, and `nightly-2026-11-13`):

```sh
forge build --release                      # Cargo + Forge backend + shared cache
forge build --release --allocator=forge    # opt into Forge Allocator per binary
forge test --fast                          # parallel per-process test runner
forge test --fast --minimal                # silent on success, diagnostics on failure
forge watch                                # instant re-check on file edits
forge std add full                         # optional: pre-warm all 8 Forge Std modules
```

**Other languages** (default Forge codegen, no mode flags):

```sh
forge cc -O2 main.c -o app                 # C / Objective-C (-fobjc-arc)
forge c++ -O2 -std=c++20 main.cpp -o app   # C++ / Objective-C++
forge zig build-exe -OReleaseFast main.zig -lc
forge go build ./...
forge swift build -c release               # or: forge swiftc -O main.swift -o app
forge blood run --release
forge hub build --plan                     # multi-language forge.toml workspace
```

See [docs/status.md](docs/status.md) for `FORGE_TURBO=true`, 20+ Rust cross-compilation targets, and automatic LLVM fallbacks.

## Forge Std

[`forge-std`](crates/forge-std/README.md) bundles eight zero-dependency Rust modules (`Rust 1.85+`) usable with standard Cargo from crates.io or pre-warmed locally via `forge std add`:

```toml
[dependencies]
forge-std = { version = "0.3", features = ["full"] }
```

| Feature | Standalone crate | What it provides |
| :--- | :--- | :--- |
| [`json`](docs/json.md) | [`forge-json`](crates/forge-json) | Typed & streaming JSON with Serde-compatible derives |
| [`yaml`](docs/serialization.md) | [`forge-yaml`](crates/forge-yaml) | YAML 1.2 Core parsing and document streams |
| [`toml`](docs/serialization.md) | [`forge-toml`](crates/forge-toml) | TOML 1.0 tables and configuration files |
| [`alloc`](docs/forge-alloc.md) | [`forge-allocator`](crates/forge-allocator) | Drop-in `#[global_allocator]` (`ForgeAlloc`) |
| [`hash`](docs/hash.md) | [`forge-hash`](crates/forge-hash) | SHA-256, HMAC-SHA256, BLAKE3, `HashMap` / `HashSet` |
| [`time`](docs/time.md) | [`forge-time`](crates/forge-time) | RFC 3339 timestamps, fixed offsets, monotonic timers |
| [`log`](docs/log.md) | [`forge-log`](crates/forge-log) | Filtered text and structured JSON Lines logging |
| [`regex`](docs/regex.md) | [`forge-regex`](crates/forge-regex) | Linear-time UTF-8 search, captures, and replacement |

## Built-in tools

| Command | Replaces | What it does |
| :--- | :--- | :--- |
| [`forge docker`](docs/docker.md) | `cargo-chef` | Multi-stage Dockerfiles with cached Forge dependency layers |
| [`forge watch`](docs/cli.md#forge-watch) | `cargo-watch` | Event-driven rebuilds (FSEvents / inotify / ReadDirectoryChangesW) |
| [`forge test --fast`](docs/cli.md#forge-test---fast) | `cargo-nextest` | Parallel per-process test runner with retries, timeouts, JUnit |
| [`forge size`](docs/cli.md#forge-size--forge-bloat) / `bloat` | `cargo-bloat` | ELF, Mach-O, PE, and Wasm size breakdown and diffs |
| [`forge timings`](docs/cli.md#forge-timings) | `--timings` | Per-crate build timeline, store hits, and critical path |
| [`forge audit`](docs/cli.md#forge-audit) | `cargo-audit`, `deny` | RustSec advisories, license checks, CycloneDX / SPDX SBOM |
| [`forge unused`](docs/cli.md#forge-unused) / [`outdated`](docs/cli.md#forge-outdated) | `machete`, `outdated` | Unused dependencies and available crates.io upgrades |
| [`forge dist`](docs/cli.md#forge-dist) / [`cross`](docs/cli.md#forge-cross) | `cargo-dist`, `cross` | Reproducible multi-target archives and `SHA256SUMS` |
| [`forge store`](docs/cli.md#forge-store) / [`du`](docs/cli.md#forge-du) / [`doctor`](docs/cli.md#forge-doctor) | `sccache` | Store verification, GC, S3 remote cache, disk usage |

## Documentation

- **Getting started:** [Install (WSL2, Windows, Nix, source)](docs/install.md) · [CLI reference](docs/cli.md) · [Toolchain status & Turbo mode](docs/status.md) · [Docker](docs/docker.md) · [CI](docs/ci.md) · [Cross-compilation](docs/cross-compilation.md) · [Security](docs/security.md)
- **Languages:** [Forge Hub](docs/hub.md) · [C & C++](docs/cli.md#forge-cc-and-forge-c) · [Objective-C & C++](docs/objc.md) · [Zig](docs/zig.md) · [Go](docs/go.md) ([toolchains](docs/go-toolchains.md)) · [Swift](docs/swift.md) · [Blood](docs/blood.md)
- **Forge Std & Allocator:** [Forge Std](crates/forge-std/README.md) · [Forge Allocator](docs/forge-alloc.md) · [JSON](docs/json.md) · [YAML & TOML](docs/serialization.md) · [Hash](docs/hash.md) · [Time](docs/time.md) · [Log](docs/log.md) · [Regex](docs/regex.md)
- **Benchmarks & internals:** [Benchmarks](docs/benchmarks.md) · [Official rustc tests](docs/rustc-tests.md) · [Architecture](docs/architecture.md) · [Engineering notes](docs/engineering-notes.md) · [Scalar `f16`](docs/f16.md) · [x86-64 CPU features](docs/x86-64-cpu-features.md) · [Design rationale](ARCHITECTURE.md)

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) at your option. Report security issues via [SECURITY.md](SECURITY.md).
