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
  <a href="#why-forge">Why Forge?</a> &nbsp;&middot;&nbsp;
  <a href="#forge-030-benchmarks">Benchmarks</a> &nbsp;&middot;&nbsp;
  <a href="#documentation">Docs</a>
</p>

**Forge 0.3.0 uses Forge code generation by default for all nine languages** on supported builds. Rust, C, C++, Zig, Go, Swift, Blood, Objective-C and Objective-C++ need no mode flag.

In a Rust workspace, `forge build --release` runs Cargo with Forge as the `rustc` backend. Your manifests and lockfile stay the same. The other drivers work with the language's own toolchain. See [what each driver compiles](docs/cli.md#language-drivers).

[Forge Hub](docs/hub.md) builds projects that combine languages through typed interfaces. It can also build standalone Blood packages. [Forge Std](#forge-std) brings eight Rust modules together in one crate. The libraries also work with stock Cargo on Rust 1.85 and newer.

## Install

Prebuilt for macOS on Apple Silicon and Linux (glibc) on x86-64 and arm64:

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh
```

The script downloads the release archive and `SHA256SUMS.txt`, checks the archive's SHA-256 (it stops on a mismatch), unpacks `forge` and the prebuilt backends (`1.101.0`, `1.100.1` and `1.99.1` stable, plus `nightly-2026-11-13`) into `~/.forge`, installs Rust `1.101.0` with rustup, runs `forge setup`, and prints the `PATH` line to add.

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --version v0.1.0   # a pinned release
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --nightly          # latest nightly from main
```

`FORGE_VERSION` (`v0.1.0`, `latest`, `nightly`), `FORGE_HOME` (default `~/.forge`) and `FORGE_REPO` do the same from the environment. Later:

```sh
forge self-update            # the latest stable release
forge self-update --nightly  # or the nightly channel, or --version v0.1.1
forge self-update --check    # what is installed and what is available
forge --version              # Forge's version, then the version of the cargo it wraps
```

**Using Foundry's `forge` too?** `install.sh` (and `install.ps1`) installs an `rforge` alias alongside `forge` in `~/.forge/bin`, so `rforge build`, `rforge doctor`, and `rforge self-update` work out of the box without PATH conflicts. To avoid placing `forge` in `~/.forge/bin` at all, install under a custom name with `--bin-name` (or `FORGE_BIN_NAME`):

```sh
curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh -s -- --bin-name rforge
```

On Windows PowerShell, pass `-BinName rforge` (or set `$env:FORGE_BIN_NAME = 'rforge'`). Later `rforge self-update` updates the installed binary name in place without creating `forge`.

### Tool managers (mise, ubi, ...)

A tool manager that installs a single binary from the GitHub release (for example `mise use ubi:0xtlt/forge`, or mise's `github:` backend) installs the `forge` CLI alone, without the codegen backend. Run `forge setup` once after installing it:

```sh
forge setup    # downloads this release's backend, checks its signature and SHA-256, installs it in ~/.forge
forge doctor
```

`forge setup` uses a plugin it finds first (next to `forge`, in the release's `backend/` directory, or already in `~/.forge`), and downloads one only when there is none. The download is the release archive `install.sh` uses, for the exact release `forge` was built from. Before installing anything, `forge setup` checks the release's OpenSSH signature of `SHA256SUMS.txt` against [`keys/allowed_signers`](keys/allowed_signers) and the archive's SHA-256, then installs the prebuilt backends into `~/.forge/backend` and Rust `1.101.0` with rustup if it is missing. It leaves the `forge` your tool manager installed in place (`~/.forge/bin` only gets a copy, which need not be on `PATH`). After the tool manager upgrades `forge`, run `forge setup --download` to replace the installed backend with the new release's. `--no-download` (or `FORGE_OFFLINE=1`) turns downloads off, and `--backend PATH` installs a plugin you built. To install `forge` and its backend in one step, use `install.sh` above.

### Windows

**Recommended (WSL2):** install the prebuilt Linux binary inside WSL2 from PowerShell:

```powershell
wsl -e sh -c "curl --proto '=https' --tlsv1.2 -fsSL https://raw.githubusercontent.com/0xtlt/forge/main/install.sh | sh"
```

**Native Windows x64 MSVC (experimental, prebuilt):** with rustup's default `x86_64-pc-windows-msvc` toolchain and the Visual Studio C++ build tools. From PowerShell:

```powershell
irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1 | iex
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/0xtlt/forge/main/install.ps1))) -Version v0.1.10   # or -Nightly for the latest nightly build
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
```

`install.ps1` does what `install.sh` does, with Windows' own `curl.exe` and `tar.exe`: it checks the archive's SHA-256, unpacks `forge.exe` and the prebuilt backends into `%USERPROFILE%\.forge`, installs Rust `1.101.0` with rustup, runs `forge setup`, and prints the `PATH` command. It replaces a `forge.exe` that is running by renaming it aside first. `forge self-update` on Windows is supported starting with the next release after `v0.1.10` (re-run `install.ps1` to upgrade `v0.1.10`), and `-Nightly` requires a nightly with a Windows archive.

**Native Windows x64 MSVC (experimental, from source):** with rustup's default `x86_64-pc-windows-msvc` toolchain and the Visual Studio C++ build tools, nothing else to install. From PowerShell:

```powershell
rustup toolchain install nightly-2026-11-13 --profile minimal --component rustc-dev,rust-src,llvm-tools
git clone https://github.com/0xtlt/forge.git; cd forge
cargo build --release -p rustc_codegen_forge -p forge-tool
.\target\release\forge.exe setup
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
forge doctor
```

Forge unwinds on MSVC with `__CxxFrameHandler3` funclets, as rustc+LLVM do: units built with `panic = "unwind"` (Cargo's default, and every test) go through Forge too. See [Engineering notes -> Windows x64 MSVC](docs/engineering-notes.md#windows-x64-msvc).

**Native Windows x64 GNU (experimental, from source):** requires a MinGW-w64 GNU toolchain (`x86_64-pc-windows-gnu`). From PowerShell:

```powershell
$tc = 'nightly-2026-11-13-x86_64-pc-windows-gnu'
rustup toolchain install $tc --profile minimal --component rustc-dev,rust-src,llvm-tools
git clone https://github.com/0xtlt/forge.git; cd forge
$env:RUSTUP_TOOLCHAIN = $tc
$env:FORGE_EXPERIMENTAL_WINDOWS = '1'
cargo build --release -p rustc_codegen_forge -p forge-tool
.\scripts\windows\package-release.ps1 -Destination .\target\forge-dist
.\target\forge-dist\forge.exe setup
```

Keep `$env:FORGE_EXPERIMENTAL_WINDOWS = '1'` set when invoking `forge` on a Windows host (or cross-compiling to `windows-x64`). See [Engineering notes -> Windows x64 GNU](docs/engineering-notes.md#windows-x64-gnu) for details.

### From source

`rust-toolchain.toml` pins `nightly-2026-11-13` for developing Forge itself. Prebuilt releases also ship plugins for stable Rust `1.101.0`, `1.100.1` and `1.99.1` (build any of them locally with `RUSTC_BOOTSTRAP=1 cargo +<version> build --release -p rustc_codegen_forge --target-dir target-stable` and register it with `forge setup --backend target-stable/release/librustc_codegen_forge.{dylib,so}`).

```sh
git clone https://github.com/0xtlt/forge.git && cd forge
cargo build --release -p rustc_codegen_forge -p forge-tool
target/release/forge setup     # installs the plugin and forge in ~/.forge, and says if PATH needs a change
forge doctor                   # one pass/warn/FAIL line per check, exits 1 if the install is broken
```

### Nix (Flakes)

Run Forge directly with flakes, install it into your profile, or add it as a flake input:

```sh
nix run github:0xtlt/forge -- --forge-version
nix run github:0xtlt/forge -- build --release
nix profile add github:0xtlt/forge       # or `nix profile install` on older Nix versions
```

In another project's `flake.nix`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    forge.url = "github:0xtlt/forge";
  };

  outputs = { nixpkgs, forge, ... }: {
    devShells.x86_64-linux.default =
      let pkgs = import nixpkgs { system = "x86_64-linux"; overlays = [ forge.overlays.default ]; };
      in pkgs.mkShell { packages = [ pkgs.forge ]; };
  };
}
```

`packages.<system>.default` (and `pkgs.forge` from `overlays.default`) bundles `forge`, `librustc_codegen_forge`, and pins the bundled nightly toolchain from `rust-toolchain.toml` via `FORGE_CARGO`/`FORGE_RUSTC`/`FORGE_BACKEND`. Use `forge-unwrapped` if you want to select a custom toolchain or respect a project's `rust-toolchain.toml`.

The flake supports x86-64 Linux, ARM64 Linux, and Apple Silicon macOS. Update a profile installation with `nix profile upgrade forge`, or update the Forge input in your project's flake. The Nix build disables `forge self-update`.

## Quick start

In any Rust project:

```sh
forge build --release          # cargo build, with the Forge backend and the shared store
forge test --fast              # each test in its own process, in parallel
forge watch                    # re-runs `forge check` whenever a source file changes
forge std add                  # optional, adds JSON, YAML and TOML to this Rust package
```

Use `forge run`, `forge clippy`, `forge doc` and other Cargo commands as usual. On eligible executables, `forge build --release --allocator=forge` selects [Forge Alloc](docs/forge-alloc.md) through the compiler.

For other languages, install the corresponding toolchain and run the matching example in your project. The `.m` and `.mm` examples use the macOS SDK.

```sh
forge cc -O2 main.c -o hello-c
forge c++ -O2 -std=c++20 main.cpp -o hello-cpp
forge cc -O2 -fobjc-arc -c view.m -o view.o
forge c++ -O2 -fobjc-arc -c model.mm -o model.o
forge zig build-exe -OReleaseFast main.zig -lc
forge go build ./...
forge swift build -c release                         # Swift package
forge swiftc -O main.swift -o hello-swift
forge blood run --release         # package.blood
forge hub build --plan                               # inspect a forge.toml graph
```

[Go](docs/go.md) can build a compiler from its local sources on first use. If setup fails, Forge reports the reason and caches Go's own output. [SwiftPM](docs/swift.md) uses Forge in release builds and keeps ordinary debug builds with Swift.

Use `--forge-explain` to see which compiler produced an object. For the non-Rust drivers, `--forge-mode=cache` keeps native outputs in the store and `--forge-mode=off` runs the native tool directly. For a mixed project, try [a C program with a Zig library](docs/hub.md#try-a-c-executable-with-a-zig-library).

Profile-guided optimization is built in: build with `FORGE_PGO_GEN=<dir>`, run the program, then build again with `FORGE_PGO_USE=<dir>`. See [Profile-guided optimization](docs/cli.md#profile-guided-optimization-pgo).

### Turbo mode (`FORGE_TURBO=true`)

Set `FORGE_TURBO=true` (or `1`) to opt into Forge's preview speedups with one switch. These features are being hardened to become default-on in a future release, and any individual variable can still override `FORGE_TURBO` (for example, `FORGE_TURBO=true FORGE_FAST_NOOP=0`).

```sh
FORGE_TURBO=true forge build --release
```

| Flag | Values | What it enables |
|---|---|---|
| `FORGE_FAST_NOOP` | `1` \| `shadow` \| `0` | Direct no-op build seal: skips spawning Cargo when a build/check is provably clean (`shadow` runs Cargo and logs any disagreement) |
| `FORGE_CGU_CACHE` | `1` \| `verify` \| `0` | Per-CGU function opt/codegen cache at `O1+`: reuses unchanged function bodies on incremental edits (`verify` checks byte-for-byte parity) |
| `FORGE_LINKER` | `auto` \| `wild` \| `mold` \| `lld` \| `system` | Fast linker selection with automatic fallback (`auto` tries `wild`, then `mold`, then `rust-lld` on Linux GNU; explicit `FORGE_LINKER`, `FORGE_NO_LLD=1`, and `[build] linker` in `config.toml` take precedence over `FORGE_TURBO`) |

See [CLI reference -> Environment variables](docs/cli.md#environment-variables) for full precedence and troubleshooting details (`forge doctor` shows the active `turbo` state).

## Forge Std

[`forge-std`](crates/forge-std/README.md) provides eight modules through one
Cargo dependency. Only first-party Forge crates and Rust are required.
JSON, YAML and TOML are on by default. Choose one line for your package.

```toml
[dependencies]
forge-std = "0.3"
# forge-std = { version = "0.3", features = ["full"] }
# forge-std = { version = "0.3", default-features = false, features = ["json", "regex"] }
```

| Feature | Use | Standalone crate |
| --- | --- | --- |
| [`json`](docs/json.md) | Borrow fields, stream records and encode typed JSON | [`forge-json`](crates/forge-json) |
| [`yaml`](docs/serialization.md) | Read YAML 1.2 Core configuration and document streams | [`forge-yaml`](crates/forge-yaml) |
| [`toml`](docs/serialization.md) | Read and write TOML 1.0 tables | [`forge-toml`](crates/forge-toml) |
| [`alloc`](docs/forge-alloc.md#cargo-on-stable-rust) | Install `ForgeAlloc` with `#[global_allocator]` | [`forge-allocator`](crates/forge-allocator) |
| [`hash`](docs/hash.md) | SHA-256, HMAC-SHA256, BLAKE3, hash maps and sets | [`forge-hash`](crates/forge-hash) |
| [`time`](docs/time.md) | Parse RFC 3339, work with fixed offsets and measure elapsed time | [`forge-time`](crates/forge-time) |
| [`log`](docs/log.md) | Write filtered text and structured JSON Lines | [`forge-log`](crates/forge-log) |
| [`regex`](docs/regex.md) | Search UTF-8, extract named captures and replace text | [`forge-regex`](crates/forge-regex) |

Each feature exposes the matching `forge_std` module. `CompactStr`,
`str::CompactStr`, `Value`, the serialization traits and their derives
are always available. `full` selects all eight modules. Add `alloc-hardened`
for extra allocator checks. The application still chooses its global allocator.

For a local source bundle, run these commands from the Rust package.

```sh
forge std add time log          # add two modules
forge std warm time log         # prepare the dev build
forge std add full              # extend the same dependency to all eight
forge std warm --release full   # prepare the release build
```

Commit `forge-libs/` with the Cargo manifest and lockfile. Other developers
can use stock Cargo. See the [CLI guide](docs/cli.md#optional-standard-libraries)
for feature selection, older bundles and store reuse.

## Why Forge?

- **One compiler core.** Forge lowers Rust MIR, supported Go SSA functions and [LLVM IR](docs/cli.md#llvm-ir-input-experimental) from native frontends to its own SSA representation. Its optimizer and AArch64, x86-64 and WebAssembly backends generate code without linking libLLVM. Available targets and fallback behavior depend on the driver.
- **Native toolchains.** Clang, Zig, Swift and Blood can supply textual LLVM IR to `forge-llvm-ir`. They still handle language rules and linking. The separate, experimental [`forge-cc-native`](crates/forge-cc-native/README.md) frontend lowers LP64 C directly to Forge IR. See the [compilation pipeline](docs/architecture.md#compilation-pipeline).
- **Shared build cache.** Checkouts that need the same crate build can reuse a single copy. Forge uses copy-on-write clones on macOS APFS, Linux filesystems with reflink support and Windows Dev Drives, and copies files elsewhere. Teams and CI can share an [S3-compatible remote cache](docs/cli.md#remote-s3-compatible-cache-l2).
- **Executable size.** On Linux x86-64, the `ripgrep` 15.1.0 release binary was 11.4 MB with Forge and 31.1 MB with Cargo and LLVM. Results vary by program and target.
- **Native hosts.** macOS on Apple Silicon, and on Intel from source (no prebuilt release). Linux on arm64 and x86-64 (glibc). Windows x64 is experimental (`FORGE_EXPERIMENTAL_WINDOWS=1`).
- **20 Rust targets out of the box, plus 2 experimental.** macOS, static `linux-musl` (cross-linked with the bundled `rust-lld`, nothing to install), Linux glibc, iOS, tvOS, watchOS, visionOS, Mac Catalyst, Android, `wasm32-unknown-unknown`, `wasm32-wasip1`, `wasm32-wasip1-threads` (threads and atomics) and `wasm32-wasip2` (WASI 0.2 components). WebAssembly 2.0 is the baseline, with the Wasm 3.0 features `relaxed-simd`, `tail-call`, `atomics` and `exception-handling` (`panic=unwind`) on request; legacy Wasm 1.0/MVP builds fall back to LLVM. Windows MSVC and GNU need `FORGE_EXPERIMENTAL_WINDOWS=1`. See [Cross-compilation](docs/cross-compilation.md).

## Forge 0.3.0 benchmarks

After a one-file edit, **ripgrep 15.1.0 rebuilt in 584 ms** with Forge, down from 2,333 ms with Cargo and LLVM. A cold build took 3.89 s with Forge and 7.27 s with Cargo. Both builds returned the same matches.

The tables show median elapsed time in milliseconds. Each pair reads **native tool / Forge**. Lower is better. These are measurements from the 0.3.0 development and verification runs. Different projects used different machines and build settings.

### Linux x86-64

| Language and project | Native tool | Cold build (ms) | Run (ms) |
|---|---|---:|---:|
| Rust, ripgrep 15.1.0 | Cargo + LLVM | 7267.78 / 3891.81 | 83.74 / 79.83 |
| C, SQLite 3.55.0 | Clang | 8801.83 / 2388.61 | 115.44 / 111.65 |
| C, Zstd 1.6.0 | Clang | 3031.98 / 2803.86 | 120.53 / 118.66 |
| C++, simdjson 5.6.0 | Clang++ | 4407.09 / 1932.08 | 17.67 / 17.04 |
| C++, Ninja 1.13.2 | Clang++ | 43446.73 / 13217.45 | 126.80 / 116.09 |
| Blood, bgrep 0.1.9 | Blood 0.0.26 | 13825.17 / 8973.28 | 301.47 / 261.12 |

Ninja ran on a shared Ryzen 7 2700X. The load changed during the run, so the [median reduction within the five cold build pairs](docs/benchmarks.md#ninja) of **24.06%** is more informative than the ratio of the two medians. The other rows used a Ryzen 7 PRO 8700GE. An unchanged bgrep build took 32.44 ms with Blood and 13.91 ms with Forge.

### macOS arm64

| Language and project | Native tool | Cold build (ms) | Run (ms) |
|---|---|---:|---:|
| Zig, ZLS 0.17.1 | Zig 0.17.1 | 75872.12 / 43428.69 | 63.41 / 62.66 |
| Go, esbuild v0.28.2 | Go 1.27.5 | 3697.80 / 3646.52 | 21.26 / 21.09 |
| Swift, swift-format 6.4.4 | Apple Swift 6.4.4 | 148424.96 / 116216.46 | 321.43 / 315.76 |
| Objective-C, FMDB 2.7.12 | Apple Clang | 643.81 / 569.53 | 243.48 / 240.87 |
| Objective-C++, simdjson 5.6.0 + Foundation | Apple Clang++ | 1563.89 / 1164.51 | 105.36 / 104.20 |

On the Apple M4 Pro, ZLS used Zig's default host tools. With line tables enabled for those tools, the cold build took 77.25 s with Zig and 19.34 s with Forge. The esbuild row uses the longer repeat with a prepared compiler. Cold and unchanged Go builds varied between runs. See the [macOS measurements](docs/benchmarks.md#macos-arm64) for both series and one-file edits.

### Libraries on Linux

- With [Forge Alloc](docs/benchmarks.md#forge-alloc), `syn` 2.0.119 parsed 1.13 MB of Rust in 55.32 ms at 49.19 MiB peak RSS. The same work took 86.83 ms and 52.98 MiB with glibc, and 56.04 ms and 61.05 MiB with jemalloc.
- [Forge Std](docs/benchmarks.md#forge-std) decoded three fields from 137,019 GH Archive events (207 MB) in 55.77 ms, compared with 104.48 ms for `serde_json`. It decoded a 2,048-service inventory in 3.37 ms from YAML and 3.16 ms from TOML.

With stock Cargo on a separate Ryzen 7 2700X, [`forge-allocator`](crates/forge-allocator)
built in 0.912 s. Its engine, selected through `forge_std::alloc`, used 26.3%
less time and 8.0% less peak memory than glibc on a Rust parser workload.

| Standalone library | Cold release build | Measured runtime vs reference |
| --- | ---: | --- |
| [`forge-hash`](docs/hash.md) | 0.782 s | 1.23x BLAKE3 throughput on 64 MiB with AVX2 vs `blake3` |
| [`forge-time`](docs/time.md) | 0.287 s | 1.80x on 1M RFC 3339 parses vs `chrono` |
| [`forge-log`](docs/log.md) | 0.388 s | 5.16x on 100k JSON records without timestamps vs `tracing` with subscriber |
| [`forge-regex`](docs/regex.md) | 0.976 s | 1.72x on a Rust keyword search vs `regex` |

These are medians for the workloads in the [library benchmarks](docs/benchmarks.md#forge-std).
Builds used cached sources and empty target directories. The logging test
measured formatting into a byte counter.

See the [workloads, measurements and checks](docs/benchmarks.md#forge-030) for build options, sample counts and output verification.

## Built-in tools

These commands ship in the `forge` binary. Builds still need the relevant language toolchain.

| Command | What it does | Replaces |
|---|---|---|
| [`forge docker`](docs/docker.md) | Writes a multi-stage Dockerfile with cached dependency layers, compiled by Forge in the image | `cargo-chef` |
| [`forge watch`](docs/cli.md#forge-watch) | Re-runs commands when sources change (FSEvents / inotify / ReadDirectoryChangesW, no polling) | `cargo-watch` |
| [`forge test --fast`](docs/cli.md#forge-test---fast) | Runs each test in its own process, in parallel, with retries, timeouts and JUnit output | `cargo-nextest` |
| [`forge size`](docs/cli.md#forge-size--forge-bloat) / `bloat` | Breaks down sections, functions and crates of ELF, Mach-O, PE and Wasm files, and diffs them against a baseline | `cargo-bloat` |
| [`forge timings`](docs/cli.md#forge-timings) | Shows per-crate build time, store hits, backend phases and the critical path, with an HTML timeline | `cargo build --timings` |
| [`forge audit`](docs/cli.md#forge-audit) | Checks against RustSec advisories, checks licenses, writes a CycloneDX / SPDX SBOM | `cargo-audit`, `cargo-deny` |
| [`forge unused`](docs/cli.md#forge-unused) / [`outdated`](docs/cli.md#forge-outdated) | Finds unused dependencies and newer releases on crates.io | `cargo-machete`, `cargo-outdated` |
| [`forge dist`](docs/cli.md#forge-dist) / [`cross`](docs/cli.md#forge-cross) | Builds reproducible release archives with `SHA256SUMS` for many targets in one command | `cargo-dist`, `cross` |
| [`forge store`](docs/cli.md#forge-store) `verify` / `gc` / `s3 check` | Rehashes and quarantines damaged store entries, prunes old ones, and checks S3 remote cache connectivity | `sccache` |
| [`forge cache doctor`](docs/cli.md#forge-cache-doctor) | Reports workspace incremental storage and previews optional local budgets on Linux and macOS | - |
| [`forge du`](docs/cli.md#forge-du) | Shows how much disk space a `target/` really uses, counting shared clones once | - |
| [`forge doctor`](docs/cli.md#forge-doctor) | Checks the installation and says how to fix each problem | - |

## Documentation

| Guide | Contents |
|---|---|
| [CLI reference](docs/cli.md) | Cargo, language drivers, built-in tools, store, setup and IR commands |
| [Forge Hub](docs/hub.md) | Build a standalone `forge.toml` project, declare interfaces and link modules |
| [C and C++](docs/cli.md#forge-cc-and-forge-c) | Compile and link with `forge cc` and `forge c++`, including Cargo build scripts |
| [Objective-C and Objective-C++](docs/objc.md) | Apple Clang, ARC, blocks, exceptions and frameworks |
| [Zig](docs/zig.md) | Compile objects, executables, libraries and `build.zig` projects |
| [Go](docs/go.md) | Build modules, inspect cache use and [prepare a compiler package](docs/go-toolchains.md) |
| [Swift](docs/swift.md) | SwiftPM packages and direct `swiftc` builds |
| [Blood](docs/blood.md) | Build and run Blood packages and scripts with Forge application objects |
| [Docker](docs/docker.md) | `forge docker init / build / prepare / cook`, BuildKit caches, static `scratch` and `distroless` images |
| [CI](docs/ci.md) | Cold builds vs Cargo, caching the store between runs, GitHub Actions recipes, recommended settings |
| [Cross-compilation](docs/cross-compilation.md) | The supported targets, zero-setup musl, Windows, WebAssembly, Apple and Android, `forge dist` / `forge cross` |
| [Security](docs/security.md) | Store integrity and permissions, backend trust checks, stack protector, `forge audit` |
| [Architecture](docs/architecture.md) | Crate map, the compilation pipeline, whole-program LTO, environment variables |
| [Benchmarks](docs/benchmarks.md) | Real-world build and run times, allocator memory use and decoding performance |
| [Official rustc tests](docs/rustc-tests.md) | Upstream `core`, `alloc`, `std`, and `rust-lang/rust` `tests/ui` pass rates on Linux x86-64 and macOS arm64, and the runner |
| [Engineering notes](docs/engineering-notes.md) | The detailed design and measurement log (unwinding, debug info, Linux, Windows, store internals) |
| [Scalar `f16`](docs/f16.md) | Half-precision support and how to validate it |
| [x86-64 CPU features](docs/x86-64-cpu-features.md) | Which CPU features run-time detection reports under Forge, which stay masked and why, and `FORGE_X86_EXPOSE` |
| [Forge Alloc](docs/forge-alloc.md) | Opt into the allocator for Rust and Hub builds or use its C and Zig interfaces |
| [Forge Std](crates/forge-std/README.md) | Select individual modules or all eight through `full` |
| [Serialization](docs/serialization.md) | Use one Rust schema for JSON, YAML and TOML |
| [Hash](docs/hash.md) | Hash data, verify tags and store trusted keys |
| [Time](docs/time.md) and [Log](docs/log.md) | Work with RFC 3339 and emit structured logs |
| [Regex](docs/regex.md) | Search, capture and replace UTF-8 text |
| [JSON](docs/json.md) | Read and write JSON from Rust and use the C ABI |

Per-crate notes: [`forge-opt`](crates/forge-opt/README.md) (optimizer passes) and [`forge-aarch64`](crates/forge-aarch64/README.md) (AArch64 backend). Design rationale: [ARCHITECTURE.md](ARCHITECTURE.md).

## Status

Forge ships prebuilt backends for **stable Rust (`1.101.0`, `1.100.1` and `1.99.1`)** and **nightly (`nightly-2026-11-13`)** and picks the matching plugin automatically for the active toolchain (selecting `1.101.0` when `rustup`'s default is `stable` and there is no `rust-toolchain.toml`; projects pinned to `1.100.1`, `1.99.1` or `nightly-2026-11-13` via `rust-toolchain.toml`, `RUSTUP_TOOLCHAIN`, or `forge +<toolchain>` automatically load their matching plugin). On stable toolchains (`1.101.0`, `1.100.1`, `1.99.1`), `RUSTC_BOOTSTRAP=1` is scoped strictly to the wrapped `rustc`/`rustdoc` invocations that load `-Zcodegen-backend=...` (plus Cargo's internal read-only `-Zunstable-options` config/`--unit-graph` queries when needed). It is never exposed to the main Cargo build, `build.rs`, user proc-macros, LLVM-fallback crates, or `rustc` probes. Stable builds are for stable Rust code: because `RUSTC_BOOTSTRAP=1` is set on Forge-compiled crates (and not on build scripts or LLVM-fallback crates), use `forge +nightly-2026-11-13` or a `rust-toolchain.toml` for crates that use `#![feature(...)]`. Anything Forge cannot compile yet falls back to LLVM, one crate at a time, with one `forge: warning:` line naming the crate and the reason. That fallback covers build scripts, proc-macros by default, and a few crates such as `portable-atomic`'s 128-bit atomics. `forge build --llvm` compiles everything with LLVM.

To develop Forge itself, use the [mise](https://mise.jdx.dev/) tasks (`mise run dev`, `mise run test`, `mise run build` and `mise run clean`), or enter the Nix development shell with `nix develop`. Run the Nix test suite with `nix flake check`.

When bumping the nightly in `rust-toolchain.toml`, run `nix flake check --all-systems --no-build` to verify the pinned inputs can resolve the new toolchain. If the nightly is missing, run `nix flake update rust-overlay`, commit the updated `flake.lock` with the toolchain bump, and repeat the evaluation. Run `nix flake check` on a supported host to build and test the new pin.

## License

Licensed under either of [Apache License, Version 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your option. Report security issues as described in [SECURITY.md](SECURITY.md).
