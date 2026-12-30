# Toolchain Status, Targets, and Turbo Mode

## Rust toolchains and automatic LLVM fallback

Forge ships prebuilt codegen plugins for **stable Rust (`1.101.0`, `1.100.1`, `1.99.1`)** and **nightly (`nightly-2026-11-13`)**, picking the matching plugin automatically for the active toolchain:

- If `rustup`'s default is `stable` and no `rust-toolchain.toml` is present, Forge selects `1.101.0`.
- Projects pinned to `1.100.1`, `1.99.1`, or `nightly-2026-11-13` via `rust-toolchain.toml`, `RUSTUP_TOOLCHAIN`, or `forge +<toolchain>` load the matching plugin automatically.

### `RUSTC_BOOTSTRAP=1` scoping on stable Rust

On stable toolchains (`1.101.0`, `1.100.1`, `1.99.1`), `RUSTC_BOOTSTRAP=1` is scoped strictly to the wrapped `rustc`/`rustdoc` invocations that load `-Zcodegen-backend=...` (plus Cargo's internal read-only `-Zunstable-options` config / `--unit-graph` queries when needed). It is never exposed to the main Cargo build, `build.rs`, user proc-macros, LLVM-fallback crates, or `rustc` probes.

For crates that use `#![feature(...)]`, build with `forge +nightly-2026-11-13` or a `rust-toolchain.toml`.

### Per-crate fallback

Anything Forge cannot compile yet falls back to LLVM one crate at a time, printing one `forge: warning:` line naming the crate and the reason (covering build scripts, proc-macros by default, and a few crates such as `portable-atomic`'s 128-bit atomics). Pass `forge build --llvm` to compile everything with LLVM.

## Non-Rust drivers and shared cache

- **Default `Mode::Forge`**: Rust, C, C++, Zig, Go, Swift, Blood, Objective-C, and Objective-C++ compile through Forge's backend by default on supported builds.
- Use `--forge-explain` to see which compiler produced an object.
- For non-Rust drivers, `--forge-mode=cache` caches native tool outputs in Forge's store and `--forge-mode=off` invokes the native tool directly.
- [Go](go.md) can build a Forge-enabled compiler from local sources on first use and caches Go's own output if setup fails.
- [SwiftPM](swift.md) uses Forge in release builds and keeps ordinary debug builds with Swift.
- The separate experimental [`forge-cc-native`](../crates/forge-cc-native/README.md) frontend lowers LP64 C directly to Forge IR.
- Profile-guided optimization (PGO) is built in: build with `FORGE_PGO_GEN=<dir>`, run the workload, then rebuild with `FORGE_PGO_USE=<dir>`. See [CLI reference: PGO](cli.md#profile-guided-optimization-pgo).

## Supported platforms and targets

- **Native hosts:** macOS (Apple Silicon prebuilt; Intel from source), Linux (arm64 and x86-64 glibc prebuilt), Windows x64 (experimental with `FORGE_EXPERIMENTAL_WINDOWS=1`).
- **20 Rust targets out of the box, plus 2 experimental:** macOS, static `linux-musl` (cross-linked with bundled `rust-lld`), Linux glibc, iOS, tvOS, watchOS, visionOS, Mac Catalyst, Android, `wasm32-unknown-unknown`, `wasm32-wasip1`, `wasm32-wasip1-threads`, and `wasm32-wasip2` (WASI 0.2 components). WebAssembly 2.0 is the baseline, with Wasm 3.0 features (`relaxed-simd`, `tail-call`, `atomics`, `exception-handling`) on request; legacy Wasm 1.0/MVP builds fall back to LLVM. Windows MSVC and GNU require `FORGE_EXPERIMENTAL_WINDOWS=1`. See [Cross-compilation](cross-compilation.md).
- **Shared build cache:** copy-on-write clones on macOS APFS, Linux reflink filesystems, and Windows Dev Drives, plus [S3-compatible remote cache](cli.md#remote-s3-compatible-cache-l2) for teams and CI.

## Turbo mode (`FORGE_TURBO=true`)

Set `FORGE_TURBO=true` (or `1`) to enable Forge's preview speedups with one switch. Any individual flag still overrides `FORGE_TURBO` (for example `FORGE_TURBO=true FORGE_FAST_NOOP=0`):

```sh
FORGE_TURBO=true forge build --release
```

| Flag | Values | What it enables |
| :--- | :--- | :--- |
| `FORGE_FAST_NOOP` | `1` \| `shadow` \| `0` | Direct no-op build seal: skips spawning Cargo when a build/check is provably clean (`shadow` runs Cargo and logs disagreements) |
| `FORGE_CGU_CACHE` | `1` \| `verify` \| `0` | Per-CGU function opt/codegen cache at `O1+`: reuses unchanged function bodies on incremental edits (`verify` checks byte-for-byte parity) |
| `FORGE_LINKER` | `auto` \| `wild` \| `mold` \| `lld` \| `system` | Fast linker selection with automatic fallback (`auto` tries `wild`, then `mold`, then `rust-lld` on Linux GNU; explicit `FORGE_LINKER`, `FORGE_NO_LLD=1`, and `[build] linker` take precedence) |

See [CLI reference: Environment variables](cli.md#environment-variables) for full precedence (`forge doctor` prints the active `turbo` state).
