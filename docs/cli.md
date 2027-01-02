# CLI reference

For Rust, type `forge` wherever you would type `cargo`. Forge runs Cargo
with the same workspaces, packages, features, profiles, build scripts,
proc-macros and lockfiles. `forge --help` lists the commands. Use
`forge help COMMAND` for the options of a language driver.

[Forge Hub](hub.md) builds standalone graphs with C, C++, Rust, Zig, Go,
Swift, Objective-C, Objective-C++ and Blood, plus JavaScript, TypeScript
and PHP clients. A local `forge.toml` with
`[hub]` opts into Hub commands.

- [Cargo commands](#cargo-commands) / [Forge flags](#forge-flags) / [Power and CPU use](#power-and-cpu-use) / [Toolchain selection](#toolchain-selection) / [Offline and no-`rustup` environments](#offline-and-no-rustup-environments)
- [Language drivers](#language-drivers) / [`cc` and `c++`](#forge-cc-and-forge-c) / [`zig`](#forge-zig) / [`go`](#forge-go) / [`swift` and `swiftc`](#forge-swift-and-forge-swiftc) / [`blood`](#forge-blood)
- [`hub`](#forge-hub) / [`std` (Forge Std)](#optional-standard-libraries) / [Forge Alloc](#forge-alloc)
- Built-in tools: [`watch`](#forge-watch) / [`test --fast`](#forge-test---fast) / [`size`](#forge-size--forge-bloat) / [`timings`](#forge-timings) / [`audit`](#forge-audit) / [`unused`](#forge-unused) / [`outdated`](#forge-outdated) / [`dist`](#forge-dist) / [`cross`](#forge-cross) / [`docker`](docker.md)
- Store and setup: [`store`](#forge-store) / [`worktree seed`](#forge-worktree-seed) / [`du`](#forge-du) / [`install`](#forge-install) / [`setup`](#forge-setup) / [`doctor`](#forge-doctor) / [`self-update`](#forge-self-update)
- [IR tools](#ir-tools): `compile`, `disasm`, `opt`, `bench`, `gen`
- [Environment variables](#environment-variables)

## Cargo commands

| Cargo command | What `forge` adds |
|---|---|
| `build`, `run`, `rustc`, `install` | Forge backend, shared store, parallel frontend (`-Zthreads`) |
| `test`, `bench` | Forge backend (`panic=unwind`, so harnesses catch panics), store, parallel frontend |
| `check`, `clippy` | Store and parallel frontend (no machine code is generated) |
| `doc`, `rustdoc`, `fix`, `package`, `publish` | Store and parallel frontend (rustdoc's own work is not cached) |
| third-party `cargo-*` subcommands (e.g. `forge nextest`, `forge expand`, `forge sqlx prepare`) | Launched directly with `CARGO` pointed at `forge` so nested Cargo builds use Forge, also after global Cargo flags (`forge --offline nextest run`), which Cargo checks and does not pass on (Cargo built-ins and `[alias]` entries take precedence, and plugins that override `RUSTC` / `RUSTC_WRAPPER` / `RUSTDOC` pass through to plain `cargo`) |
| everything else: `clean`, `fmt`, `metadata`, `tree`, `add`, `update`, `new`, `vendor`, plain aliases | Passed to `cargo` unchanged |

Every flag goes to Cargo as given. `forge +toolchain build` works the same way as Cargo's `+toolchain`.

The version flags are the exception: `forge --version` (or `-V`) prints Forge's version first, then the version of the cargo it wraps (`forge +nightly --version` asks that toolchain's cargo), and leaves the second line out when that cargo does not run. `forge -vV` (`--version --verbose`) prints both in full. `forge --forge-version` prints Forge's lines alone.

A release profile's executables are built in **whole-program mode** (Forge's own LTO) by default. See [Architecture -> Whole-program LTO](architecture.md#whole-program-lto).

## Optional standard libraries

[Forge Std](../crates/forge-std/README.md) is a single Rust dependency with
eight modules. Use stock Cargo on Rust 1.85 or newer, or install the bundled
sources in a package with `forge std add`. The two commands take the same
module names.

```sh
forge std add [json|yaml|toml|alloc|alloc-hardened|hash|time|log|regex|full]...
forge std warm [--release] [json|yaml|toml|alloc|alloc-hardened|hash|time|log|regex|full]...
```

| Selection | Result in a new package |
| --- | --- |
| No arguments | [JSON, YAML and TOML](serialization.md), the three defaults |
| `json`, `yaml` or `toml` | One format, with the shared traits and derives |
| `alloc` or `alloc-hardened` | [`forge_std::alloc::ForgeAlloc`](forge-alloc.md#cargo-on-stable-rust) with standard or extra checks |
| `hash` | [Digest, authentication and table APIs](hash.md) |
| `time` | [UTC timestamps, civil dates and fixed offsets](time.md) |
| `log` | [Text or JSON Lines with timestamps](log.md). Add `time` to access `forge_std::time` too |
| `regex` | [UTF-8 search, captures and replacements](regex.md) |
| `full` | All eight modules. Use `full alloc-hardened` for the hardened profile |

### Select and prebuild modules

```sh
forge std add json regex
forge std warm json regex
forge build
forge std add time log
forge std warm --release json regex time log
forge build --release
```

`add` extends the existing selection, preserving enabled defaults and
explicit features. To prebuild everything, run `forge std warm --release full`
and select it with `forge std add full`. Warming builds a temporary application
in the local store and leaves your project unchanged. Match the module list,
compiler, target, flags and profile of the intended build. Your application
still compiles its own code and links its own binary.

### Bundles and upgrades

`add` writes `forge-libs/` beside the package manifest and invokes
`cargo add --offline` with a relative path. Commit the directory, manifest
and lockfile. A teammate can then use `cargo build --locked`. The bundle
includes source for optional dependencies because Cargo resolves their
paths even when they are disabled.

Before treating a module as enabled, Forge checks the installed
`forge-libs/forge-std/Cargo.toml`, feature relationships and crate paths.
For a recognized older bundle it stages the current manifest, `src/lib.rs`
and missing crates together, retaining local files and module choices.
If either generated file has been edited and the bundle needs an upgrade,
Forge stops before replacing the bundle. Back up your edits, restore the
original pair from version control, retry and reapply your changes.
A conflicting dependency or unrelated `forge-libs/` also stops installation.

If Cargo fails, the diagnostic prints the same command with the selected
toolchain, offline flag, default-feature choice and explicit features.
Resolve the Cargo error and run that command from the package directory.
With a registry dependency, edit its feature list directly. For standalone
allocation with Cargo, use [`forge-allocator`](../crates/forge-allocator).

## Forge Alloc

`forge build --release --allocator=forge` selects [Forge Alloc](forge-alloc.md)
for eligible Rust executables. Use `--allocator=forge-hardened` for extra
checks or `--allocator=system` for the default. `FORGE_ALLOCATOR` selects
the policy through the environment. See [Hub allocator selection](hub.md#allocator-selection)
for mixed builds.

With ordinary Cargo, install [Forge Alloc](forge-alloc.md#cargo-on-stable-rust)
using `#[global_allocator]` and either `forge_allocator::ForgeAlloc` or
`forge_std::alloc::ForgeAlloc`. Enabling a feature alone leaves the allocator
unchanged. Remove any explicit global allocator before using
`--allocator=forge` or `--allocator=forge-hardened` for compiler selection.

## Forge flags

These flags are taken out of the command line before Cargo sees it.

| Flag | Effect |
|---|---|
| `--llvm` | Compile with LLVM instead of the Forge backend (the store and parallel frontend stay on) |
| `--no-store` | Do not read or write the shared store |
| `--explain-misses` | Record what went into the key of every unit the build stores or reuses, and end the build with why units were compiled instead of taken from the store. Off by default: without it, a build hashes no key twice and writes no key record. Same as `FORGE_EXPLAIN_MISSES=1`. See [Why units miss the store](#why-units-miss-the-store) |
| `--unwind` | Compile units without `panic=abort` with Forge as well. This is already the default unless the profile sets `panic = "abort"` (wasm32 units that unwind use LLVM unless [`exception-handling`](cross-compilation.md#unwinding) is on). On `x86_64-pc-windows-msvc`, these units use Forge's `__CxxFrameHandler3` funclets |
| `--no-host-macros` | Compile proc-macros and the host libraries they link with LLVM. By default, on macOS and Linux glibc hosts (Arm64, x64), Forge compiles them too (build scripts stay on LLVM), and a proc-macro compiled by Forge that rustc cannot load, or that crashes rustc, goes back to LLVM by itself (see below). Same as `FORGE_HOST_MACROS=0` |
| `--host-macros` | Compile proc-macros and host libraries with Forge: the default where it is supported, so only needed to override `FORGE_HOST_MACROS=0`. The last of `--host-macros` and `--no-host-macros` wins, and either wins over `FORGE_HOST_MACROS`. Either way, an up-to-date proc-macro that plain `cargo` compiled in the same target directory (rust-analyzer's `cargo check`) is kept as it is, so `cargo check` and `forge build` never compile it again in turn |
| `--no-llvm-fallback` | Fail instead of falling back to LLVM for target code, proc-macros, or host libraries (see below). Same as `FORGE_NO_LLVM_FALLBACK=1`. For CI and release gates |
| `--power auto\|eco\|max` | How much of the machine a build uses. Same as `FORGE_POWER`, and the flag wins |

### When LLVM is used instead

`forge` prints a one-line reason whenever it uses LLVM. The cases are:

- `--llvm` was passed, the target is not supported, or the plugin is missing or was built for another rustc. An installation problem is reported as `forge: warning:` and points to `forge doctor`.
- Per crate: build scripts (these run inside the compiler), proc-macros and the host libraries they link with `--no-host-macros` or on hosts other than macOS and Linux glibc, and any crate the backend cannot compile yet. The first attempt fails, `forge` records it in the store and retries that crate with LLVM. Later builds go straight to LLVM. Each such crate gets one `forge: warning:` line per build.
- A proc-macro compiled by Forge that rustc cannot load, or that crashes rustc twice before macro expansion is over: it goes back to LLVM with the host libraries Forge compiled for it, cargo runs again, and later builds say so in one `forge: warning:` line. If the crate that loaded it fails the same way with LLVM's proc-macros, Forge was not to blame: nothing is remembered, and rustc's error is the build's. A proc-macro's own panic or error is never a reason to go back.
- `wasm32` units with `-Cpanic=unwind` and without the [`exception-handling`](cross-compilation.md#unwinding) target feature, and doc tests when `rustdocflags` are set in a cargo config.
- `wasm32` units whose flags ask for WebAssembly 1.0 (`-C target-cpu=mvp`, `lime1` or an unknown name, or a [WebAssembly 2.0 feature](cross-compilation.md#webassembly-20-only) turned off). LLVM follows those flags, and this case prints no line.

With `--no-llvm-fallback`, every case above except build scripts and proc-macros is a `forge: error:` instead, and the build fails (exit 101) before cargo runs, or, for a crate, when the backend fails on it. Default `wasm32` builds already use `panic = "abort"` in `rustc` and stay on Forge; a wasm32 crate that unwinds (`-C panic=unwind`) without `exception-handling` fails before cargo runs when detected in rustflags, or when cargo compiles it before rustc runs. So does a wasm32 crate whose flags ask for WebAssembly 1.0 (`-C target-cpu=mvp`, `lime1` or an unknown name, or a [WebAssembly 2.0 feature](cross-compilation.md#webassembly-20-only) turned off), which Forge does not generate. So does target code whose flags (RUSTFLAGS, a profile's `codegen-backend`) select another backend with `-Zcodegen-backend`, and doc tests whose rustdocflags do. Doc tests count only when they run (not for `bench`, `--no-run`, or a selection of targets without `--doc`). Crates an earlier build gave to LLVM (including proc-macros and host libraries) are compiled with Forge again, and a crate the backend cannot compile or a proc-macro that fails to link, load, or expand fails the build without being recorded. Build scripts still use LLVM, and so do proc-macros with `--no-host-macros`: they run inside the compiler, not in the program. Without `--no-llvm-fallback`, a persisted `llvm-only` choice for a proc-macro or host library is reported on every build, including when Cargo considers the artifact up to date. The standard library is not checked: the prebuilt one is LLVM's, and with `FORGE_BUILD_STD=1` (`-Zbuild-std`) `compiler_builtins` on `wasm32` and `proc_macro` on targets other than AArch64 and x86-64 Linux stay on LLVM without an error.

## Power and CPU use

`--power <mode>` or `FORGE_POWER=<mode>`:

| Mode | Cargo `-j` | `-Zthreads` | macOS QoS |
|---|---|---|---|
| `auto` (default), on AC power (`build`/`test`, desktop or WSL) | cores - min(4, cores / 4) (all cores if <= 4) | 2 (1 for units LLVM compiles) | default |
| `auto` (default), on AC power (`check`/`clippy`/`doc`, desktop or WSL) | every core | min(4, cores) (1 for units LLVM compiles) | default |
| `auto` on battery, or `eco` | half the performance cores, at least 1 | 1 | utility |
| `max`, or `auto` in CI (`CI=true`, `GITHUB_ACTIONS`, ...) / headless Linux (incl. containers) on AC | every core | 4 | default |

Headless Linux means Linux (including containers) without `DISPLAY` or `WAYLAND_DISPLAY`, outside WSL (`WSL_DISTRO_NAME` / `WSL_INTEROP`), while on AC power. In laptop-hosted containers (such as Docker Desktop or headless devcontainers) where the host desktop and battery are hidden from the VM, pass `FORGE_POWER=eco` (or `--power eco`) to stay quiet.

Forge takes the first job limit set by `-j` / `--jobs`, `FORGE_JOBS`, `CARGO_BUILD_JOBS`, or `build.jobs`, in that order. The effective core count is the smaller of this job count and the available cores. For multi-source commands, `forge cc` and `forge c++` use at most one worker per available core. A positive `FORGE_JOBS` caps their worker count.

Forge caps the automatic frontend thread counts in the table at the job limit, including any lower numeric limit from an inherited jobserver. For example, `--power max -j2` uses at most two frontend threads per crate. With `-j1`, Forge omits `-Zthreads`. A unit's own `-Zthreads` or `--jobs-frontend` flag takes precedence.

The effective `-Zthreads` flag is part of the store key (K1) because changing it can change output bytes. Different job limits can therefore cause a cache miss on a clean target directory. Cargo can still reuse a fresh local artifact. To share keys across machines with different job limits, set the same `FORGE_THREADS=<n>` on each machine. This overrides both the job cap and the small-crate policy, so choose a value that fits the smallest job budget.

Build scripts and crates with less than 150 kB of Rust source normally get one frontend thread. Standalone targets in `examples/`, `tests/`, `benches/`, and `src/bin/` count only their own sources and shared helpers. Large primary packages and optimized final binaries can use parallel frontend threads. A primary executable with less than 4 KiB of estimated source uses one frontend thread even in release builds. Each derive attribute adds 4 KiB to this estimate.

- With up to four effective cores and at least 40 packages in `Cargo.lock`, Forge uses one frontend thread for transitive dependencies, proc-macros, tests and standalone targets.
- On Apple silicon Macs with two to four effective cores, the release profile also limits frontend work in smaller builds with at least three locked packages per effective core. Non-primary libraries and proc-macros get one frontend thread if they have no external crate dependencies or compile at optimization level 0 or 1. Large optimized libraries with dependencies can still use parallel threads.

`FORGE_THREADS=<n>` sets `-Zthreads` for every unit, small crates included. Use `1` to turn the parallel frontend off. On a stable toolchain, only units compiled by the Forge backend get `-Zthreads`. They already run with `RUSTC_BOOTSTRAP=1` (see [Toolchain selection](#toolchain-selection)). Units LLVM compiles and the metadata-only units of `check` keep one thread. Before the first build with a stable `rustc`, Forge checks whether it compiles an empty library with `-Zthreads=2` and no stderr output. Forge caches the result in `$FORGE_HOME/cache` and uses one thread if the probe fails.

All `forge` builds on one machine share a CPU budget. Each rustc holds a slot in `$FORGE_HOME/scheduler/slots`. `FORGE_SCHEDULER=0` turns the shared budget off. `FORGE_VERBOSE=1` prints what was chosen.

## Toolchain selection

Each backend plugin links against a specific `rustc` build. Prebuilt releases ship plugins for **stable `1.101.0`**, **stable `1.100.1`**, **stable `1.99.1`**, and **`nightly-2026-11-13`** under `~/.forge/backend/`. `forge setup` records each plugin's toolchain in a `.rustc-version` marker beside it. Commands that compile use the first of:

1. `FORGE_CARGO` / `FORGE_RUSTC`
2. `forge +toolchain ...`
3. `RUSTUP_TOOLCHAIN`, when it names a nightly or matches an installed plugin
4. The project's `rust-toolchain.toml` / `rust-toolchain`, when an installed plugin matches it
5. `rustup`'s default toolchain, when an installed plugin matches it
6. A plugin's recorded toolchain, if it is installed (so `rustup update` does not break the plugin)
7. `nightly`, or an installed toolchain a plugin links against
8. Whatever rustup picks in the current directory
9. Pre-installed `rustc` and `cargo` from `RUSTC` / `CARGO` / `PATH` (when `rustup` is not installed)

When `rustup`'s default toolchain is `stable` (`1.101.0`) and there is no `rust-toolchain.toml`, `forge` selects `1.101.0` and its stable plugin. Projects pinned to `1.100.1` or `1.99.1` (via `rust-toolchain.toml`, `RUSTUP_TOOLCHAIN=1.99.1`, `forge +1.99.1`, or a pre-installed `rustc 1.99.1` on `PATH`) automatically load the corresponding bundled plugin with no LLVM fallback. Projects that rely on nightly `#![feature(...)]` without a `rust-toolchain.toml` can run `forge +nightly-2026-11-13 ...` or add a `rust-toolchain.toml`.

When the selected toolchain is stable (`1.101.0`, `1.100.1` or `1.99.1`), `forge` sets `RUSTC_BOOTSTRAP=1` only on the wrapped `rustc`/`rustdoc` invocations that pass `-Zcodegen-backend=...` (and, when Cargo must resolve `--config`/includes or a complex unit graph, on Cargo's internal read-only `-Zunstable-options` config/`--unit-graph` queries, and on the one-time `-Zthreads=2` probe of an empty library described in [Power and CPU use](#power-and-cpu-use)), never on the main Cargo build, `build.rs`, user proc-macros, LLVM-fallback crates, or `rustc --print`/`-vV` probes. Stable builds are intended for stable Rust code: because `RUSTC_BOOTSTRAP=1` allows `#![feature(...)]` on Forge-compiled units while build scripts and LLVM-fallback crates still reject `#![feature(...)]` (`E0554`), use `forge +nightly-2026-11-13` (or `rust-toolchain.toml`) for nightly crates. When the selected toolchain is `nightly-2026-11-13`, `forge` selects the nightly plugin without setting `RUSTC_BOOTSTRAP`. If you explicitly set `RUSTC_BOOTSTRAP=-1`, `forge` disables `-Zcodegen-backend` and `-Zthreads` and falls back cleanly to LLVM.

Install cross-compilation targets into the toolchain you build with, e.g. `rustup target add --toolchain 1.101.0 <triple>`, `rustup target add --toolchain 1.99.1 <triple>`, or `rustup target add --toolchain nightly-2026-11-13 <triple>`.

### Pinning the toolchain

A plugin matches an exact `rustc` build, not a version range, so a new Rust release has no Forge plugin until a Forge release ships one: the plugins are the ones listed above, and `forge --version` prints the stable versions a binary was released with. Forge installs plugins from its releases; nothing builds one for a new toolchain by itself.

When the toolchain `rustup` or the project asks for has no matching plugin, Forge does not load it anyway: `RUSTUP_TOOLCHAIN` is ignored unless it names a nightly or a plugin's rustc, and a project or default toolchain is used only when a plugin matches it. Selection then falls through the list above, where a plugin's recorded toolchain (which can be older than `rustup default`) comes before `nightly` or rustup's choice. `forge +toolchain` and `FORGE_CARGO` / `FORGE_RUSTC` are used as given. If no plugin can be loaded, the build is LLVM's and prints the reason. Pass `--no-llvm-fallback` (or set `FORGE_NO_LLVM_FALLBACK=1`) in CI to fail instead of silently falling back to LLVM.

Pin the toolchain when the Rust version matters (CI, release binaries) instead of following a floating `stable`:

- a `rust-toolchain.toml` with `channel = "1.101.0"` (or `1.100.1`, `1.99.1`, or `nightly-2026-11-13`) is read by `rustup` and by Forge; this repository pins the nightly Forge is developed with that way;
- `RUSTUP_TOOLCHAIN=1.101.0` (when a plugin matches it) or `forge +1.101.0 build` selects one for a single command;
- `dtolnay/rust-toolchain@stable` and every other floating `stable` follow rustup's current stable, which can be newer than the installed plugins.

`forge doctor` reports the toolchain a build here would use, whether the plugin matches it, and whether the project's `rust-toolchain.toml` asks for another one.

## Offline and no-`rustup` environments

Forge runs 100% offline on pre-installed `rustc` + `cargo` toolchains without `rustup` (for example, in air-gapped CI or cloud build containers):

- **No `rustup` required:** When `rustup` is absent, `forge build`, `forge test`, `forge setup`, and `forge doctor` resolve `rustc` and `cargo` directly from `FORGE_CARGO` / `FORGE_RUSTC`, `RUSTC` / `CARGO`, or `PATH`, and match the backend plugin against `rustc -vV` and `librustc_driver-<hash>` without invoking `rustup`.
- **Direct plugin selection:** Unpack a verified release archive into a root- or user-owned directory (for example `/opt/forge`), and either set `FORGE_HOME=/opt/forge`, point `FORGE_BACKEND` at `/opt/forge/backend` (or a specific plugin file such as `/opt/forge/backend/librustc_codegen_forge.so` or `/opt/forge/backend/<toolchain>/librustc_codegen_forge.so`), or put `/opt/forge/bin` on `PATH` (Forge discovers the sibling `../backend/` directory automatically when `FORGE_HOME` is unset).
- **Zero network access (`FORGE_OFFLINE=1`):** Setting `FORGE_OFFLINE=1` refuses `forge self-update` before spawning `curl` or `rustup`, disables network fetches in `forge audit` and `forge outdated`, and sets `CARGO_NET_OFFLINE=true` for Cargo invocations unless already set.

```sh
# Example: offline build in a container with pre-installed rustc 1.101.0, 1.100.1 or 1.99.1 (no rustup)
export PATH="/opt/forge/bin:/opt/rust/bin:$PATH"
export FORGE_HOME=/opt/forge
export FORGE_OFFLINE=1

forge build --offline --locked
forge test --offline --locked
```

For release signature and checksum verification before provisioning build images, see [`SECURITY.md`](../SECURITY.md#release-signing-and-verification).

---

## `forge watch`

Re-runs `forge check`, or each `-x` command in order, whenever a file in the workspace changes. On macOS it waits on FSEvents, on Linux on inotify and on Windows on `ReadDirectoryChangesW`, so it uses no CPU while idle. Other systems scan on a timer.

```sh
forge watch                          # forge check on every change
forge watch -x check -x test         # stops at the first command that fails
forge watch -x "run -- --port 1" -c  # clear the screen before each run
forge watch -- test -p app -- --nocapture
```

| Option | Meaning |
|---|---|
| `-x, --exec <CMD>` | Forge command to run (default: `check`). Repeat to chain commands |
| `-s, --shell <CMD>` | Shell command to run, in order with the `-x` ones |
| `-w, --watch <PATH>` | File or directory to watch (default: the workspace) |
| `-i, --ignore <GLOB>` | Ignore paths, using `.gitignore` syntax: `"*.snap"`, `docs`, `gen/**` |
| `--debounce-ms <N>` | Run once nothing has changed for N ms (default `150`) |
| `-c, --clear` | Clear the screen before each run |
| `--postpone` | Wait for the first change before running |
| `--once` | Stop after the first complete run and exit with its code |
| `--poll` | Scan on a timer instead of FSEvents / inotify / `ReadDirectoryChangesW` |
| `--no-vcs-ignores` | Do not read `.gitignore` files |
| `-- <forge args>` | One more command, passed as is |

Always ignored: target directories (anything with a `CACHEDIR.TAG`), `.git`, `.hg`, `.svn`, `.jj`, `.forge`, `node_modules`, and editors' temporary files. An edit during a run stops it (SIGTERM to the process group) and starts again.

## Experimental flags

Forge uses `FORGE_EXPERIMENTAL_<FEATURE>` environment variables for experimental features. They are **off by default** and may change or be removed. Set the variable to `1` to opt in for a command. Unset it or set it to `0` to opt out.

### Relinking dev builds

`FORGE_EXPERIMENTAL_RELINK=1 forge build` can avoid recompiling workspace dependents after an edit they can't observe: a comment, an ordinary function body, or a private function, type, trait, constant or import. The first build records local state. On later builds Cargo still reports the dirty units as `Compiling`; `FORGE_VERBOSE=1` shows `relink: reused` for skipped libraries and `relink: linked` for replayed executable links. It works only with the exact rustc Forge was checked against, the one in `rust-toolchain.toml`; any other compiles as without the option. Look for `relink: compiled` to see why a crate was compiled, for example `no previous state`, `interface changed: leaf: items` or an ineligible configuration.

How much counts as observed depends on Cargo incremental:

- **Off** (`CARGO_INCREMENTAL=0` or `incremental = false`): Forge compares **per item**. It records which items, names, methods and trait impls of each library a crate used. So a new public function, or a changed type that only one crate uses, usually doesn't rebuild the others. Forge updates references in saved metadata if rustc renumbered the items. In a crate with over 16,000 definitions, one of those numbers can come to need another byte. Then the libraries that stored it compile again.
- **On**: Forge compares the **whole interface** of the library. Any change to it rebuilds every dependent; `relink: retained` marks a library whose interface didn't change.

To check the decision, run `FORGE_EXPERIMENTAL_RELINK=verify forge build` before and after an edit. Forge recompiles would-be hits against fresh metadata. It fails on a mismatch in object contents (not archive member names), metadata, link command, dep-info or diagnostics. Per item, a library that would be reused must come out with the same metadata after updating the item numbers and hashes of its dependencies, and the same record of its items. With Cargo incremental on, the metadata check covers everything a dependent can observe; it leaves out the fresh crate hashes, private items and the positions of definitions without exported code. If the edit made a library share more generic instances, fresh dependents link to the new instances instead of keeping their own copies. Forge can't compare those, and reports them as `relink: unverified` instead of failing. It checks the executable's link inputs, not the final binary byte for byte. With Cargo incremental on, it can also report an object that rustc itself had left stale: rustc's cache doesn't notice code that moves by a multiple of 256 columns on its line.

This is for native Forge dev/test units on macOS and Linux with the pinned nightly and Cargo's per-unit output directories. Binaries, tests and incremental libraries must be at opt-level 0; libraries compared per item can have any. It does not apply to release, LTO, embedded bitcode, docs, LLVM units or `FORGE_DEV_DYLIB`. For `check` and Clippy, see below. Missing state, uncertain metadata and changes to externally compiled bodies (including generics and `#[inline]`) mean normal compilation.

A private item still counts when something public leads to it. These edits rebuild dependents, or per item those that use what changed:

- a new, removed or changed public item. Per item, a new one only matters to crates that could now mean it: those that mention its name or re-export the module with a glob, and for a trait also those that import the module with a glob;
- a private type used in a public type, signature or `impl Trait`, or its `Drop`;
- a private constant, `#[inline]` or generic function, or the signature of any private function, used by generic or inlinable code;
- an impl of a public trait for a public type, even one which names a private type such as `impl From<Private> for Public`;
- a `#[no_mangle]`, `#[used]` or other externally visible symbol (always every dependent);
- any item of a crate that defines a macros 2.0 `macro`, because its expansions can name private items;
- removing the last use of a generic instance that the library shares with dependents;
- moving the body of a generic, `#[inline]` or `async` function to another line, for dependents that compile it, because panic messages hold the line. Per item this rebuilds nothing if the library is at opt-level 0, has no debug info and isn't built with LLVM: then the library itself keeps the locations. `file!()`, `line!()` and `column!()` in such a function are still a change of its body.

A workspace library that is built with LLVM, or optimized with Cargo incremental on (for example by `[profile.dev.package.<name>] opt-level = 3`), compiles again after an edit below it. If its metadata comes out the same, the crates above it can still be reused.

`forge check` and `forge clippy` reuse the checks of workspace libraries in the same way, but only per item, so with Cargo incremental off. A dependent's check never looks at the body of an ordinary generic or `#[inline]` function, so changing one doesn't repeat it. A crate that Clippy lints always runs, because lints can look at more than Forge records. Name the crates to lint and add `--no-deps` (`forge clippy -p one -p two -- --no-deps`): those in between are then only checked, or reused. Binaries and tests are always checked. With Cargo incremental on, checks run as if the variable weren't set.

Build scripts, proc macros and libraries that bundle native archives still compile normally. A crate that **expanded** a known impure or manifest-reading proc macro must run rustc again, even if the macro emitted nothing. So must a crate whose expansion record is missing or inconclusive. Its library interface can still be retained after that compile. Merely depending on a library that exposes such a macro doesn't prevent reuse or relinking.

Two such macro crates are supported, as published on crates.io, because Forge knows which files they look for:

- **askama 0.15**, with the default configuration. Any change below `templates/` expands the crate again. An `askama.toml`, a `config = "…"` argument, a symlink in `templates/` or an include that can leave that directory means a normal compile.
- **sqlx 0.9** with `SQLX_OFFLINE=true`. Forge watches the `.sqlx` directories, `.env` and the migration directories that the sources name. A `sqlx.toml`, `query_file!` and its variants, a renamed `migrate` import, a migration path that isn't a plain string literal or a crate outside its workspace's directory means a normal compile.

Forge looks for these in the sources of the crate that expands the macros, so a macro of another crate that calls them means a normal compile too, also when it is an attribute around the call (`#[tokio::main]` around `migrate!`). sqlx's own macros and those of the standard library don't count, and neither does anything around `query!` and its variants without a file: every saved query is an input anyway.

A path dependency or fork with the same name isn't recognized. Forge only checks the macro crate itself, so don't turn relinking on with a `[patch]` for `askama_derive` or `sqlx-macros-core`. `relink: compiled` says `unknown inputs of a macro` when one of these rules applied.

If rustc crashes in what Forge does only for relinking, Forge runs it again without that, and warns with `no record of ... for relinking`. The crates that depend on it are then compiled.

Link replay targets binaries, tests and examples using the native `cc` driver. On macOS and Linux, Forge asks the system to load the libraries while the linker starts, because a large program's libraries often aren't in memory anymore. Other link kinds such as `cdylib`, packed debug information and separate Linux DWARF files fall back to rustc. On macOS this mode keeps local linker labels instead of computing a temporary strip list; an explicit profile `strip` setting still applies.

Forge keeps private snapshots and link inputs alongside Cargo's `out/` under `.forge-relink/`. This trades disk space and cold build time for faster edits: local workspace units (checks only with Cargo incremental off) and consumers of their private outputs bypass the shared store, while unrelated registry dependencies can still use it. Unset the variable to return to ordinary builds.

With Cargo incremental on, retained metadata can be stale in later diagnostics: they can show old definition locations and documentation, and leave out a new private item, for example in a hint about why a name isn't accessible. `forge check` and other commands that don't relink are unaffected.

With the whole interface, inserting lines can still be a hit if it only moves definitions without exported code. Widening a line can also be a hit when it changes only the byte offsets of later lines. Moving a protected position to a different line or column forces a rebuild. Protected positions are those of exported functions whose code dependents compile (generic, `#[inline]`, `async` and derived ones), macros and `#[track_caller]` shims. Constants and `const fn`s can move, unless their value can depend on their location.

Edits in files that supply public macro tokens force a rebuild: downstream proc macros can observe file offsets and source text.

A retained library offers dependents only the shared generic instances it had when they were compiled. A dependent that needs a newer one generates its own copy, so the executable can contain a few more copies than a clean build.

### Sharing generic instantiations

For whole-program LTO, Forge leaves generic sharing to rustc at `opt-level = 2` or `3`. Set `FORGE_EXPERIMENTAL_SHARE_GENERICS=1` to request `-Zshare-generics=yes` at these levels. Sharing can reduce compile time and binary size, but calls to shared code can prevent inlining and leave more heap allocations at runtime. Measure both build and runtime performance on your workload.

At `opt-level = "s"` or `"z"`, Forge still requests sharing by default. Setting the experimental variable to `0` leaves this size policy in place. Explicit `-Zshare-generics` settings take precedence. Forge leaves the MIR optimization level to rustc in all cases.

Both policies apply to eligible non-incremental target libraries and executables with `FORGE_LTO=auto` or `1` and optimization enabled. The wrapper skips build scripts, test targets, sanitizers and coverage builds. It also skips units with `-Cprefer-dynamic`, `-Cprofile-generate`, `-Cprofile-use`, `-Clto` or `-Clinker-plugin-lto`.

### Test verdict cache

With `FORGE_EXPERIMENTAL_TEST_CACHE=1`, Forge builds the tests and reuses a passing result for a whole test binary when its inputs match. With `--fast`, Forge also caches test lists and can reuse individual passing tests. A hit replays the captured output and skips execution, including any side effects. Plain `forge test` still runs selected doctests through Cargo each time.

Forge keeps the original package selection for doctests so that features enabled by other workspace members remain active. If a plain run includes doctests and also selects a library with `doctest = false`, Cargo runs the whole command without verdict caching.

```sh
FORGE_EXPERIMENTAL_TEST_CACHE=1 forge test --workspace
FORGE_EXPERIMENTAL_TEST_CACHE=1 FORGE_EXPERIMENTAL_TEST_CACHE_EXCLUDE='network,slow::*' forge test --fast
FORGE_EXPERIMENTAL_TEST_CACHE=0 forge test
```

| Setting | Effect |
|---|---|
| `FORGE_EXPERIMENTAL_TEST_CACHE=1` | Reuse tests that passed on the first attempt. `--no-store` always disables reuse and storage |
| `FORGE_EXPERIMENTAL_TEST_CACHE_EXCLUDE` | Comma- or newline-separated, case-sensitive substrings or `*` globs. Plain mode matches binary IDs and arguments, including filters. With `--fast` it matches binary IDs and individual test names. Matching tests run normally |
| `FORGE_EXPERIMENTAL_TEST_CACHE_MAX_BYTES` | Space for verdicts and test lists in the local store, default 256 MiB. Accepts bytes or sizes such as `64MiB` |

Use the **binary ID** (for example `demo::network`) to exclude a whole integration suite in plain mode. Without a filter, plain mode does not inspect individual test names. Failures, timeouts, retry passes, incomplete captures, custom target runners and unseeded shuffles bypass result caching.

The key covers the executable, linked local libraries, `CARGO_BIN_EXE_*` programs, executables in the same profile directory, test arguments, working directory and effective environment. It also covers package files, including runtime fixtures, excluding the package's `target/` and `.git/` directories. Forge runs uncached if the walk exceeds 4,096 entries or 64 MiB, encounters a symlink or special file, or cannot read the inputs. The separate limit for helper executables is 128 files totaling at most 512 MiB. A change detected during execution prevents saving the result.

Forge includes `PWD` in the key because tests can see the caller's directory even when they run in the package root. The key excludes the three cache settings above, `FORGE_EXPERIMENTAL_CARGO_SHIM`, `CARGO_MAKEFLAGS`, `MAKEFLAGS`, `MFLAGS`, `OLDPWD`, `SHLVL` and `_`. Disable caching for tests that depend on any of these values.

**Only cache deterministic tests.** Forge cannot track the network, clock, random sources, external files outside the package, arbitrary files under `target/`, or libraries opened at runtime by name. For system libraries resolved to files, Forge records path, size and modification time. Virtual Windows API sets and macOS libraries available only in the system shared cache have no individual file identity. Use `FORGE_EXPERIMENTAL_TEST_CACHE=0` or `FORGE_EXPERIMENTAL_TEST_CACHE_EXCLUDE` for tests that depend on those inputs or must perform a side effect every run.

### Cargo shim

With `FORGE_EXPERIMENTAL_CARGO_SHIM=1`, a link named `cargo` to `forge` stands in for Cargo. Scripts, Makefiles and editors that run `cargo build` then build with Forge, without a change. Create the link yourself, in a directory of its own ahead of Cargo's on `PATH`:

```sh
mkdir -p ~/.forge/shims
ln -sf ../bin/forge ~/.forge/shims/cargo
export PATH="$HOME/.forge/shims:$PATH"
export FORGE_EXPERIMENTAL_CARGO_SHIM=1

cargo build                       # forge build
~/.cargo/bin/cargo build          # Cargo itself
```

Link to the binary's own name if you installed Forge with `--bin-name`. The installer still refuses to install Forge as `cargo`. On Windows, copy `forge.exe` to `shims\cargo.exe`, and again after each `forge self-update`.

| Command | What runs |
|---|---|
| `cargo build`, `check`, `test`, `run`, ... | The same `forge` command. Forge's flags work too, such as `--no-store` or `test --fast` |
| `cargo --version`, `--help`, `metadata`, `add`, ... | Cargo, with its own output |
| `cargo size`, `watch`, `audit`, ... | The `cargo-size`, ... plugin. Forge's commands of those names stay with `forge` |
| `cargo` in a build script | Cargo. The build around it already uses Forge for its compilers |

Forge skips links and shims that lead back to it on `PATH`, in `CARGO` and in `$CARGO_HOME/bin`. An explicit `FORGE_CARGO` that leads back to Forge is an error. Forge also stops if it finds no Cargo or calls still nest 20 deep. Set `FORGE_CARGO` to the path printed by `rustup which cargo` to use Cargo directly.

The variable is in no store key, no-op seal or test verdict: `cargo build` and `forge build` share their units, and turning the shim on or off rebuilds nothing. Without it, or with `0`, the link is another name for `forge` and Cargo gets the same environment as from `forge`. Take its directory off `PATH` to get Cargo back.

## `forge test --fast`

Builds the test binaries as `forge test --no-run` would, lists their tests, and runs each test in its own process, many at a time.

```sh
forge test --fast
forge test --fast -j 8 --retries 2 --timeout 60 --junit report.xml
forge test --fast -p core --filter parser -- --skip slow
```

| Option | Meaning |
|---|---|
| `-j, --test-threads <N>` | Tests running at once (default: number of cores) |
| `--retries <N>` | Run a failing test up to N more times. A test that then passes is reported as `FLAKY` |
| `--timeout <SECS>` | Stop a test that runs longer and count it as failed |
| `--slow <SECS>` | Report a test still running after SECS (default `60`) |
| `--fail-fast` / `--no-fail-fast` | Stop after the first failure (the default), or run every test |
| `--junit <PATH>` | Write a JUnit XML report |
| `--filter <SUBSTR>` | Only tests whose name contains SUBSTR (repeatable) |
| `--ignored` / `--include-ignored` | Only the ignored tests, or the ignored tests as well |
| `--list` | List the tests without running them |
| `--no-capture` | Run tests one at a time and show their output as it comes |
| `--build-jobs <N>` | Cargo's `-j` |

Cargo's selection flags (`-p`, `--workspace`, `--lib`, `--test`, `--release`, `--features`, ...) and Forge's (`--llvm`, `--no-store`, `--power`) choose what is built. Harness flags after `--` (`--skip X`, `--exact`) work as usual. Binaries run the way Cargo runs them: through the target's `runner`, with the build scripts' library directories.

**Exit code:** `0` when every test passed, `100` when one failed, Cargo's code when the build failed. Doctests are not run, so use `forge test --doc` for those.

## `forge size` / `forge bloat`

Reads ELF (32/64-bit), Mach-O (64-bit), PE/COFF and WebAssembly files and demangles Rust symbols (legacy and v0). Without a path, it builds the project's binary with `forge build` first.

```sh
forge size                                   # sections + the 20 largest functions
forge size --release --crates                # code size by crate
forge size target/release/app --save-baseline base.json
forge size --release --diff base.json        # what grew and shrank: +12.4 KiB, -48.2 KiB
```

| Option | Meaning |
|---|---|
| `--release`, `--bin NAME`, `--target T` | What to build when no PATH is given |
| `--crates` | Code size by crate instead of the largest functions |
| `--sections` | Sections only |
| `-n TOP` | Rows in the function and crate tables (default `20`, `0` for all) |
| `--filter SUBSTR` | Functions and crates whose name contains SUBSTR |
| `--diff FILE` | Compare with a baseline (from `--save-baseline` or `--json`) or with another binary |
| `--save-baseline FILE` | Write every section, crate and function to FILE as JSON |
| `--json` | Machine-readable output |

## `forge timings`

Runs `forge build` and times every rustc invocation: store hit or compile, the backend's phases (frontend, backend, opt, codegen, link), C/C++ objects from the native cache, CPU use, and an estimated critical path. A timed build shares the store with ordinary builds.

```sh
forge timings --release
forge timings --html timings.html -- -p app --features tls
```

| Option | Meaning |
|---|---|
| `--release` | Build the release profile |
| `--html PATH` | Also write a self-contained timeline (Gantt) report |
| `--json` | Machine-readable output instead of the summary |
| `--top N` | Rows of the slowest crates (default `15`, `0` for all) |
| `--save-log FILE` | Keep the raw event log |
| `--from-log FILE` | Report on a saved log instead of building |
| `-- <args>` | Passed to `cargo build` |

## `forge audit`

Checks `Cargo.lock` against the [RustSec](https://rustsec.org/) advisory database. The database is cloned into `$FORGE_HOME/advisory-db` and refreshed at most once an hour.

```sh
forge audit                          # exit 1 if a vulnerability is found
forge audit --licenses               # also missing, unknown and copyleft licenses
forge audit --sbom cyclonedx         # print a CycloneDX 1.5 JSON SBOM (no audit)
forge audit --sbom spdx --sbom-out sbom.spdx.json   # write an SPDX 2.3 SBOM and audit
```

| Option | Meaning |
|---|---|
| `-f, --lockfile PATH` | The lockfile to check (default: the project's `Cargo.lock`) |
| `-d, --db PATH` | Read another copy of the advisory database |
| `-n, --no-fetch` | Stay offline and use the local database |
| `--ignore ID` | Silence an advisory (repeatable). `.cargo/audit.toml` `[advisories] ignore = [...]` works too |
| `--deny-warnings` | Exit 1 on warnings as well, such as informational advisories (`unmaintained`, `unsound`) |
| `--licenses` | Report missing, unknown and copyleft licenses |
| `--sbom cyclonedx\|spdx` | Print a CycloneDX 1.5 or SPDX 2.3 JSON SBOM instead of auditing |
| `--sbom-out PATH` | Write the SBOM to PATH and audit as well |
| `--json` | Machine-readable output |

`FORGE_ADVISORY_DB_URL` selects another advisory database repository.

## `forge unused`

Lists dependencies that no Rust source file of the package names. It reads the sources and does not need a build.

```sh
forge unused [--manifest-path PATH] [--workspace] [--json]
```

Silence a false positive with `# forge-unused: ignore` on the dependency's line, or with `[package.metadata.forge.unused] ignored = ["crate"]`. Exits 1 when unused dependencies are found.

## `forge outdated`

For each crates.io dependency, compares the locked version (**Project**; without a `Cargo.lock`, the version Cargo would lock) with the newest release its requirement accepts (**Compat**) and the newest stable release, or the newest pre-release if the crate has no stable release (**Latest**).

```sh
forge outdated [--manifest-path PATH] [--workspace] [--root-deps-only] [--offline] [--json]
```

`--root-deps-only` leaves out transitive dependencies. `--offline` reads only the cached index (`$FORGE_HOME/index-cache` and Cargo's own cache). `FORGE_INDEX_URL` selects another sparse index (an `https`, `http` or `file` URL).

## `forge dist`

Builds one package for several targets and writes release archives plus `SHA256SUMS` in one command. Full target list: [Cross-compilation](cross-compilation.md).

```sh
forge dist                                    # the host, or the manifest's targets, into ./dist
forge dist --targets all-desktop,wasi         # five desktop archives and a .wasm
forge dist --targets linux-x64 --dry-run      # print the plan and compile nothing (--json for scripts)
forge dist --bin cli -o release --version 1.2.0 --checksums -- --locked --features tls
```

| Option | Meaning |
|---|---|
| `--targets <LIST>` | Comma-separated triples or short names (also `--target`). Default: `targets` from the manifest, otherwise the host |
| `--bin <NAME>` | Pack only this binary (repeatable; default: every binary of the package) |
| `-p, --package <PKG>`, `--manifest-path` | The package to pack |
| `-o, --out-dir <DIR>` | Output directory (default `dist`) |
| `--profile <PROF>` | Profile to build (default `release`) |
| `--version <VER>` | Version in the archive names (default: the package's) |
| `--format auto\|tar.gz\|zip\|none` | `auto`: `.zip` for Windows, bare `.wasm` for WebAssembly, `.tar.gz` otherwise |
| `--no-strip` | Keep symbols and debug info (by default binaries are stripped with the toolchain's `llvm-strip`) |
| `--checksums` | Also write `<artifact>.sha256` next to each artifact |
| `-n, --dry-run` | Print the plan only |
| `--json` | Plan or result as JSON on stdout |
| `-- <cargo args>` | Passed to every `forge build` (`--features`, `--locked`, `--llvm`, ...) |

Each target runs a plain `forge build --target <TRIPLE>` with the selected profile (`--release` by default, `--profile <PROF>` otherwise), so a target that is already built costs only a fingerprint check. A failing target does not stop the others, and the command then exits 1. Archives are reproducible: entries in a fixed order, no owner, one timestamp (`SOURCE_DATE_EPOCH`, otherwise 2006-07-24). `SHA256SUMS` works with `sha256sum -c` and `shasum -a 256 -c`, and keeps the lines from earlier runs whose files are still there.

Defaults can live in the manifest:

```toml
[package.metadata.forge.dist]   # or [workspace.metadata.forge.dist]
targets = ["all-desktop", "wasi"]
format  = "auto"                # auto | tar.gz | zip | none
out-dir = "dist"
include = ["CHANGELOG.md"]      # extra files from the package
strip   = true
```

## `forge cross`

```sh
forge cross <TARGET> [build|check|test|run|...] [cargo args]
forge cross linux-musl                 # build
forge cross wasm32 check
forge cross android-arm64 build --release
forge cross --target windows-x64 build --release
```

Runs that Cargo command with `--target <TRIPLE>`, using the same short names as `forge dist`. Without a target, `forge cross` behaves like `forge dist`.

`android-arm64` expands to `aarch64-linux-android`. Forge discovers the [Android NDK](cross-compilation.md#android) and fills in unset linker, C compiler and archiver settings. `forge doctor` lists the tools it finds.

## Language drivers

All nine languages use Forge by default for supported builds. No mode
flag is needed. Put non-Rust driver options before the native command or
compiler arguments. Use
`--forge-explain` to see who compiled an object and whether the store
supplied it. `--forge-mode=off` runs the native tool directly, `cache`
uses the store for eligible outputs and `forge` requests Forge code
generation. Each driver defines its own supported inputs and fallback rules.

| Language | Command | Default for supported builds |
|---|---|---|
| Rust | [`forge build`](#cargo-commands) | Cargo with the Forge backend and store |
| C and Objective-C | [`forge cc`](#forge-cc-and-forge-c) | Forge with Clang as frontend |
| C++ and Objective-C++ | [`forge c++`](#forge-cc-and-forge-c) | Forge with Clang as frontend |
| Zig | [`forge zig`](#forge-zig) | Forge for supported objects, Zig for linking |
| Go | [`forge go`](#forge-go) | Forge for eligible Go functions, with the Go toolchain and store |
| Swift | [`forge swift` and `forge swiftc`](#forge-swift-and-forge-swiftc) | Forge for supported optimized objects and SwiftPM release builds |
| Blood | [`forge blood`](#forge-blood) | Forge for application objects (executables and `--emit staticlib`), Blood for linking |

Rust uses [Cargo flags and Forge options](#forge-flags) and Hub uses
[its own project options](#forge-hub).

## `forge hub`

```sh
forge hub build --plan
forge hub check --all-targets
forge hub build --release --target player
forge hub run --explain-misses -- input.txt
forge hub test --all-targets
forge hub clean
```

Hub reads `forge.toml` in the working directory. Use `--forge-manifest PATH`
to select a different file. With a local `[hub]` table, `forge build` and
the other four verbs work without `hub`. Use
`forge build --manifest-path Cargo.toml` to select Cargo explicitly. `forge iface diff OLD NEW` compares
two interfaces. See [Forge Hub](hub.md) for a working C and Zig project,
mixed Blood modules, Go's `--go-mode`, allocator options and link-time optimization.

On macOS and GNU/Linux, [script entries](hub.md#javascript-typescript-and-php-clients)
use `kind = "bin"` and a module with `lang = "js"`, `"ts"` or `"php"`,
`root` and optional `deps`. Build publishes a Node-API v8 addon or PHP FFI
library and typed bindings in the target's `bin/` directory. Check links
and checks syntax when a runtime is available, without running the entry.
Run and test pass arguments following `--` to the script and return its exit
status. Use `FORGE_JS_BIN=bun forge run -- input.txt` to select Bun.
Node.js 18+ supports JS, and Node.js 22.6+ or Bun can run TS. PHP requires
64-bit PHP 8.1+ with FFI. Hub enables FFI for the child process and prepends
the generated autoloader.

## `forge cc` and `forge c++`

```sh
forge cc --forge-explain -O2 main.c -o app
forge c++ -std=c++20 -O2 -c core.cpp -o core.o
forge cc -O2 -fobjc-arc -c view.m -o view.o
forge c++ -O2 -fobjc-arc -c model.mm -o model.o
```

The drivers run on Unix. The Objective-C examples require macOS.
Forge 0.3.0 was tested on Apple Silicon with Apple Clang 21.0.0 from
Xcode 27.3. Upstream
[LLVM/Clang 23.1.8](https://github.com/llvm/llvm-project/releases/tag/llvmorg-23.1.8)
is the Linux toolchain reference. `--forge-frontend=PATH` selects Clang.

`FORGE_CC=forge` compiles the C of build scripts (`-sys` crates) with Forge, and `FORGE_CXX=forge` their C++ (experimental, Unix only):

```sh
FORGE_CC=forge FORGE_CXX=forge forge build --release
```

Clang writes the LLVM IR of each source before optimization, and Forge optimizes it and writes the object. The object also holds the module as it was before optimization, in a section that linkers leave out of the program. Forge takes the `-c` compilations that the object cache knows (see [Why units miss the store](#why-units-miss-the-store)) at `-O1`, `-O2`, `-O3`, `-Os` or `-Oz`, for the targets it supports. With explicit `-O0` and no debug information or LTO, Forge can also compile an ordinary object without embedded IR. Assembly stays with the native compiler.

Forge compiles C++ with its exceptions: `throw`, `catch`, destructors, `noexcept` and exception specifications. A file with a construct it does not compile, such as a coroutine, `long double` arithmetic or an array of variable length, goes to the C++ compiler. Objects of both compilers share templates, inline functions, virtual tables and static variables, and exceptions pass from one to the other, so a program can have some of each.

On macOS, Forge compiles Objective-C (`.m`, with `FORGE_CC`) and Objective-C++ (`.mm`, with `FORGE_CXX`) the same way, with ARC, blocks and exceptions: see [Objective-C and Objective-C++](objc.md).

A Rust panic unwinds through C++ functions and runs the destructors of their variables, when Rust declares them `extern "C-unwind"` and is built with `panic=unwind`. At a `noexcept` function it calls `std::terminate`. `catch (...)` can rethrow a panic; one that keeps it makes the Rust runtime abort. So does a C++ exception that reaches `catch_unwind`: catch it in the C++. All of this is the same with any C++ compiler.

When Forge cannot compile a source (inline assembly, for example), fails, takes more than two minutes, or makes an object with other symbols than the source defines, the C compiler runs with its original arguments, and its exit status is the one the build script gets. Forge remembers the source and leaves it to the C compiler the next time, except that a source that took too long gets another chance when `FORGE_NATIVE_TIMEOUT` is higher than it was. `FORGE_VERBOSE=1` prints the reason, and the summary of a build counts both kinds of object.

The compiler must be Clang 15 or newer. When it is not (gcc on Linux), Forge takes `clang` or `clang-<N>` (for C++, `clang++` or `clang++-<N>`) from `PATH` if it compiles for the same system, or what `FORGE_CC_CLANG` and `FORGE_CXX_CLANG` name, which can be `zig`. A gcc with a sysroot of its own (Conda, crosstool-NG: `gcc -print-sysroot` prints a directory other than `/`) compiles everything itself, because another compiler would read the headers of another C library. `forge doctor` says what it found.

C++ also needs both compilers to read the same C++ library. Next to `g++`, Forge tells Clang which GCC installation to use and compares the macros that libstdc++ and the language version define. If any of them differs, the build asks for another library (`-stdlib=libc++`), or GCC is older than 12 (it lays out some classes in another way), `g++` compiles everything.

`g++` and Clang also give a few definitions two different names: a `static std::string` in an inline function, for example. A program with objects of both would then have two of that variable, without any error from the linker. Forge therefore leaves a source whose object needs such a name to `g++`, and `--forge-explain` says which name it was.

The C of `ring`, `aws-lc-sys`, `aws-lc-fips-sys`, `boring-sys`, `openssl-src`, `libsodium-sys`, `libsodium-sys-stable` and `secp256k1-sys` always goes to the C compiler: Forge does not promise that code meant to run in constant time still does. `FORGE_NATIVE_ALLOW=ring` overrides that.

On arm64 macOS, do not compile C that Rust calls, or that calls Rust, with `-mabi=aapcs`. A structure of one to four `float`s or `_Float16`s, or a packed one of 128-bit vectors, then starts at a multiple of 8 bytes when it is passed by value on the stack. Rust, the libraries of the system and C without the flag start it at its own multiple (4, 2 or 16), so one side reads other values than the other passed, without an error. Clang and Forge both do this, because the flag asks for it. A release build that merges the C with the Rust code (see `FORGE_LTO_NATIVE` in [Environment variables](#environment-variables)) changes both sides of a direct call together, so those calls are right. Nothing does that for a dev build, `FORGE_LTO_NATIVE=0`, `--llvm`, a call through a function pointer, or C that Clang compiled. Pass a pointer to the structure instead.

With that flag, Clang also has two places for a structure with one such member: one at `-O0`, another at `-O1` and above. Forge follows the second, and leaves a source with `-fglobal-isel`, which has the first, to Clang.

C compiled without `-fexceptions`, the default for C, cannot let a Rust panic through. Clang marks its functions as ones that never unwind, and in a program that merges them with the Rust code (see `FORGE_LTO_NATIVE` in [Environment variables](#environment-variables)), their callers rely on it: a callback that panics skips the destructors of the Rust code that called the C, or aborts. Add `-fexceptions` (`cc::Build::flag`) to C that calls back into Rust code that may panic, and declare its functions `extern "C-unwind"`.

`forge cc` and `forge c++` (or `forge cxx`) take the place of the compiler in any build:

```sh
forge c++ --forge-explain -O2 -c foo.cpp -o foo.o
make CC="forge cc" CXX="forge c++"
```

| Option | Effect |
|---|---|
| `--forge-mode=<mode>` | `forge`, `cache` (the compiler, through the object cache) or `off` (the compiler alone). Default: what `FORGE_CC` or `FORGE_CXX` says, or `forge` without it |
| `--forge-explain` | Say what compiled the source, or why Forge did not |
| `--forge-frontend=<clang>` | The Clang that writes the LLVM IR |
| `--forge-no-embed-ir` | Keep no module in the object, which leaves `-flto` to the compiler. Same as `--forge-lto=off` |

Every other argument is the compiler's, which is `$CC` or `cc`, `$CXX` or `c++`. The options of the first version still work before these: `forge cc --forge --explain -- -O2 -c foo.c -o foo.o`, `--clang` and `--auto`. No Rust toolchain is needed: `forge cc` runs neither `rustc` nor Cargo. The mode of `forge c++` is also that of the C files of the command, and the other way round, unless the variable of the other language says something else.

A command with several sources is split as the compiler splits it:

```sh
forge cc -O2 main.c parse.c eval.c -o calc     # compiles the three side by side, then links
forge c++ -std=c++20 -O2 -c a.cpp b.cpp        # a.o and b.o, next to the command
```

- Forge checks the object cache separately for each source. At `-O1` or higher, Forge can batch independent sources with matching Clang options and retry individual sources in separate processes. A source Forge does not compile goes to the compiler alone, and what each one says is written in the order of the sources. The status is that of the first source that failed, and nothing is linked then.
- The link is the compiler's, with the other inputs (objects, archives, `-l`, `-Wl,`, `-framework`) in the order of the command, and without the options only a compilation uses (`-Wa,`, `-mllvm`, `-Xassembler`), which a link of objects alone would warn about. Without `-o`, the program is `a.out`. The temporary objects are removed, also when a signal stops the command, and with `-g` on macOS, `dsymutil` keeps the debug information, as the compiler does.
- Meanwhile the driver of the compiler resolves, once for all the sources with the same options, Clang's own command for their LLVM IR (`-###`): the toolchain, the SDK, the target and the paths of the headers. A source whose command is there by the time Clang runs skips the driver; the others do not wait for it. `--forge-explain` says which did. The objects are the same either way.
- Dependency files (`-MD`, `-MMD`, `-MF`, `-MT`, `-MQ`, `-MP`) have the names and the targets the compiler gives them: `make` and Ninja see the same graph. When several sources would write the same one, the last source's stays, as with the compiler. Two sources that write the same object (`-c a/foo.c b/foo.c`), or one file that every source writes (`-Wp,-MD,deps.d`, `--serialize-diagnostics`), make the command the compiler's.
- Response files (`@file`) are read as Clang reads them: a byte order mark is skipped, and a file named in a response file is relative to the current directory, not to the file that names it.

On macOS, Forge remembers the linker command for eligible object and archive links. The first link runs through Apple Clang. A repeat with the same compiler, SDK, target, runtimes and options runs the selected linker directly with the current inputs, output and map. This includes both the reference and optimized links of native LTO. The linker still selects archive members and resolves libraries on every run. Debug links, wrappers, extra driver jobs, sanitizers and unknown options stay with the compiler.

Apple `ld` remains the default. To use the Rust sysroot's linker, pass `--ld-path=/absolute/path/to/ld64.lld` with that name symlinked to `rust-lld`. Use `--forge-explain` to see which commands were reused. Set `FORGE_CC_LINK_PLAN=0` to disable reuse.

The compiler runs everything else as it is: the probes of CMake, Meson and Autoconf (`--version`, `-v`, `-dumpmachine`, `-print-*`, `-###`), `-E`, `-S`, `-M`, `-fsyntax-only`, several `-arch`, `-o -`, options that put a file of their own next to a temporary object (`-gsplit-dwarf`, `-ftime-trace`, `--coverage`, `-save-temps`), and a `-c` command with an argument that is neither a source nor the value of an option Clang's driver knows. A `-c` command keeps the linker's options, and the compiler says it does not use them, as without Forge.

### Link-time optimization

With `-flto`, `-flto=thin` or `-flto=full`, Forge optimizes the C and C++ of a program as one: a function of one file is inlined into its callers in the others, and what nothing uses goes. Nothing of it needs `rustc`.

```sh
forge cc -O2 -flto main.c parse.c eval.c -o calc
make CC="forge cc" CXX="forge c++" CFLAGS="-O2 -flto" LDFLAGS="-flto"
cmake -B build -DCMAKE_INTERPROCEDURAL_OPTIMIZATION=ON      # with forge cc and forge c++ as the compilers
```

- The objects are ordinary ones. They have native code, which any linker takes with or without `-flto`, and the module Forge compiled them from. `-flto` changes neither, but it is in the key of the object cache. A file that Forge does not compile gets a native object from the compiler, without LLVM bitcode. The same goes for the C and C++ of build scripts with `FORGE_CC=forge` and `FORGE_CXX=forge`.
- The link with `-flto` first links the objects as they are, and asks the linker what it loaded. So the rules for archives are the linker's: a member nothing needs is in no program, and neither are its constructors. Then Forge merges the modules of what was loaded, keeps every symbol that a native object, a shared library or an option (`-u`, `-e`) names, optimizes the result, and links again with one object in the place of those it stands for.
- A shared library (`-shared`, `-dynamiclib`), a version script, `-rdynamic` and the like keep all the symbols that are not hidden (`-fvisibility=hidden`).
- On macOS, a program keeps its symbols for the libraries it loads while it runs (`dlopen`, `dlsym`) only with `-rdynamic` or `-Wl,-export_dynamic`, as with the link-time optimization of Apple's linker. Without one of them, what nothing in the link uses goes, even when it is not hidden, and a plugin does not find it. `-Wl,-exported_symbol,_name` and `-Wl,-u,_name` keep single symbols.
- Objects without a module stay native, next to the merged one. So does an object that defines a symbol several others define, a function compilers call by its name (`memcpy`, `malloc`, `operator new`), or constructors that run after those of a native object, and one that `ld -r` joined from code of several compilers.
- The second link must be the first one with other code: the same objects, the same members of archives and the same shared libraries, constructors in the same order, and the same exported symbols. If not, for example when the only call of a library goes and the linker would leave its constructor out, the program is that of the first link.
- The optimized object is in the object cache. After an edit, the functions it did not reach come from there too, for the same output file.

Forge links the objects as they are, without this step, for `-r`, `--wrap`, `--whole-archive`, `-all_load`, `-force_load`, `--start-lib`, `--exclude-libs`, `--defsym`, linker scripts, any other linker option it does not know, an archive with several members of one name, a linker that does not say what it loads (mold), or when anything fails. The compiler runs its own `-flto` when one of the objects, or of the members of archives the link needs, is LLVM bitcode, or with options only LLVM's optimization has (`-fwhole-program-vtables`, `-fsanitize=cfi`). `--forge-explain` says which of these it was, and which objects stayed native:

```
forge cc: link-time optimization: 3 objects as one, optimized by Forge in 41 ms: 57 functions, 49 symbols of the program's own
forge cc: link-time optimization: hash.o stays a native object: it has no Forge IR
```

### Compiler queries and dependency files

Standalone Linux builds can share verified Clang query results across
parallel jobs. Forge checks the compiler identity, environment and options
before reuse. Eligible compilations ask Clang for dependencies and LLVM IR
in the same pass. If the include search cannot be verified, Forge checks
the current IR or uses the normal compiler path. See the [Ninja build](benchmarks.md#ninja)
for an example with 32 translation units.

### Precompiled headers

Precompiled headers are the compiler's to build, and Forge's objects read them:

```sh
forge c++ -std=c++20 -O2 -x c++-header common.hpp -o common.hpp.pch
forge c++ -std=c++20 -O2 -include-pch common.hpp.pch -c a.cpp
forge c++ -std=c++20 -O2 -include common.hpp -c b.cpp   # takes common.hpp.pch, as Clang does
```

The bytes of the precompiled header are in the key of the object, so a header that changes and is compiled again compiles the sources again, and direct mode still finds the objects without preprocessing. A precompiled header older than its headers is Clang's error, as without Forge. Sources compiled with CMake's precompiled headers (`-Xclang -include-pch`) are left to the compiler.

For an optimized standalone `forge c++` compilation in Forge mode on Unix,
a small source in the working directory can start with one large quoted include.
For example, `#include "library.h"` on the first line can name a header of at
least 1 MiB in the working directory or on the `-I` path. With simple options
and no debug info or dependency file request, Forge can ask Clang to serialize
this prefix while compiling the source. `--forge-explain` reports when Forge
builds or reuses the preamble.

On each edit Clang rechecks the include search, definitions and dependencies.
Forge checks the header contents and the serialized bytes before using a
private copy. The rest of the source still goes through Clang. A preamble
alone cannot authorize an object hit. That requires an exact match of the
freshly emitted LLVM module. If verification fails, the ordinary compilation
path remains available.

## `forge zig`

```sh
forge zig --forge-explain build-obj -OReleaseFast kernels.zig
forge zig build-exe -OReleaseFast main.zig -lc
forge zig build -Doptimize=ReleaseFast
```

CI uses Zig 0.17.1. See [Zig](zig.md) for 0.16 and 0.17 support, build
runners, object caching, linking and the commands that Zig handles directly.

## `forge swift` and `forge swiftc`

```sh
forge swift build -c release
forge swift test -c release -Xswiftc -enable-testing
forge swiftc --forge-explain -O main.swift -o app
```

`forge swift` handles SwiftPM builds, tests and runs. `forge swiftc` works
with the compiler driver's job plan. Both default to Forge for supported
optimized jobs. Swift keeps ordinary debug builds. Use `--forge-mode=cache`
to store swiftc objects or `--forge-mode=off` for the native tool alone. See
[Swift](swift.md) for Swift 6.4.4, optimized builds and fallback rules.
Use `forge help swift` or `forge help swiftc` for Forge options.
`--help` goes to Swift.

## `forge blood`

Use `forge blood --forge-explain build --release -o app` in a Blood package,
`forge blood build --release --emit staticlib --rt-prefix dsp_rt --emit-header dsp.h -o libdsp.a`
for a PIC static archive, or `forge blood run --release hello.blood` for a
script. Blood v0.0.28, v0.0.26, v0.0.25 or v0.0.19 handles the language,
standard library and link. Forge generates eligible application objects by
default. An explicit `--forge-mode=forge` makes this strict and requires a
verified link or static archive. `forge help blood` shows Forge options and
`forge blood --help` shows Blood's own help. See [Blood](blood.md) for the
default fallback policy, staticlib receipts, supported jobs and cache behavior,
and [Forge Hub](hub.md#blood-packages) for mixed-language Blood modules.

## `forge go`

`forge go` runs the official `go` command from `PATH` (Go 1.24 or newer).
By default, `build`, `test`, `run`, `install` and `vet` use [Forge code generation](#forge-mode)
for supported functions and the Forge store through Go's `GOCACHEPROG` protocol.
Queries such as `go env` and `go version`, help and dry runs skip compiler
setup. Everything after the Forge options goes to Go unchanged. See the
[Go guide](go.md) for the first build and the [optional compiler package](go-toolchains.md)
for Go 1.27.5.

```sh
forge go build ./...
forge go --forge-explain test -run TestX ./...
forge go --forge-mode=off vet ./...
```

Go computes each action ID and decides which packages need work. Its compiler can delegate eligible functions to Forge. Forge keeps what it compiles in the store, so a second checkout, an empty `GOCACHE` or a fresh CI worker that shares the store takes those packages instead of compiling them again. With `-trimpath`, a second checkout of the same module compiles nothing; without it, the packages whose source paths differ compile again. A put is checked against Go's output ID (SHA-256) before it is stored, and an entry that is damaged or missing is a miss: the go command compiles.

| Option | Effect |
|---|---|
| `--forge-mode=<mode>` | `forge` (build default) enables Forge code generation and caching. `cache` uses Go's compiler with the store. `off` runs Go with its original environment. A flag overrides `FORGE_GO`, which takes precedence over `FORGE_GO_MODE`. |
| `--forge-explain` | End with what the cache served (hits, misses, puts) and the compiles, assemblies and links that ran, with their times, on stderr. In `forge` mode, also what Forge compiled and why the rest stayed Go's. `FORGE_TIME=1` prints it too |
| `--forge-go-only=<pattern>` | In `forge` mode, the only functions that get Forge's code ([below](#which-functions-get-forges-code)) |

Forge's options come before the go command's: in `forge go run . --forge-explain`, the flag is the program's. A `GOCACHEPROG` of your own is kept, and then the store is not used. To count the tools, `--forge-explain` adds Forge's `-toolexec` to `GOFLAGS` and runs a `-toolexec` that `GOFLAGS` already had behind it; one on the command line wins, and the tools are not counted. Exit codes, signals and the `-C`, `GOFLAGS` and `GOTOOLCHAIN` settings are the go command's.

On Apple Silicon, an ordinary `go build` can also use Forge's `-toolexec` in explicit `cache` mode without a report. This optimization requires a direct installation of Go 1.27.4 or 1.27.5. Forge reads `GOFLAGS` from the process, the user settings file and the toolchain's `go.env`, in that order. `GOENV=off` skips the user file only. A custom cache helper, a user tool wrapper, a forced rebuild or unsupported flags disable link reuse. On Go 1.27.5 the wrapper can tune garbage collection for standard library compiler processes when the caller supplied no GC settings. Cache mode can reuse a verified local driver from a previous Forge build. It never bootstraps one and always uses the original compiler, assembler and linker. Use `--forge-mode=off` to run Go with its original environment.

An unchanged single-package build in the default mode can finish without starting cmd/go on Apple Silicon with a direct Go 1.27.4 or 1.27.5 installation. This applies to silent builds of an offline module using `-buildvcs=false -mod=readonly -o NAME ./package` with `CGO_ENABLED=0`, `GOTOOLCHAIN=local`, `GOENV=off`, `GOWORK=off` and `GOPROXY=off`. Use separate absolute `GOCACHE` and `GOMODCACHE` paths outside the source tree. Forge checks its compiler, the command, environment, source and module trees, toolchain file identities and the original executable bytes. Extra flags, external inputs, large trees, embeds, local replacements and missing or changed files take the regular build path. `FORGE_GO_NOOP=0` disables this check.

For a supported internal PIE link, Forge can reuse a previous layout when only the two action IDs changed and all dependency and linker checks pass. The main archive and image must each fit in 16 MiB. For archives up to 1 MiB, Forge can also relink immediate edits in `main.main` when only the immediate bits of unrelocated ARM64 `MOVZ` or `MOVK` instructions changed. It verifies the archive's content ID and requires the remaining object bytes, including relocation and debug records, to match. Forge updates the build ID, UUID and affected signature pages, then Go finalizes the image. The report calls this a `relink`. Go always links a fresh dependency. To make the first edit eligible, Forge verifies that each temporary archive exactly matches the corresponding staged copy, then checks both file identities again after the link. This check covers at most 64 MiB per temporary archive and 512 MiB in total.

Forge also recognizes one same-length edit to a Go string of 4 to 256 bytes containing ASCII letters, digits, or the characters `_`, `.`, `-` and `+`. It verifies the symbol name and the content key in the applicable Go object table, including hashed names for strings longer than 100 bytes. It follows an address relocation from the entry point to a live string header and checks the original pointer, length and bytes. It compares the content keys of the string and its referring symbols against every staged package. A change to sharing, layout, relocations or debug data requires an ordinary link. Associated instructions must be unrelocated in unique text definitions of the main package. In addition to fixed-register `MOVZ` and `MOVK` immediates, Forge verifies a comparison against the final byte following its byte load and equivalent single-byte moves encoded as `MOVZ` or `ORR`. Both byte values must match the old and new strings. The cache keeps one prior link per directory, package and scope, including the main archive when needed.

The go command reads cached outputs from files: Forge stages them in `$GOCACHE/forge-go-v1/` (copies on APFS, Btrfs and XFS share their blocks with the store), and removes those unused for five days. `go clean -cache` leaves them and the store alone (to force a rebuild, pass `-a`, `--forge-mode=off`, or a fresh `FORGE_GO_SCOPE`); `forge store gc` collects the store. Entries are namespaced by `FORGE_GO_SCOPE` (default `local`): builds read only their own scope's entries. This separates configurations, not trust: any process that can write the store can write any scope, so untrusted code must never write a store that trusted builds read.

### Forge mode

In the default build mode, Go's compiler hands functions to Forge, which compiles them with its optimizer (vectorized where it can) and gives the code back to Go's compiler to emit inside the function. Everything else stays Go's: the runtime, the garbage collector and its write barriers, goroutines and stack growth, `panic` and `defer`, cgo, the assembler and the linker. It needs a release of Go 1.24 or newer on macOS or Linux, with no `GOEXPERIMENT`, and compiles for `arm64` (NEON) and `amd64` (SSE, and AVX2 from `GOAMD64=v3` on). `GOOS` and `GOARCH` may name another of these four targets than the machine's.

Forge first looks for a [matching compiler package](go-toolchains.md#resolution-and-verification). On a miss, Forge builds Go's own `cmd/compile` locally from `$GOROOT/src` using `go build -overlay` and leaves `$GOROOT` untouched. The result lives at `$FORGE_HOME/go-overlays/<version>-<hash>/compile`. A missing anchor or failed compiler build sends the command to `cache` mode with a note on stderr. Forge retries a failed build after one day and replaces a damaged compiler.

For native Apple Silicon builds with Go 1.27.4 or 1.27.5, Forge verifies both architecture dispatch tables before omitting unused backends from its private compiler. Cross builds and unfamiliar sources use the portable overlay. Settings for debug information, inlining and profiling during this bootstrap apply only to the private tool. The application keeps its original flags. On the first build the compiler bootstrap follows the command's effective `-trimpath` setting, including `GOFLAGS`, so the cache helper can import matching standard packages in either mode. It verifies the requested Go action ID, size and output digest before staging each entry. The private cache is removed after the command exits.

For a recognized native Go 1.27.5 installation on Apple Silicon, the bootstrap also builds a [verified driver, assembler and linker](go-toolchains.md#native-go-driver). This adds one-time work. The driver can dispatch tools directly and write archives to the cache while other actions run. A cold cache still requires compiling dependencies from source. Use `--forge-explain` to see when the driver runs.

To install an optimized compiler for a fixed Go toolchain, choose a new directory in a trusted location. The installation command uses the Go selected in the current directory and leaves the Go distribution untouched.

```sh
forge go --forge-install-compiler "$HOME/forge-go-sdk"
export FORGE_GO_SDK="$HOME/forge-go-sdk"
forge go --forge-explain build ./cmd/app
```

This one-time build keeps Go's inlining and default compiler profile. It installs only the tool executables and a manifest. All temporary caches, sources and package archives are removed. A new project still compiles its dependencies on a cold build. Use an absolute path that only trusted users can write, as for `GOROOT`. Forge checks the source key, including the toolchain version, location, host and overlay, and verifies the installed compiler's length and digest. A missing, damaged or incompatible installation uses the ordinary local bootstrap. Unset `FORGE_GO_SDK` to disable this lookup. The manifest checks integrity within a trusted directory and does not authenticate its owner.

Forge reads a function in Go's SSA form, before Go lowers it, and takes it in one of two ways: as a kernel, when it has one of the shapes below, or whole. What it declines stays Go's, one function at a time, and `--forge-explain` says why.

#### Kernels

A kernel runs beside Go's own loop, which stays for the cases the kernel does not cover:

| Shape | Example |
|---|---|
| `scalar` | Integer arithmetic on register arguments, with no branch: `return (a*b + c) ^ (d >> 3)` |
| `reduce` | A sum of one slice, counted from 0 by 1: `for i := range s { acc += s[i] }` |
| `dot` | A dot product of two slices: `for i := range a { acc += a[i] * b[i] }` |
| `minmax` | The least or greatest integer of a slice, signed or unsigned, with `min`, `max` or an `if` |
| `count` | How many elements meet a condition: `if b == '\n' { n++ }`, also with `&&` and `\|\|`, `<`, or the elements of two slices |
| `map` | Each element of a slice computed from the same index of up to three slices, the same one or others, and from arguments and constants: `dst[i] = src[i] ^ key`, `y[i] += a * x[i]`, a clamp |

A `map` works on integers of 8 to 64 bits and on `float32` and `float64`: `+`, `-`, `*` (not of 64-bit integers), bit operations, shifts by a constant, comparisons that choose between two values, and for floats `/`, the square root and, on arm64, the `min` and `max` builtins.

A loop runs Forge's code only when its bound is at least 8 (or the elements of one vector where those are more: 16 bytes with NEON and SSE, 32 with AVX2), every slice it uses is at least that long, and the slice a `map` writes is each of those it reads or has no byte in common with it. Otherwise it runs Go's loop, so short slices, failing bounds checks (with what they wrote before the panic) and overlapping slices behave as with Go alone. Above 4096 elements, the function cuts its slices into pieces of 4096 and calls itself on each, so any length runs at the kernel's speed and the goroutine can be stopped between two pieces. Each call gets the number of elements of its piece for the bound and for every length, so a loop that computes with one of them (a comparison with `len(x)`, a number of matches that starts at the length), or a minimum or maximum that starts with an element it does not reduce itself, is not cut: above 4096 elements, it runs Go's loop. Forge decides it, Go's compiler checks it again in its own form of the function, and `--forge-explain` counts those loops. For the call, the function has a frame and Go's check of the stack, about one cycle per call.

#### Whole functions

Forge compiles any other function as a whole, and its code replaces Go's: integer and floating-point arithmetic, bit operations, conversions and comparisons, `if`, `switch` and any nest of `for` loops, reads and writes of slices, arrays, strings, structs, interfaces and pointers, variables on the stack, calls, `append`, `make` and `new`, any number of arguments, and as many results as fit Go's registers. CRC32, XXH64, a ChaCha20 block, a small matrix product, a quicksort and a merge sort compile this way.

Go's compiler keeps a wrapper around the code, an ordinary Go function with Go's prologue, frame and stack maps:

| What | How |
|---|---|
| Panics | A way that cannot reach a return (a failed bounds check, a division by zero, a `panic` and what prepares it) leaves Forge's code, and Go's code goes on from there with the same values: message, traceback and `recover` are Go's, and so is what was written before. A nil pointer is tested and leaves the same way |
| Long loops | Forge's code cannot be interrupted, so it does at most the work of about 65,536 simple operations, some tens of microseconds: a division counts for 12 to 40 of them, a copy of an array for its size, a pointer read from memory for 16. Then it returns every value it still needs to the wrapper, which yields to the scheduler and the garbage collector if they ask, and goes on where it was. In a function with calls, Forge's code asks and yields itself, with a call like any other |
| Stack frame | Values that do not fit the registers are spilled to an array of the wrapper's frame, at most 1024 bytes and without pointers. Forge's code never moves the stack pointer; the wrapper's prologue grows the stack |
| Calls | Forge's code calls functions, methods, closures, interface methods and the runtime's helpers (`makeslice`, `growslice`, `newobject`) itself, with the arguments and results in Go's registers. No register survives a call in Go, so what is needed after it goes to the frame before |
| Stack maps | At a call, the collector may run and the stack may move. Every pointer needed after it is in a variable of the wrapper's frame (a pointer slot, at most 64 of them), and the call has a stack map of its own that names the slots in use at that very place. After the call the pointer is read again from there |
| Write barriers | Go's own, as Go's compiler placed them before Forge sees the function: the test of `runtime.writeBarrier`, `gcWriteBarrier1` to `8` for room in the buffer, the old and the new pointers into it, then the store; `wbMove` and `wbZero` for structs and arrays with pointers |
| Pointers | Where a loop yields, the collector may run and the stack may move, so every pointer live there is in the wrapper's hands as a pointer: Forge's code returns pointers and numbers in separate registers, and the wrapper keeps every pointer it was given. A number made from a pointer (a `uintptr`) would be neither kept nor corrected, so a function with one live where a loop yields stays Go's. Go makes one itself for `for _, x := range s` when the elements of `s` have another size than 1, 2, 4 or 8 bytes; `for i := range s` with `s[i]` has none |

These stay Go's, and `--forge-explain` names the reason:

- functions with `defer`, `recover` or a `go` statement, closures (a function that calls one is fine), generic functions, wrappers of methods, and functions with compiler directives other than `//go:noinline`;
- calls with an argument or a result in memory (on amd64 also more than 8 integers or 14 floats), calls of assembly and of cgo, atomics, and what asks for a feature of the processor first (`bits.OnesCount` on amd64 before `GOAMD64=v2`);
- variables with pointers above 1024 bytes, or an operation on more than 2048 bytes at once;
- functions with a number made from a pointer live at a call or where a loop yields, with more live values at a loop than there are registers (13 integers are too many on amd64), with a loop that has two ways in, or with more than about 65,536 operations outside of a loop or in one turn of it;
- on amd64, the `min` and `max` of floats, `math.FMA` and conversions of floats to integers.

Forge's code costs up to about a nanosecond per call, and gains nothing on calls themselves. So without being asked by name (`--forge-go-only`), Forge leaves a function to Go as `too little work` unless it has 32 operations outside of loops, a loop without calls that runs over a range or inside another one, or a loop that computes a lot in each turn. A loop that ends where it finds something, such as the decoding of a varint, is often too short to gain.

#### What both keep

Floating-point results are Go's, bit for bit: the same operations in the same order, rounded as often. Forge never reorders a sum, so sums and dot products of floats are compiled, but not vectorized. Where Go's compiler fuses `x*y + z` into one operation (on arm64, and on amd64 from `GOAMD64=v3` on) Forge's code does too; Go's compiler counts the fused operations in its own code in the end, and drops a kernel when the numbers differ. For a whole function, where one of Go's operations may be several instructions, the verifier counts those that the translation named, and Go's compiler the operations of its own form of the function. On amd64, where Go decides that late, a whole function with such an expression stays Go's from `v3` on. One thing is open, in Go as well: which payload comes out of an operation on two NaNs.

On amd64, Forge's code uses nothing `GOAMD64` does not promise, but for SSE4.1 in a `v1` build, which it asks Go's runtime for first. The minimum and maximum of 64-bit integers need `v2`.

Two checks stand between Forge's code and the binary:

- Forge's own verifier decodes every instruction before Go sees it, and refuses whatever is not on its list: only ALU, load, vector and branch encodings, no call but those of the function, no system instruction or interrupt, no store unless the function writes memory, no access relative to the PC but for the address of a variable the function names, no read or write of a register Go reserves (`x18`, `x26` to `x30` on arm64; `rbp`, `r14`, `r15` and `xmm15` on amd64), no change of the stack pointer, no access relative to it but loads and stores of whole registers inside the declared frame (a kernel has none), no fused multiplication but Go's own, and branches only within the code, to the start of an instruction. On amd64, the code must also return with the upper halves of the AVX registers clear.
- Go's patched compiler then checks some of it again, on its own: every plain instruction is on a list of Go's own, as long as it is said to be, and touches no reserved register; branches stay within the code; loads and stores relative to the stack pointer are apart from the others and inside the frame; and nothing is stored unless the function stores. From its own SSA form of the function, it requires the guards of a kernel: both limits on the register that holds the loop's bound, the length of every slice the function uses and of every bounds check, and a check for overlap between the slice it writes and every other one. For a whole function, it requires that every input is an argument or an address, every result is in the register of its class, and every exit is one of the function's own ways to a panic, with each value that Go's code needs there, and no number made from a pointer is live where a loop yields. An answer that breaks one of these rules sends the whole package to Go's compiler. A function that fuses another number of multiplications than Go's, or that the wrapper cannot hold, stays Go's on its own. `--forge-explain` says why, for both.

In a function with calls, both checks also follow every register, every word of the frame and every pointer slot on all ways through the machine code, each with code of its own. They refuse a register read after a call that left nothing in it, a pointer that outlives a call anywhere but in a slot, a slot that a stack map names and that holds no pointer, an address made from what was read before a call, a call of something else than one of the function's, with other arguments, or one that is missing, and a write barrier without its test or without each of its pointers.

Neither check proves that the code computes what the function does: that rests on the translation and on Forge's optimizer. But for its calls, the code is marked as a point where the goroutine is not preempted: a kernel runs for at most 4096 elements at a time, a whole function for the work of about 65,536 operations.

#### Which functions get Forge's code

Forge's code is larger than Go's, so it is worth having where the time goes. By default, every function Forge can take and that has enough work of its own gets it. These settings choose:

| Setting | Effect |
|---|---|
| `FORGE_GO_PROFILE=<cpu.pprof>` | Only the hot functions of a CPU profile (what `go test -cpuprofile`, `runtime/pprof` and `net/http/pprof` write): the heaviest ones that together have 99% of the samples |
| `go build -pgo=<cpu.pprof>`, `default.pgo` | The same, from the profile the go command already uses. `FORGE_GO_PROFILE=off` keeps it for Go alone |
| `--forge-go-only=<pattern>` | Only the functions that match one of these patterns, whatever a profile says, and however little work they have (`*`: all of them): `Sum*,example.com/m/k.Dot`. `*` is any text; a name may have the package path, the package name (`k.Dot`) or neither. It may be given more than once |

A function the profile or the pattern leaves out counts as `skipped as cold` in the report. A profile that cannot be read, or that has no samples, leaves nothing out, and a note says so. The choice is part of the mark below: another profile or pattern compiles again.

With `-pgo`, Go also inlines hot functions into their callers. Forge compiles the loop where it stands alone, as a function, and not the copy that was inlined: mark a kernel `//go:noinline` when the report says it has Forge's code and the program is no faster.

#### Rust and C behind cgo

A static or shared library that Forge compiled from Rust and C links into a Go program through cgo like any other, in any mode:

```sh
# crate-type = ["staticlib"], and lto = "fat" in the release profile
CC="forge cc" RUSTFLAGS="-Zcodegen-backend=/path/to/librustc_codegen_forge.so" cargo build --release
CGO_ENABLED=1 CGO_LDFLAGS="-L$PWD/target/release -lkernels" forge go build ./cmd/app
```

cgo, the calls in both directions and the linker stay Go's and the system's. Whole-program optimization ends at the library: Forge optimizes the Rust in it as one program, and inlines C into it when the library is shared (`cdylib`); in a static one, the C stays in objects of its own in the archive. No Go function is inlined into the library, or the other way around, so every call costs what a cgo call costs.

#### What stays Go's, and the cache

Some compiles stay Go's alone: `-race`, `-msan`, `-asan`, `-N`, coverage, `-d=checkptr`, the standard library and the runtime, shared libraries, and those of another Go version than the patched compiler's (when `GOTOOLCHAIN` or a nested `go` switches). Go's compiler also compiles the whole package again, alone, when the patched compiler does not start, crashes or reports an error, when Forge's helper fails, and when Go's side refuses an answer of Forge's. So a package with errors is compiled twice, and the errors and the exit code are those of Go's own compiler.

Forge mode adds a mark to `-gcflags` that names the patched compiler, the `forge` binary, the protocol, the choice of functions and the `FORGE_*` settings that change the code (such as `FORGE_VECTORIZE` or `FORGE_OPT_DISABLE`), so the go command's action IDs differ: `cache` and `forge` builds never take each other's packages, and a new Go, overlay, `forge` binary or setting compiles again.

`--forge-explain` adds, per compile and per function, what Forge compiled (`general` is a whole function, the other kinds are kernels) and why the rest stayed Go's (`compiles with Go's alone` counts compiles that had the mark and stayed Go's, such as `-race` ones):

```text
forge go: mode forge: Go's compiler for go1.27.5 with Forge's code generation
forge go: codegen: 2 compiles with Forge's code generation, 0 with Go's alone
forge go: codegen: 10 functions matched a shape, 9 verified and emitted (general 9), 0 skipped as cold, 1 rejected (general: code check: an address without a pointer, at instruction 31 1)
forge go: codegen: 118 functions left to Go (too little work 46, closure 32, generic or dupok 27, wrapper 6, a go statement 3, others 4), 0 stock fallbacks
```

## `forge store`

The store (`~/.forge/store` by default) holds one file per distinct content (`v2/blobs/<blake3>`) and one manifest per compiled unit. The active store root is resolved in order from:

1. `FORGE_STORE` (when non-empty)
2. Longest directory prefix match in `[store.projects]` in `$FORGE_HOME/config.toml` (keys are matched lexically as written after `~/` expansion; `forge store config set --project` canonicalizes keys when writing them)
3. `[store] path` in `$FORGE_HOME/config.toml`
4. Default `$FORGE_HOME/store`

Leading `~/` expands against the user's home directory, and relative paths in `$FORGE_HOME/config.toml` resolve against `$FORGE_HOME`. Repository-local `.forge/config.toml` files are intentionally ignored (see [Security](security.md#store-configuration)).

| Command | Effect |
|---|---|
| `forge store status` | Size, units, source, cross-filesystem check, space saved, the size and limit of the [Blood databases](blood.md#disk-space), and the size of the legacy `v1/` directories an older Forge left (the default subcommand) |
| `forge store gc [--older-than AGE] [--max-size N[K\|M\|G]] [--all] [--lock-timeout SECS]` | Drop units unused for 30 days (or `AGE`: a number of days, or `12h`, `2w`, `1.5d` for hours, weeks or days), or above `--max-size` (default: `[store] max_size`, if set) the least recently used binaries, test harnesses and other final links first, then the least recently used of the rest, then unreferenced files. Also prunes the C/C++ object cache and idle entries in `$FORGE_HOME/cache/swift-modules` and `$FORGE_HOME/cache/zig-queries`, removes the [Blood databases](blood.md#disk-space) that no build uses after 14 days (or a shorter `AGE`) or above `--max-size` (default: 10 GiB), empties the quarantine by age (and counts it toward `--max-size`, evicting quarantined files with the other non-final-link entries in least-recently-used order), and reclaims the legacy `v1/` directories of the store and the C/C++ object cache whatever the options, all but the files changed in the last hour, which an older Forge still running may be writing |
| `forge store verify [--dry-run]` | Rehash every file and quarantine what is damaged or tampered with. See [Security](security.md#store-integrity) |
| `forge store explain PACKAGE[@VERSION]` | List the stored variants of a package and how each differs from the newest. See [Why units miss the store](#why-units-miss-the-store) |
| `forge store path` | Print the active store's location |
| `forge store config` | Print the active store root, its source, and `$FORGE_HOME/config.toml` |
| `forge store config set <PATH>` | Set `[store] path` globally in `$FORGE_HOME/config.toml` |
| `forge store config set --project [DIR] <PATH>` | Set a per-project store override in `[store.projects]` (`DIR` defaults to `.`) |
| `forge store config unset [--project [DIR]]` | Remove the global or per-project store override |
| `forge store config set --max-size N[K\|M\|G]` | Set `[store] max_size`: after a build that compiled anything, a store (or C/C++ object cache) above that size is collected in the background down to 90% of it, in `forge store gc --max-size` order (incremental packs first, then final links, then least recently used first), at most once every 5 minutes; also replaces the 10 GiB limit of the [Blood databases](blood.md#disk-space); the legacy `v1/` directories are reclaimed then too, as by `forge store gc`, whatever the size. The collection never waits for a build, and a build never waits for it: a unit compiled while a collection runs is not stored. The Blood databases are the exception: both wait at most two seconds for another process that chooses which ones to remove |
| `forge store config unset --max-size` | Remove `[store] max_size` |
| `forge store config set incr-max-size N[K\|M\|G]` | Set `[store] incr_max_size`: LRU budget for zstd workspace incremental packs in `v2/incr-packs/` (default: 384 MiB; `0` disables incremental pack caching). Packs above the budget are LRU-evicted down to 85% without evicting compiled units in `v2/units/` or `v2/blobs/` |
| `forge store config get incr-max-size` | Print the active incremental session pack LRU budget and its source (`env`, `config`, or `default`) |
| `forge store config unset incr-max-size` | Reset `[store] incr_max_size` to the default (384 MiB) |
| `forge store s3 check` | Verify `[store.s3]` / `FORGE_STORE_S3_*` config, credentials, bucket connectivity, and missing-key `404` behavior (`s3:ListBucket`) |

Manual `forge store gc` waits indefinitely for the store lock by default.
Use `--lock-timeout 0` to fail immediately if busy, or `--lock-timeout=5`
to wait up to five seconds per store (the build store and, on Unix, the
C/C++ cache and the Blood databases). A busy lock or timeout exits with
status 1. This limits lock waiting, not collection time, and does not undo
work already completed.
Automatic collection still skips a busy store without waiting, except for the
Blood databases: it and `forge blood` builds wait at most two seconds for
another process that chooses which ones to remove.

### Remote S3-compatible cache (L2)

Forge can layer an S3-compatible bucket behind the local L1 store (AWS S3, Cloudflare R2, MinIO, Tigris, Garage, Wasabi, Backblaze B2, DigitalOcean Spaces, Ceph RGW, LocalStack) using an embedded `object_store` + `rustls` (backed by `aws-lc-rs`) client and statically linked `zstd`. It has no system `curl` or `openssl-sys` runtime dependency (100% self-contained runtime binary), with HTTP/2 keep-alive, automatic retries on `429`/`503`, size-aware operation timeouts, and multipart uploads for large blobs. Local L1 is always checked first with zero network or async runtime overhead; on an L1 miss, Forge queries S3 for the Zstandard-compressed (level 3) unit manifest (`<prefix>/v2/units/<aa>/<unit_key>.json.zst`), streams missing blobs (`<prefix>/v2/blobs/<aa>/<blob_blake3>.zst`) to staged files on disk while verifying every blob's BLAKE3 digest before publishing into local L1, and restores outputs normally. After a local compile, Forge checks each blob with `HEAD` and uploads missing blobs (up to 512 MiB) before the unit manifest so concurrent readers never observe incomplete manifests. Any network, TLS, auth, or remote error fails open to local compilation.

By default, up to eight workers upload units in the background while Cargo builds dependent crates. Workers share each blob upload within the build. Every manifest waits for all its blobs to be available. Once Cargo finishes, Forge releases its scheduler allocation and waits for pending uploads before printing the summary.

The queue belongs to one build. A crash or forced termination can leave completed units only in the local store and pending tickets on disk. A later build does not replay those tickets. Set `FORGE_STORE_S3_SYNC_UPLOAD=1` to make each compiler wrapper wait for its own upload attempt before returning to Cargo. This can delay dependent crates. In either mode, an S3 failure leaves the local build usable.

**Scope and semantics:**
- **Non-link units only (`rlib`, `lib`, `rmeta`).** Only library/metadata compilation units are fetched from or uploaded to S3. Host-linked artifacts (executables, test binaries, `dylib`/`cdylib`/`staticlib`, proc-macros, and build scripts) stay in local L1 because system libraries, glibc, and SDKs are keyed by path rather than content. Units built with `-C target-cpu=native` also skip S3 fetch and upload.
- **Manifest keying (`k1`).** Remote unit manifests are keyed by `k1` (`<prefix>/v2/units/<aa>/<k1>.json.zst`), so last writer wins across branches with identical `k1` (same flags and dependencies) and different `k2` (different source files); a mismatched `k2` is rejected on fetch and compiles locally.
- **Compile-time `env!()` / `option_env!()`.** Values read at compile time via `env!()` or `option_env!()` are recorded in unit manifests and embedded in `.rlib` metadata uploaded to the shared bucket.
- **Required IAM permissions.** All principals (both read-only and read-write) require `s3:ListBucket` in addition to `s3:GetObject` (and `s3:PutObject` for writers) so nonexistent keys return HTTP `404` rather than `403`. Run `forge store s3 check` to probe both the bucket and a missing key.
- **Rust installations.** Two machines whose rustup installations have the same files can share libraries, whatever the names of the installations (`stable`, `1.101.0`). Not everything is shared:
  - An installation with `rust-src` or `rustc-dev` (which installs the compiler's sources) shares nothing with one that has another path, even if both have the component. Nor does an installation that is not rustup's.
  - Each machine links its own proc-macros. A crate that uses one, and the crates above it, are shared only if both machines have the same key for the proc-macro and wrote the same bytes. On macOS the bytes differ when the proc-macro has debug information, which names the installation.
  - `llvm-tools` on one side only (`forge setup` installs it) changes the keys of links, not those of libraries. A proc-macro is a link, so the crates that use one, and those above them, can be compiled again, even in release and with the same proc-macro bytes. The other libraries are shared.
  - Units uploaded by earlier versions only serve the same path of rustc, and what is compiled on top of them stays under that path. A build stops looking for them after eight units in a row that S3 does not have under the earlier keys, and then compiles even those it has.

  See the [engineering notes](engineering-notes.md) for what is compared.
- **Offline mode.** `--offline`, `--frozen`, `CARGO_NET_OFFLINE=true`, and `FORGE_OFFLINE=1` disable S3 remote cache access cleanly.

Configure under `[store.s3]` in `$FORGE_HOME/config.toml` (never put credentials in `config.toml`; pass them via environment variables or the standard AWS credential chain):

```toml
[store.s3]
bucket = "my-forge-cache"
region = "auto"                                        # or AWS region (default: AWS_REGION / us-east-1)
endpoint = "https://<account>.r2.cloudflarestorage.com" # optional; defaults to AWS S3
prefix = "ci/forge"                                    # optional key prefix
path_style = true                                      # default: true when endpoint is set or AWS bucket contains `.`, false otherwise
read_only = false                                      # default: false (always read-only without credentials)
allow_http = false                                     # default: false (loopback HTTP allowed for local dev)
timeout_secs = 30                                      # default: 30 (valid range: 1..=600; per-chunk stall timeout + base of size-aware total timeout)
```

Environment variables override `config.toml`: `FORGE_STORE_S3_BUCKET`, `FORGE_STORE_S3_REGION`, `FORGE_STORE_S3_ENDPOINT`, `FORGE_STORE_S3_PREFIX`, `FORGE_STORE_S3_PATH_STYLE`, `FORGE_STORE_S3_READ_ONLY`, `FORGE_STORE_S3_ALLOW_HTTP`, `FORGE_STORE_S3_TIMEOUT_SECS`. Explicit `FORGE_STORE_S3_ACCESS_KEY_ID` / `FORGE_STORE_S3_SECRET_ACCESS_KEY` / `FORGE_STORE_S3_SESSION_TOKEN` credentials take precedence; otherwise Forge falls back to `AWS_*` env vars, WebIdentity OIDC (`AWS_WEB_IDENTITY_TOKEN_FILE` + `AWS_ROLE_ARN`), ECS/EKS container credentials, static key profiles in `~/.aws/credentials` (`AWS_PROFILE`; for SSO, assume-role, or `credential_process`, export credentials via `aws configure export-credentials` or `AWS_*` env vars), opt-in EC2 IMDS (probed only when `AWS_EC2_METADATA_DISABLED=false`, `AWS_METADATA_ENDPOINT`, or `AWS_EXECUTION_ENV` is set so developer laptops are not probed by default), or unsigned public-read (`read_only`) when unauthenticated. Run `forge store s3 check` to verify connectivity and permissions. See [Security](security.md#remote-s3-cache-trust-boundary).

### Why units miss the store

Key records are opt-in. A build with `--explain-misses` (or `FORGE_EXPLAIN_MISSES=1`, for every build of a shell or CI job) keeps, with every unit it stores, what went into the unit's key, input by input, and records the units it takes from the store that have no record yet (also those it takes from the S3 remote cache into the local store; records are never uploaded). Without the option a build hashes no key a second time and writes no record. Records live in `v2/keys/`: `forge store status` counts them with the manifests, and `gc` (including `--max-size`) removes a record with the last unit stored under its key. Only settings show their values (`-C opt-level`, `--target`, features, cfgs); paths, linker arguments and environment variables are recorded as digests. The build also compares every unit it compiles with the closest stored unit of the same package version, crate and root source file, and ends with the dimensions they differ in, most common first:

```text
forge: 0 units from the store, 21 compiled (21 added to the store)
forge: why 21 units were compiled (--explain-misses):
forge:     20  codegen flags: added -C target-cpu=native
forge:      2  build script output: OUT_DIR changed
forge:      2  target cfg: CARGO_CFG_TARGET_FEATURE changed
forge:      1  nothing stored to compare with: app-b 0.1.0
forge: hint: key records are kept only for the units a build with --explain-misses (or FORGE_EXPLAIN_MISSES=1) stores or takes from the store: build once with it where the other units were stored
```

A unit counts under every dimension it differs in, except the ones that follow from other units: `only dependencies differ` means a crate below it was compiled differently, and `metadata` (Cargo's hash, `OUT_DIR`'s path) is never counted on its own. Three explanations of `toolchain` mean that `rustc -vV` prints the same for both builds, which does not prove that the two compilers are the same. `files of rustc's installation changed`: another standard library or component, for example, at the same path or not. `rustc path or launcher changed`: rustc has another path or is started another way (a wrapper script, for example), and both keys hold the path (see "Rust installations" above for when they do). `rustc's installation, path or environment may have changed`: one key holds the path, the other the contents of the installation. `rustc changed` means that the output differs, or that the stored unit was recorded by a Forge version that did not keep it. `nothing stored to compare with` means no unit of that package version and target is stored with a record: the units were stored by builds without `--explain-misses`. Build once with the option in the checkout that stored them (it records the units it reuses), and later misses are explained. `sources or env!() values` means the same key with other sources; `not stored` gives the reason a unit could not be stored. With `FORGE_VERBOSE=1`, each unit's explanation is printed as well. `forge store explain` says the same when a package has no record. A store can be shared with other users, so the explanation and `forge store explain` print control characters, Unicode direction overrides and line separators from records escaped (`\u{1b}`), never as terminal escape sequences or reordered text.

Forge identifies impure proc-macros without a list of crate names or extra configuration. It scans compiled proc-macro dylibs (Mach-O, ELF and PE) for network and socket imports, filesystem mutation imports and Rust `std::fs` symbols that write, create, rename or remove files. When compiling a unit that loads a proc-macro directly, Forge also watches non-Cargo subdirectories of `target/` for untracked writes. Such a write prevents storing that compilation only. Forge tracks impure macros through re-exports in `.forge-ids/<artifact>.impure-macro` sidecars.

A unit that expands an impure macro must run again on every build, including calls through a re-export, another macro, a derive or an attribute. If the macro is only a dependency, the dylib guard lets Forge store the unit when it can prove that no impure macro ran. The guard covers Forge code generation outside wasm32. On **nightly**, `forge check` and `forge clippy` also use the plugin for otherwise cacheable metadata-only units with an impure macro in reach. The plugin delegates to LLVM, including when a profile explicitly selects `-Zcodegen-backend=llvm`. Cached Clippy diagnostics are replayed on a hit.

On **stable**, Forge never sets `RUSTC_BOOTSTRAP` for metadata-only units of `forge check` or `forge clippy`. These units bypass the store when they depend on an impure macro. The same applies on nightly with `--llvm`, `RUSTC_BOOTSTRAP=-1`, a non-LLVM backend selected explicitly or an unavailable plugin. LLVM and wasm32 code generation also bypass the store in this case. Incremental code generation keeps its existing cache restrictions.

Pure proc-macros, the impure proc-macro crate itself and unrelated dependencies can still hit the shared store. This includes read-only manifest readers and macros that spawn read-only subprocesses, even under forwarded third-party `cargo-*` commands.

On Unix, when a reflink clone fails with `EXDEV` because the store and `target/` are on different filesystems, Forge falls back to copying and emits a once-per-build note pointing to `forge store config set --project <path>`. `forge doctor` and `forge store status` also check for a cross-filesystem mismatch. On Linux, the subvolumes of one btrfs filesystem (often `/` and `/home`) are not a mismatch: Forge clones files between them. Both commands try a clone to find out. If a directory takes no file to try it with (another user's, or a read-only mount), they report nothing between two btrfs directories. Hardlinks cannot leave a subvolume, so `FORGE_STORE_LINK_MODE=hardlink` still copies there and keeps the warning.

On Unix without `ccache` on `PATH` (or with `FORGE_NATIVE_CACHE=1`), Forge caches C/C++ and assembly objects from build scripts in `$FORGE_HOME/native-cache`. For cached `-c` compiles (when the compiler supports `-ffile-prefix-map` and no prefix-map or coverage/profile flag is passed), Forge passes `-ffile-prefix-map=<target_dir>/=/forge-target/` so generated files under `target/` are shared across worktrees; workspace C/C++ files keep their real paths, and pass-through compiles (links, sanitizers, coverage/profiling) run unchanged. To debug generated files under `target/`, map `/forge-target` back to `<target_dir>` in your debugger (for example `settings set target.source-map /forge-target <target_dir>` in `lldb` or `set substitute-path /forge-target <target_dir>` in `gdb`).

With `--explain-misses`, the native summary separates direct hits, hits after preprocessing, rejected keys and their reasons, capability probes, C/C++ compilations, and assembly. Raw assembly hits count only assembly without preprocessing. Reuse of `.S` and `-x assembler-with-cpp` appears under direct or preprocessed hits. A rejected key can still cause a real compilation. The original C/C++ totals cover object cache lookups only. The restore breakdown counts bytes by hardlink, copy and reflink. Set `FORGE_VERBOSE=1` as well to see the method and byte count for each restored file.

#### Zig builds from Cargo scripts

On Unix, Forge can keep a disposable `zig build --cache-dir` under `$FORGE_HOME/native-cache/zig` when a Cargo script would put it in `OUT_DIR` or the Cargo target directory. Forge also recognizes a disposable global cache. The build script still runs, and the script's installation stays at its requested `--prefix`. Explicit `ZIG`, custom launchers, unrecognized commands and existing cache directories keep their normal behavior. Set `FORGE_NATIVE_CACHE=0`, `FORGE_NO_CACHE=1` or `--no-store` to opt out.

Each private working cache is locked per invocation, checkout, inputs and toolchain. Zig executes arbitrary build logic and checks its own dependency graph. For generated checkouts with Zig 0.17.0, Forge can refresh inode and time hints for verified, byte-identical absolute file inputs. It leaves Zig's content digests intact.

Forge can restore an entire quiet installation for a limited set of declarative recipes, including literal file installs and a self-contained Zig static library with a baseline CPU. Scripts with external commands, additional packages, C imports or other unverified inputs run through Zig. Forge verifies the cached inventory and stages the installation beside the requested prefix before publishing it. Existing prefixes are left to Zig.

Inactive Zig entries are trimmed after use to 4 GiB and 14 days. `forge store gc` also collects these entries, with a separate size budget, and skips active writers. `forge store gc --all` removes idle entries.

### Caching the store between CI runs

CI runners start empty, so a cold build gets no store hits. Keeping the store between runs with [`actions/cache`](https://github.com/actions/cache) is what lets CI reuse compiled units. Cache the store root, not `target/`: the store already deduplicates every output, and a restored `target/` would be much larger and staler.

The `[store.s3]` remote cache (see `forge store` above) also shares compiled units between runners, but it uploads only non-link units (`rlib`, `lib`, `rmeta`). `actions/cache` needs no bucket and preserves the whole local store, including final links such as binaries and test harnesses; the two compose.

Cache what `forge store path` prints: `$FORGE_HOME/store` by default (`~/.forge/store`), or the `FORGE_STORE` / `[store] path` override. Do not cache all of `$FORGE_HOME`: the plugins, toolchain markers and `config.toml` beside the store are toolchain-specific and cheap to reinstall.

```yaml
env:
  FORGE_VERSION: v0.2.0 # the release install.sh installs; also part of the cache key

steps:
  # After forge is installed, before the build. Every run restores.
  - name: Restore the Forge store
    id: forge-store
    uses: actions/cache/restore@v4
    with:
      path: ~/.forge/store # the output of `forge store path`; adjust if FORGE_HOME/FORGE_STORE is set
      key: forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-${{ github.run_id }}-${{ github.run_attempt }}
      restore-keys: |
        forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-${{ hashFiles('Cargo.lock', 'rust-toolchain.toml') }}-
        forge-store-${{ env.FORGE_VERSION }}-${{ runner.os }}-${{ runner.arch }}-

  # ... build and test ...

  # Only trusted runs save: pushes to the default branch, never pull requests.
  - name: Trim the Forge store
    if: github.ref == 'refs/heads/main'
    run: forge store gc --max-size 2G
  - name: Save the Forge store
    if: github.ref == 'refs/heads/main'
    uses: actions/cache/save@v4
    with:
      path: ~/.forge/store
      key: ${{ steps.forge-store.outputs.cache-primary-key }}
```

Restore and save are separate steps on purpose. A single `actions/cache` step saves from every run that uses it, pull requests included, and a later run would then restore a store that untrusted code wrote. `actions/cache/restore` runs everywhere, and `actions/cache/save` only behind `if: github.ref == 'refs/heads/main'` (use your default branch), as this repository's own CI does. Pull requests still read `main`'s store; they just never write one.

- **`FORGE_VERSION`** starts a new lineage when you upgrade Forge, as the toolchain does: a store written by another release can hold units the new one never reuses, which would only take space. Pin the release in `FORGE_VERSION` (which `install.sh` reads) rather than `latest`, or the key cannot tell releases apart.
- **OS and architecture** are in the key because cache archives are not shared across operating systems by default (`enableCrossOsArchive` is off) and a store's units are for one host and target; restoring another OS's store would only waste space.
- **`hashFiles`** starts a new lineage when `Cargo.lock` or the pinned toolchain changes, instead of evicting the entries the new build needs; the second `restore-key` still falls back to the older cache.
- **`github.run_id` and `github.run_attempt`** because a cache entry is immutable: once a key is saved, later runs can only read it, so without a per-run suffix the store would freeze at its first save. A re-run keeps `run_id` but has a new `run_attempt`. Each saving run stores a new snapshot, and GitHub evicts the least recently used one when the repository limit is reached (10 GB by default).

A restored entry is always consistent: blobs are named by the BLAKE3 digest of their content and manifests record the digest and size of every output, so a stale or partial cache is either reused exactly or ignored (see [Security](security.md#store-integrity)). BLAKE3 detects corruption, not forgery: manifests are unsigned and trust relies on the store being private, so save the store only from trusted runs, as the example does, and never from `pull_request_target` or jobs that run untrusted pull-request code. Consistency is what makes `restore-keys` and an older cache usable. Caches are scoped to a branch, and a run can also restore the default branch's entries, so every pull request starts from `main`'s latest store.

`forge store gc` drops units unused for 30 days (or `--older-than DAYS`), or above `--max-size` the least recently used final links (binaries, test harnesses) first and then the other units in least-recently-used order, then unreferenced files; it also prunes the C/C++ object cache, empties the quarantine by age and reclaims legacy `v1/` entries. Run it right before the save step, which is the state that is uploaded; both steps run only for a successful job, as neither condition uses `always()`. Leave `[store] max_size` unset in these jobs: a build above it starts a background collection that can race with the cache save; the explicit `forge store gc --max-size` is deterministic. Choose `--max-size` below the repository limit divided by the number of saved lineages (or keep the 30-day default), and never use `--all` in CI (it also clears `v2/stats.log`).

Keep the store on the same filesystem as `target/`: across filesystems Forge copies instead of cloning (the `EXDEV` note above). On Linux and macOS hosted runners the default `~/.forge/store` and the workspace share one filesystem; on Windows hosted runners the workspace is on `D:` while the home directory is on `C:`, and NTFS does not support reflinks, so Forge copies there. Windows support is experimental: Windows jobs also need `FORGE_EXPERIMENTAL_WINDOWS=1` (see [Cross-compilation](cross-compilation.md)). The C/C++ object cache (`$FORGE_HOME/native-cache`) is separate from the store; cache it too only if build scripts compile C/C++, and `forge store gc` prunes it as well.

On Unix, `forge c++` can keep a preamble per source, working directory and compiler configuration. On macOS, multi-source builds and Hub can also share precompiled headers for common includes. Both use `$FORGE_HOME/native-cache/pch`. `forge store gc` leaves these headers in place and excludes them from its size limit. To reclaim the space, remove the directory when no builds are running. Forge rebuilds the headers as needed.

## `forge worktree seed`

On Unix, `forge build`, `forge check`, `forge test` and `forge run` automatically seed a linked Git worktree from the main checkout's `target/`. Forge fills only missing or empty profile directories for the requested build. For example, a first `--release` build can reuse dependencies even if you have already built the debug profile.

```sh
git worktree add ../feature && cd ../feature
forge build                       # automatically reuse eligible dependencies
```

If seeding fails, Cargo still runs. Set `FORGE_VERBOSE=1` for a summary or an error message. Set `FORGE_AUTO_SEED=0` to skip automatic seeding.

To seed all profiles before the first build, run `forge worktree seed [FROM]` in the new worktree. The source defaults to the main checkout. To choose another source, run `forge worktree seed ../other-checkout`. The explicit command requires an absent or empty `target/` unless you pass `--force` to replace it.

Both modes reuse Cargo fingerprints and build script results only for eligible registry and Git dependencies. Cargo checks workspace crates and path dependencies in the new checkout.

Forge tries copy-on-write clones first. When cloning is unavailable, non-root users on the same filesystem can share immutable `.rlib`, `.forge-lto` and `.forge-c-ir` files through hardlinks. **The linked files become read-only (`0444`) in both the source and destination checkouts.** Forge copies the remaining files. Set `FORGE_STORE_LINK_MODE=copy` to force separate copies and leave source permissions unchanged.

If the source build stored portable incremental sessions, seeding also works for a workspace with no external dependencies. The seed contains small references to the shared store. An unchanged crate can hit the store and defer loading its session until the first edit. A crate edited before the first build can start from its snapshot, in a private incremental directory. Set `FORGE_VERBOSE=1` on the build to see `incr-pack` restores. Missing or incompatible snapshots leave the build cold.

If rustc crashes on a restored session, Forge removes it from this checkout and says so. By default the build goes on, in the same Cargo run: LLVM compiles that crate in that build only, or rustc runs once more on it without the session. The second is for host code, for crates LLVM compiles anyway, and for executables, `cdylib`s and other linked crates in a release build, where LLVM cannot take over halfway. For the build that restores a session, dependent crates wait until rustc finishes successfully before using its metadata.

With `--llvm`, the crash fails the build. With `--no-llvm-fallback`, the same rule applies with one exception. If the crate loads a proc macro compiled by Forge and rustc crashes before macro expansion finishes, Forge can retry once without the session, using the same backend. The build continues if that succeeds.

After a failed build, the next build compiles the crate without the removed session. If, before that next build, the crate's sources go back to what the store has, the hit brings the session back, and the edit after it can crash once more. If Forge cannot remove the session, for example from a read-only directory, a build that fails says so, and the next one can crash on it again.

A snapshot only serves a crate whose own sources changed. Its key covers everything else, including the contents of the crates it depends on. If `app` uses `mid` and `mid` uses `a`, an edit in `a` before the first build lets `a` start from its snapshot. The rebuilt `a` normally has other contents, even for a change in one function body, so `mid` and `app` compile cold in that build. Later edits in a checkout use that checkout's own sessions. They stay there: another worktree starts from the sessions of the last portable build, not from the latest edits.

## `forge cache doctor`

On Linux and macOS, inspect the current Cargo workspace or pass one or more
workspace roots. Use the same roots for the preview and the cleanup.

```sh
forge cache doctor
forge cache doctor --workspace demo --workspace next --max-size 8G --workspace-max-size 5G
forge cache doctor --workspace demo --workspace next --max-size 8G --workspace-max-size 5G --apply
```

The report separates local `target/[<triple>/]<profile>/incremental` trees
from the shared stores selected by Forge's usual project and environment
settings. It also lists Git worktrees marked prunable. A worktree record
never authorizes scanning or deleting its contents. The doctor asks Cargo
which workspace a directory belongs to, so in an excluded package it inspects
that package and not the workspace around it. When Cargo cannot tell, for
example for a package that its workspace neither lists nor excludes, the
doctor stops. It also stops when it finds no installed toolchain to ask, or
when `FORGE_CARGO` or `FORGE_RUSTC` does not work. It never installs one, nor
missing components or targets, whatever the version of rustup. Use real
workspace roots without symlinks or `..`. A member
crate is rejected as an explicit root. The doctor resolves links to report-only stores, but refuses configured
Cargo target or build directories, linked targets and uncertain configuration.
Other `forge cache` commands still go to Cargo plugins.

**Reading the numbers.** Logical bytes come from file lengths. Hard links
count once across the report, with shared stores counted first. Allocated
bytes estimate physical use from filesystem block counts. Copy-on-write
clones can share blocks and snapshots can retain them. Available space is
the filesystem's current headroom and can repeat across rows on the same
volume. The removal estimate excludes blocks with other hard links. For
example, removing a session's `metadata.rmeta` leaves the linked crate
output intact, and so does removing an object that rustc keeps. If both links
of the metadata appear in the measured trees, the session
stays protected to avoid claiming the same bytes twice. A busy profile
is measured on a best-effort basis. Vanished entries, symbolic links and
special files can be skipped.

**Choosing a budget.** Both limits are off by default and apply only to this
invocation. Sizes use bytes or decimal K, M and G. A zero limit selects all
eligible sessions. The doctor first plans enough removals for each workspace
to meet `--workspace-max-size`, then applies `--max-size` across the selected
workspaces. Each pass takes the least recently used sessions first, using
the latest session modification or file access/modification time. The
doctor ignores access times on `metadata.rmeta` because verification reads
that file. Access times can be approximate or disabled. The
default is a dry run. Every value can follow a space or an equals sign
(`--max-size=8G`, `--workspace=demo`). Only `--apply` with a limit can delete
anything. It exits unsuccessfully when protected data keeps usage above a
limit. Doctors that run at the same time on one workspace take turns. One
that has waited for 30 seconds goes on, and can report the other's locks as
a busy profile. Before `--apply` reports an unmet budget it measures again,
so data that something else removed in the meantime does not count.

**Session ownership.** Forge records an extended attribute when installing
a fresh or restored session. On a warm edit, the matching Forge backend
reports the directory identity while rustc holds its working lock. After
successful compilation the wrapper verifies that identity on the finalized
session. Check-only compilations skip code generation. For those, the wrapper
requires a new session linked to the newly emitted metadata for that unit.

The doctor rechecks the receipt, Cargo profile locks and rustc session lock
before removing individual files. It leaves lock files in place. Only two
kinds of files can have other hard links. `metadata.rmeta` can have one. An
object can have those that rustc keeps next to the crate's outputs, as it does
on macOS for debuggers (`split-debuginfo = "unpacked"`). The doctor must find
every one of them there, and leaves them in place. Sessions without proof stay
protected, and can keep a budget unmet. The report groups them by reason, with
one example each:

- Old unmarked sessions, direct rustc builds, check-only binaries without
  linked metadata, and filesystems without extended attribute support.
- Sessions of an excluded package. The doctor reports them, but builds do not
  mark them yet.
- The unfinished `-working` session that a failed compile leaves behind. rustc
  removes it after a later successful compile of the same crate, once it is
  10 seconds old. Until then it does not protect the crate's other sessions,
  provided its rustc lock is free. A lock that is held or missing protects them
  all.
- Most sessions after warm builds with Rust 1.99. It keeps the previous
  session and links its files into the next one, so neither is the only owner.
  Removing one of them would also invalidate the other's record. Rust 1.100
  and later do not link sessions.

No build automatically enforces these limits. Use
[`forge store gc`](#forge-store) for the separate shared store.

## `forge du`

```sh
forge du [DIR]
```

Shows the real disk use of a target directory. Plain `du` counts every clone as a full copy. On macOS, `forge du` asks APFS how many bytes each file owns exclusively; on Linux, it uses FIEMAP to distinguish shared extents from private ones. On Unix filesystems that cannot report shared blocks, it says so and counts their allocated blocks as exclusive.

## `forge install`

`forge install --path DIR` runs `forge build --release` and copies the binaries into `<root>/bin`. It reuses the project's lockfile, target directory and store, so installing a project that is already built compiles nothing. `.crates.toml` and `.crates2.json` are written exactly as Cargo writes them, so `cargo install --list` and `cargo uninstall` keep working.

When the package and caller discover different Cargo configuration files, or when using `-C DIR`, Forge delegates a plain path install to Cargo to preserve the package's settings and caller-relative paths. If the workspace has a `Cargo.lock`, Forge adds `--locked` to keep the pinned versions.

Any other form (`forge install <crate>`, `--git`, ...) is Cargo's own `install`, run with the Forge backend and the store. `FORGE_CARGO_INSTALL=1` forces that path.

## `forge setup`

```sh
forge setup                    # the plugin it finds, or else this release's backend from GitHub
forge setup --backend PATH...  # these plugins (never downloads)
forge setup --download         # this release's backend from GitHub, even if a plugin is installed
forge setup --version v0.2.0   # that release's backend (`nightly` for the latest nightly)
forge setup --no-download      # never download (also --offline, or FORGE_OFFLINE=1)
```

Installs one or more plugins and the `forge` binary under `~/.forge` (or `FORGE_HOME`) and records the rustc toolchain each plugin was built for. Additional plugins for other toolchains are stored under `~/.forge/backend/<toolchain>/`. It refuses to install a plugin that other users could replace, unless `FORGE_ALLOW_UNTRUSTED_BACKEND=1` is set.

Without `--backend`, it installs the plugin built next to `forge`, the ones in its release's `backend/` directory, or the ones already in `~/.forge`. When there is none, as after a tool manager (`mise`, `ubi`, ...) installed the `forge` binary alone, it downloads the backend of the release `forge` was built from (`forge --forge-version`). That is the archive `install.sh` downloads, `forge-<tag>-<target>.tar.gz`. Before downloading the archive, `forge setup` checks the release's OpenSSH signature of `SHA256SUMS.txt` (`SHA256SUMS.txt.sig`, made with the key in [`keys/allowed_signers`](../keys/allowed_signers), see [SECURITY.md](../SECURITY.md)), then checks the archive against the SHA-256 that file lists. It refuses a release without a good signature. Nightly releases are unsigned, so only their SHA-256 is checked, and a nightly `forge` only takes the backend of the nightly built from its own commit. If the rustc toolchain of the primary plugin is missing, `forge setup` installs it with rustup, as `install.sh` does. The archive is unpacked in a private directory of `FORGE_HOME` that is removed afterwards. Only its plugins and `manifest.json` are installed, never its `forge`. A build from source (the `dev` channel) has no release to match: build the plugin, or name a release with `--version`. `FORGE_REPO` (default `0xtlt/forge`) points at another repository.

## `forge doctor`

Checks the installation and prints one `pass`, `warn` or `FAIL` line per check, with the fix below it. It checks: `forge` on `PATH`, the toolchain a build here would use (and the project's `rust-toolchain.toml`), the plugin and whether it matches that rustc, the C/C++ object cache (`ccache` or the built-in one), the linker on Linux, the store, and on Windows `FORGE_EXPERIMENTAL_WINDOWS=1`. Exits 1 when a check fails. Warnings do not count.

## `forge self-update`

```sh
forge self-update                    # the latest stable release
forge self-update --version v0.1.0   # that release (`0.1.0` works too)
forge self-update --nightly          # latest nightly pre-release from `main`
forge self-update --check            # installed vs available version; changes nothing
forge self-update --force            # reinstall even if that version is installed
forge --version                      # Forge's version, then the version of the cargo it wraps
forge --forge-version                # Forge's version, commit, release channel, pinned toolchain and host
```

Downloads `forge-<tag>-<target>.tar.gz` and `SHA256SUMS.txt` from the GitHub release with `curl`, refuses the archive unless its SHA-256 matches, unpacks it with `tar` inside `FORGE_HOME` (default `~/.forge`), runs the new `forge setup` in the staging directory, then installs the binary, bundled plugins and their generated toolchain markers by atomic renames. A setup failure leaves the installed files in place. If a rename fails, Forge restores the earlier files and reports where any backups that could not be restored were kept. A build running at that moment sees the old file or the new one, never half of one. Upgrading from `v0.1.2` installs the new `forge` binary and the primary `1.101.0` stable plugin in the first pass (`v0.1.2` only installs the top-level plugin before deleting its staging directory); run `forge self-update --force` (or `install.sh`) once afterward if you also want the additional bundled plugins (`1.100.1`, `1.99.1` and `nightly-2026-11-13`). From `v0.1.3` onward, `forge self-update` installs all bundled plugins in a single pass. Prebuilt releases exist for `aarch64-apple-darwin`, `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu` (glibc) and, experimentally, `x86_64-pc-windows-msvc`. On Windows a running `forge.exe` or loaded backend cannot be overwritten, so the old files are renamed into `forge-update-backup-*` first; a backup directory that is still in use is removed by a later update after a day. `FORGE_REPO` (default `0xtlt/forge`) points at another repository.

`--nightly` selects the newest published `nightly-YYYY-MM-DD` prerelease. Same-day builds can add a suffix such as `-a1b2c3d4`. Publication time breaks ties. If there are no dated nightlies, Forge uses the legacy `nightly` prerelease. Pin a specific build with `--version nightly-YYYY-MM-DD` or its full suffixed tag. The installers follow the same rules. Scheduled builds are paused. Manual runs skip unchanged `main` unless forced.

The stable channel compares release tags, the nightly channel compares the commit in the release's `manifest.json`. A build from source reports the `dev` channel, so `forge self-update` always replaces it. When `FORGE_OFFLINE=1` is set, `forge self-update` exits with an error without making any network requests.

## Profile-guided optimization (PGO)

Forge has its own PGO: it needs neither `cargo-pgo` nor `llvm-profdata`. Build with counters, run the program on typical work, then build again with the profile:

```sh
FORGE_PGO_GEN="$PWD/pgo" forge build --release   # 1. a program with counters
./target/release/app typical-input               # 2. writes pgo/*.fprof when it exits
FORGE_PGO_USE="$PWD/pgo" forge build --release   # 3. the optimized program
```

- **What it optimizes:** the order of functions (hot ones next to each other, those that never ran in a cold section), hot/cold splitting (parts of a hot function that never ran move out of it), and inlining (more at hot calls, less at cold ones).
- **Only the program is instrumented.** Proc-macros, build scripts and the libraries only they use get no counters and no profile: they run on the build machine, during the build. `forge build` writes no `.fprof` file, and a build with PGO takes these crates from the store like any other build. The toolchain's std is not compiled by Forge, so most of it has no counters either (see `FORGE_BUILD_STD`).
- **Use an absolute path for `FORGE_PGO_GEN`.** It is stored in the program, which resolves a relative one from the directory it runs in. To write somewhere else without building again, run the program with `FORGE_PGO_GEN_OUT=<dir>`. The program creates the directory, but not its parents.
- **Profiles add up.** Each run writes new files, and `FORGE_PGO_USE` merges all those of the directory. Delete the old ones before you train again. A program that is killed, aborts or calls `_exit` writes none.
- **Threads:** counters are not atomic by default, so a few counts can be lost when threads run the same code. Set `FORGE_PGO_ATOMIC=1` with `FORGE_PGO_GEN` for exact counts.
- **A new profile rebuilds the program,** even at the same path: its contents are part of the store key. A function that changed since the profile was written is compiled without it.
- **Settings Forge cannot use stop the build:** both variables set, a `FORGE_PGO_GEN` that is a file, or a `FORGE_PGO_USE` that cannot be read.
- **Not for WebAssembly:** a `wasm32-*` program gets no counters.

With `forge run`, `forge test` or `forge bench`, Cargo runs the program or its tests, which write their profile. A build script of the same build can write one too, for a library it shares with the program. Prefer `forge build`, then run the program.

## IR tools

These tools work on Forge IR text files (`.fir`), like LLVM's `llc` and `opt`.

```sh
forge compile in.fir [-o out.o] [-O0..-O3] [--verify] [--target TRIPLE] [-j N]
forge disasm  in.fir [-O..] [--verify] [--target TRIPLE] [-j N]   # compile, then print llvm-objdump output
forge opt     in.fir [-O..]            # print the optimized IR
forge bench   in.fir [-O..] [--target TRIPLE] [-j N] [-n ITERS]   # time the optimizer and code generator
forge gen     out.fir [N] [--big]              # generate an IR module for testing
```

`forge compile` writes `in.o` without `-o`. The output `-` (`-o -`, `forge gen - N`) is stdout; `./-` is a file named `-`.

Each tool takes only the options listed for it. Another option, or one more argument (`forge compile in.fir out.o`), is a usage error (exit 2) that writes nothing.

Without `--big`, `forge gen` writes `N` functions. With `--big`, it instead writes one function containing `N` diamond segments. `N` defaults to `1000` in both modes.

`forge bench x.fir` benchmarks the code generator. `forge bench` without a `.fir` file is `cargo bench`. To dump a crate's IR from rustc, set `FORGE_DUMP_IR=1` (see [Architecture](architecture.md#debug-knobs)).

### LLVM IR input (experimental)

```sh
clang -O2 -Xclang -disable-llvm-passes -S -emit-llvm in.c -o in.ll
forge llvm-ir-check in.ll                      # parse, and report what the module uses
forge llvm-ir-compile in.ll -o out.o [-O0..-O3] [--target TRIPLE] [--emit-fir PATH] [--verify] [-v]
```

`forge llvm-ir-compile` compiles the LLVM IR `clang` writes for a C file with Forge's optimizer and code generator (`-O2` by default), for macOS and Linux on arm64 and x86-64. The input is `clang`'s unoptimized IR for an optimized build, as above: `-O0` input is refused. `-` reads from stdin. `--emit-fir` writes the Forge IR before optimization (and makes `-o` optional), `--verify` runs the Forge IR verifier, and `-v` or `FORGE_TIME=1` prints the time of each phase.

Nothing is approximated. A module that uses a construct outside the supported subset (most inline assembly, `long double` on x86-64, `setjmp`, computed goto, variable-length arrays, vectors wider than the registers the function's target features give it, ...) is refused with the reason and exit code 3, without writing an object: compile that file with `clang`. Other errors exit with 1.

One refusal is about the other side of a call. On arm64 macOS, `clang -O0` and `clang -O1` and above put an `i1`, `i8` or `i16` member of a first-class aggregate in different places on the stack, and nothing in the IR says which one a caller or a callee was built with. After eight integers, `[4 x i16]` and an `i16` are at bytes 0, 2, 4, 6 and 8 for one and 0, 4, 8, 12 and 16 for the other. Forge refuses a function or a call whose named arguments have two places like that, at every optimization level, instead of reading other values without an error. The same types are accepted in registers, where both agree on the place, and on Linux. C and C++ never pass a structure this way: Clang makes `i64`s of it. `_BitInt` arguments have one place.

The same refusal covers an array of one floating-point number, vector or 64-bit integer with an `alignstack` that moves it on the stack of arm64 macOS: `[1 x float] alignstack(8)` after a `float` is at byte 8 for `clang -O1` and above and at byte 4 for `clang -O0`. `clang` writes this for a structure with one such member under `-mabi=aapcs`, a flag macOS does not use by default. Arrays of two or more members have one place, which Forge follows.

These two refusals are for `forge llvm-ir-compile` and for the Blood, Swift and Zig compilers that give Forge their LLVM IR. [`forge cc` and `forge c++`](#forge-cc-and-forge-c) know that Clang would optimize the file, and use the place it has then.

On arm64 Linux, Forge ignores an `alignstack` of 8 or less. Only a packed C structure of one to four 128-bit vectors notices, when it is passed by value on the stack: Forge starts it at a multiple of 16 bytes, where rustc has the same structure, and GCC and optimized Clang start it at a multiple of 8. So C compiled by Forge agrees with Rust about this argument, and not with C compiled by GCC or Clang: one can read other values than the other passed, without an error. Pass a pointer to the structure between them.

## Environment variables

### Turbo mode (`FORGE_TURBO=true`)

`FORGE_TURBO=true` (also `1`, `yes`, or `on`, case-insensitive; `0`, `false`, `no`, `off`, or unset disables it) enables these opt-in preview speedups at once (`FORGE_DEV_DYLIB=1` stays a separate, explicit opt-in):

- `FORGE_FAST_NOOP=1`: direct no-op build seal for `forge build` and `forge check`
- `FORGE_CGU_CACHE=1`: per-CGU function opt/codegen cache for `O1+` builds
- `FORGE_LINKER=auto`: fast linker selection with automatic fallback

Individual flags always override `FORGE_TURBO`. For example, `FORGE_TURBO=true FORGE_FAST_NOOP=0` keeps the no-op seal off while keeping `FORGE_CGU_CACHE=1` and `FORGE_LINKER=auto`, and `FORGE_TURBO=true FORGE_CGU_CACHE=verify` runs byte-parity verification on cached CGUs. For linker selection, an explicit `[build] linker` in `$FORGE_HOME/config.toml` also takes precedence over `FORGE_TURBO` (`FORGE_LINKER` > `FORGE_NO_LLD=1` > `[build] linker` > `FORGE_TURBO` (`auto`) > host default).

`FORGE_TURBO` is excluded from store keys and Cargo compilation-config digests (and stripped from child `cargo` / `rustc` environments), so toggling it does not split unrelated store entries. Run `forge doctor` with `FORGE_TURBO=true` to inspect the active flags and overrides. These preview features are being hardened for default-on promotion in a future release.

| Variable | Effect |
|---|---|
| `FORGE_HOME` | Forge's directory (default `~/.forge`) |
| `FORGE_STORE` | Store location (overrides `$FORGE_HOME/config.toml`; default `$FORGE_HOME/store`) |
| `FORGE_AUTO_SEED=0` | Disable [automatic seeding](#forge-worktree-seed) in linked Git worktrees on Unix. Enabled by default. Also accepts `false`, `off` or `no` to disable it, ignoring case and surrounding whitespace. Explicit `forge worktree seed` still works |
| `FORGE_BACKEND` | Path to a plugin file (`librustc_codegen_forge.dylib`, `librustc_codegen_forge.so`, `rustc_codegen_forge.dll`) or a backend directory containing it (directly or under `<toolchain>/`) |
| `FORGE_CARGO`, `FORGE_RUSTC` | Use this `cargo` / `rustc` |
| `FORGE_OFFLINE=1` | Disable Forge's own network access (`self-update`, `audit`/`outdated` fetches) and default `CARGO_NET_OFFLINE=true` (does not sandbox build scripts or proc-macros) |
| `FORGE_POWER` | `auto`, `eco` or `max` |
| `FORGE_JOBS` | Cargo's `-j` and the worker limit for multi-source `forge cc` and `forge c++` commands |
| `FORGE_THREADS` | Pin rustc frontend threads across job limits for consistent K1 keys. Applies to every eligible unit, including small crates. Use `1` to disable the parallel frontend. See [Power and CPU use](#power-and-cpu-use) |
| `FORGE_CODEGEN_THREADS` | Most threads one rustc's optimizer and code generator use |
| `FORGE_SCHEDULER=0` | Do not share the CPU budget with other builds on the machine |
| `FORGE_SCHEDULER_MEM=0` | Disable memory-aware concurrency gating (fewer rustc at once while memory is low; a build that it held back ends with a note) and per-crate RSS weight tracking |
| `FORGE_MAX_MEMORY` | Override the scheduler's memory budget across concurrent builds (e.g. `8G`, `4096M`, `1.5GiB`) |
| `FORGE_SINGLE_FLIGHT=0` | Disable cross-worktree single-flight deduplication of concurrent identical compiles |
| `FORGE_NO_JOBSERVER_THREADS=1` | One backend thread per rustc under a pipe or Windows named-semaphore jobserver |
| `FORGE_HOST_MACROS=0` | Same as `--no-host-macros` (also `false`, `no`, `off`); any other non-empty value is `--host-macros`. A command-line flag wins |
| `FORGE_NO_LLVM_FALLBACK=1` | Same as `--no-llvm-fallback` |
| `FORGE_ANDROID_API=<level>` | Select the NDK clang wrapper for `android-arm64`. Defaults to the lowest installed level of 29 or later. Lower levels lack the native TLS support Forge requires |
| `FORGE_BUILD_STD=1` | Compile std with Forge for `build` and `run`, including the builds behind `size` and Forge-managed `install --path`. The store shares the result per toolchain, target and flags. Requires the Forge backend and a **nightly** toolchain with `rust-src`. When Forge adds `-Zbuild-std`, build `wasm32` and native targets separately (`std,panic_abort` by default on `wasm32-*`). Missing prerequisites, `--llvm`, a known LLVM fallback for target code, or another code-generating command such as `test`, `bench`, `package` or `publish` cause an error (`forge: error: FORGE_BUILD_STD: ...`, exit 101) before compilation. `check`, `clippy`, `doc`, `rustdoc`, and `fix` ignore it. Unset `FORGE_BUILD_STD` to link the toolchain's std |
| `FORGE_LTO` | `0` off (keeps `lto = "off"`), `local` per-crate CGU merge without whole-program LTO (overrides `lto = "off"` to `false` under Forge while leaving plain `cargo` / `--llvm` on `lto = "off"`), `1` on anywhere, `auto` (default for release executables). `local`, `1`, and `auto` override a profile's `lto = "off"`. See [Architecture](architecture.md#whole-program-lto) |
| `FORGE_LTO_NATIVE=0` | With `FORGE_CC=forge`, `FORGE_CXX=forge` or a build script that runs [`forge zig`](zig.md#zig-in-a-rust-program): leave the C, C++ and Zig of the program and its dependencies out of whole-program LTO. By default the executable optimizes it together with the Rust code, so a small C function is inlined into its Rust caller. Only the crates that link are built again when it changes. `FORGE_LTO_C=0` is the old name |
| `FORGE_PGO_GEN=<dir>` | Build a program that counts what it runs and writes `.fprof` profiles into `<dir>` when it exits. See [Profile-guided optimization](#profile-guided-optimization-pgo) |
| `FORGE_PGO_ATOMIC=1` | With `FORGE_PGO_GEN`: atomic counters, exact for a multi-threaded program, and slower |
| `FORGE_PGO_GEN_OUT=<dir>` | Read by the instrumented program when it runs: write the profiles there instead of in the `FORGE_PGO_GEN` directory. Not part of any key |
| `FORGE_PGO_USE=<file\|dir>` | Optimize the program with a `.fprof` file, or with every `.fprof` file under a directory, merged. Cannot be set together with `FORGE_PGO_GEN` |
| `FORGE_NATIVE_CACHE` | Set to `0` to disable native C/C++ and Zig caching. Set to `1` to use the built-in object cache even when `ccache` is installed |
| `FORGE_CC` | What compiles the C of build scripts: `cache` (default: the C compiler, through the object cache), `forge` (see [`forge cc`](#forge-cc-and-forge-c)), or `off` (the C compiler, without the cache). Build scripts run again when it changes, but CMake keeps the objects it has: `cargo clean -p <crate>` makes it compile them again. A crate that builds with CMake through `ccache`, or with a `CC` that is a path, needs the same `cargo clean -p <crate>` |
| `FORGE_CXX` | The same for the C++ of build scripts. Without it, C++ stays with the C++ compiler, through the object cache, except that `FORGE_CC=off` turns the cache off for both |
| `FORGE_GO` | `forge` (build default), `cache` or `off` for [`forge go`](#forge-go). `FORGE_GO_MODE` is an alias when `FORGE_GO` is unset. |
| `FORGE_SWIFT` | `forge` (default), `cache` or `off` for [Swift and SwiftPM](swift.md). `FORGE_SWIFT_MODE` is an alias when `FORGE_SWIFT` is unset. |
| `FORGE_BLOOD` | `forge` (default for supported executables and `--emit staticlib`), `cache` or `off` for [`forge blood`](#forge-blood). |
| `FORGE_JS_BIN` | JS and TS runtime executable for Hub. Takes precedence over `FORGE_NODE_BIN`, then automatic detection of `node` and `bun`, in that order. |
| `FORGE_NODE_BIN` | Fallback executable override for Hub JS and TS clients. |
| `FORGE_PHP_BIN` | Hub PHP CLI executable, default `php`. |
| `FORGE_BLOOD_BIN` | Path to the `blood` compiler executable used by `forge blood` and Forge Hub Blood modules. |
| `FORGE_GO_SDK` | Absolute path to a trusted compiler installation made by `forge go --forge-install-compiler DIR`. Used only in Forge mode. |
| `FORGE_GO_NOOP` | Set to `0` to run the go command even for a verified unchanged offline build. |
| `FORGE_GO_PROFILE` | A CPU profile: `forge go` gives Forge's code to its hot functions only. `off`: to every function, whatever `-pgo` says. See [which functions get Forge's code](#which-functions-get-forges-code) |
| `FORGE_GO_SCOPE` | The trust scope of the Go entries of the store (default `local`): builds of one scope never read what another wrote |
| `FORGE_CC_CLANG`, `FORGE_CXX_CLANG` | With `FORGE_CC=forge` or `FORGE_CXX=forge`: the Clang that writes the LLVM IR (a path or a name, or `zig`). `auto` (default): the compiler of the build if it is Clang, or `clang` or `clang++` on `PATH`. `FORGE_FRONTEND_CLANG` is for both |
| `FORGE_CC_EMBED_IR=0` | With `FORGE_CC=forge` or `FORGE_CXX=forge`: do not keep the module in the objects |
| `FORGE_NATIVE_ALLOW` | With `FORGE_CC=forge` or `FORGE_CXX=forge`: names of constant-time crates to compile with Forge all the same (`ring,aws-lc-sys`). `FORGE_CC_ALLOW` is the old name |
| `FORGE_NATIVE_TIMEOUT` | With `FORGE_CC=forge` or `FORGE_CXX=forge`: seconds Forge may take for one source (default 120). A source that took too long is tried again with a higher value the next time its build script runs, or after `cargo clean -p <crate>`. `FORGE_CC_TIMEOUT` is the old name |
| `FORGE_STORE_VERIFY=1` | Quarantine and report store entries that fail verification during builds |
| `FORGE_STORE_LINK_MODE` | `auto` (default), `hardlink`, or `copy`. On Unix filesystems without reflinks (such as Linux `ext4`), `auto` falls back for non-root users to read-only `0444` hardlinks for `.rlib` archives and `.forge-lto` and `.forge-c-ir` sidecars (safe with plain `cargo` and `rust-analyzer`, while build scripts, proc-macros, binaries, and `.rmeta` stay writable copies). Explicit `FORGE_STORE_LINK_MODE=hardlink` additionally opts into `0555` hardlinks for build-script executables (`build_script_*`) and proc-macro shared libraries (`.so`/`.dylib`) on initial ingest and fresh-profile restores whose dependencies are no newer than the cached blob (intended for pure-`forge` worktrees/CI; falls back to `0755` copies when a transitive dependency ran a `build.rs` in the current worktree or during incremental/partial rebuilds; final user binaries, test binaries, `cdylib`/`dylib`, and `.rmeta` files are always copied). Switching back from `hardlink` to `auto` leaves existing `0555` links in the worktree, so plain `cargo` may still hit permission errors on them until `forge` recompiles those outputs or `cargo clean` is run |
| `FORGE_STORE_S3_*` | Configure or override the S3-compatible remote L2 build cache (`BUCKET`, `REGION`, `ENDPOINT`, `PREFIX`, `PATH_STYLE`, `READ_ONLY`, `ALLOW_HTTP`, `TIMEOUT_SECS`, `ACCESS_KEY_ID`, `SECRET_ACCESS_KEY`, `SESSION_TOKEN`); excluded from cache keys and stripped from child `rustc` / `rustdoc` environments |
| `FORGE_STORE_S3_SYNC_UPLOAD=1` | Wait for each unit's S3 upload in its compiler wrapper. The default [background queue](#remote-s3-compatible-cache-l2) drains at build exit and is never replayed after interruption |
| `FORGE_STORE_INCREMENTAL` | Outside CI, portable zstd incremental session caching (`v2/incr/` and `v2/incr-packs/`, bounded by `store.incr_max_size` = 384 MiB default) is ON by default for eligible workspace crates on nightly or Forge plugin builds, and OFF by default in CI. `0`/`false`/`no`/`off` disables both local warming and session pack caching everywhere; `1`/`true`/`yes`/`on` enables it even in CI (unless `incr_max_size` is `0`). Forge automatically selects a solid pack or shared 1 MiB blocks based on session size, likely reuse and hard-link support. The raw limits are 256 MiB for solid packs and 1 GiB for blocks. Both share the same compressed budget. Registry dependencies never enter `v2/incr/` or `v2/incr-packs/`. A `CARGO_TARGET_DIR` outside the workspace is fine, on Unix and Windows (MSVC targets). Sessions that name the checkout or the target directory stay local, as do those of crates with a build script and, for MSVC with LLVM, of crates with debug info; `FORGE_VERBOSE=1` and `forge timings` say which crates and why. While warming is active, warm edits keep workspace debug paths relative to `.` (resolving zero-config from the workspace root in LLDB, GDB, CodeLLDB, and `dsymutil`; set `FORGE_STORE_INCREMENTAL=0` to revert to unmapped absolute paths). Respects `RUSTC_BOOTSTRAP=-1`; never enables `RUSTC_BOOTSTRAP=1` on stable `--llvm`. |
| `FORGE_STORE_INCR_MAX_SIZE` | Override `[store] incr_max_size` LRU budget for `v2/incr-packs/` (e.g. `512M`, `1G`, or `0` to disable pack caching; default 384 MiB). Excluded from cache keys |
| `FORGE_ALLOW_UNTRUSTED_BACKEND=1` | Load a plugin that other users could have replaced (with a warning) |
| `FORGE_EXPERIMENTAL_WINDOWS=1` | Enable the x64 Windows targets and hosts |
| `FORGE_EXPERIMENTAL_RELINK=1` | [Relink dev builds](#relinking-dev-builds) after edits that dependents don't observe; `verify` recompiles and checks the would-be hits |
| `FORGE_EXPERIMENTAL_SHARE_GENERICS=1` | Request [shared generic instantiations](#sharing-generic-instantiations) at optimization levels 2 and 3 under whole-program LTO |
| `FORGE_EXPERIMENTAL_CARGO_SHIM=1` | Let a link named `cargo` to `forge` stand in for Cargo. See [Cargo shim](#cargo-shim) |
| `FORGE_RELOCATE_WORKSPACE=0` | Keep workspace crates tied to their checkout (no sharing across worktrees) |
| `FORGE_TURBO` | Meta-flag (`1`/`true`/`yes`/`on` to enable; `0`/`false`/`no`/`off` or unset to disable) enabling `FORGE_FAST_NOOP=1`, `FORGE_CGU_CACHE=1`, and `FORGE_LINKER=auto` unless individually overridden. Excluded from store keys and stripped before Cargo/`rustc` |
| `FORGE_FAST_NOOP` | Direct no-op build seal (`1` / `true` / `yes` / `on` / `enforce`, `shadow`, or `0`). When enabled, skips spawning Cargo on provably clean `build`/`check` no-ops after two consecutive settled no-ops verify identical file identities; `shadow` verifies the seal while still running Cargo and logs any disagreement to `$FORGE_HOME/noop-shadow.log` (surfaced by `forge doctor`). Excluded from store keys and stripped before Cargo |
| `FORGE_CGU_CACHE` | Per-CGU function opt/codegen cache for `O1+` builds (`1` / `true` / `yes` / `on`, `verify`, or `0`). Reuses unchanged function bodies across incremental edits within a CGU; `verify` compiles fresh alongside the cache and fails on any byte mismatch, checking only the units this build actually compiles (not store hits or units Cargo considers fresh). Under `verify`, a whole program (`FORGE_LTO`) is compiled again instead of taken from the backend's object cache, and the cached object is replaced only once it matches; a mismatch removes the function snapshots and the cached object. Excluded from store keys |
| `FORGE_LINKER` | Linker mode (`auto`, `wild`, `mold`, `lld`, or `system`; also configurable as `[build] linker = "..."` in `$FORGE_HOME/config.toml`). Precedence: `FORGE_LINKER` > `FORGE_NO_LLD=1` (acts as `system`) > `[build] linker` > `FORGE_TURBO` (`auto`) > host default. On Linux GNU hosts, default is bundled `rust-lld`, `auto` tries `wild` then `mold` then `rust-lld`, explicit `wild`/`mold` warn and fall back to `rust-lld` if missing, and link failures with `wild`/`mold` automatically retry once with `rust-lld` (recording a bounded fallback marker under `$FORGE_HOME/cache/`). On Windows MSVC hosts, default and `auto` stay on `link.exe`, while `FORGE_LINKER=lld` opts into bundled `rust-lld` (`lld-link` flavor) with automatic one-shot fallback to `link.exe` on link failure. `system` disables Forge's linker injection, including `rust-lld` for build scripts and proc-macros on Windows MSVC hosts (see `FORGE_HOST_LINKER`). Except for these build tools, skipped whenever an explicit linker (`-Clinker`, `-Clinker-flavor`, `-fuse-ld=`, `-B`, `--ld-path`, `-Zgcc-ld`, `-Clink-self-contained=-linker`) is configured |
| `FORGE_HOST_LINKER=keep` | Windows MSVC hosts: link build scripts and proc-macros with the configured linker. By default, when that linker is not `link.exe`, `lld-link` or `rust-lld` (e.g. `linker = "radlink.exe"`), Forge links only these build tools with the bundled `rust-lld`, whose output the store can share between target directories. Programs, libraries and tests always keep the configured linker. If `rust-lld` fails, the link is retried once with the configured linker, which later builds then use directly for 7 days. `FORGE_LINKER=system`, `FORGE_NO_LLD=1` and `[build] linker = "system"` also keep the configured linker, as does a build without the store (`--no-store`). Only the store keys of these build tools depend on it |
| `FORGE_DEV_DYLIB=1` | Opt-in automatic dev dylib on native Linux GNU and macOS for dev (`opt-level` 0/1, `panic=unwind`, no LTO/`crt-static`/`-Zbuild-std`) `bin` and `--test` links: bundles transitive third-party registry/git dependencies (excluding workspace crates, `[patch]`/local path dependencies, and link-section registry crates such as `linkme`, `inventory`, `ctor`, `dtor`, `typetag`, and `distributed_slice`) into a cached `libforge_devdeps-<hash>.{so,dylib}` shared across parallel test binaries and worktrees. Automatically falls back to a normal static link on dylib build or link failure with a bounded 7-day negative cache under `$FORGE_HOME/cache/`. Off by default |
| `FORGE_NO_LLD=1` | Backward-compatible alias for `FORGE_LINKER=system` on native Linux GNU hosts (overridden when `FORGE_LINKER` is explicitly set): do not default native Linux GNU links to rustup's bundled `rust-lld` (on `x86_64-unknown-linux-gnu` with Rust 1.90+, also passes `-Clinker-features=-lld` to disable `rustc`'s own default; `-Clinker-features=-lld` is unstable on other Linux GNU targets). GCC <= 8 (e.g. RHEL/Rocky/Alma 8) does not accept `-fuse-ld=lld`, so users there should set `FORGE_NO_LLD=1` or `FORGE_LINKER=system`. On Windows MSVC hosts, it also acts as `FORGE_LINKER=system` (see `FORGE_HOST_LINKER`) |
| `FORGE_NO_PROBE_CACHE=1` | Send Cargo's `rustc -vV` / `--print=cfg` probes to rustc every time instead of `$FORGE_HOME/cache` |
| `FORGE_VERBOSE=1` | One line per rustc invocation: store hit or miss, and why a unit was not stored; one `incr-pack` line per workspace crate whose incremental session was stored, restored or skipped, and why |
| `FORGE_KEY_TRACE=<dir>` | Write what went into each store key |
| `FORGE_EXPLAIN_MISSES=1` | Same as `--explain-misses`: record key inputs and explain misses (off by default; not part of any key) |

Backend tuning and debug knobs are listed in [Architecture -> Environment variables](architecture.md#environment-variables).
