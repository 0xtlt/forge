# `forge zig`

[`forge zig`](cli.md#forge-zig) supports Zig 0.16 and 0.17. CI uses
**Zig 0.17.1**. Zig 0.16.0 uses the build runner and 0.17.0 and 0.17.1
use `maker`. Some cache optimizations require an exact protocol version. The driver uses Forge's code generator and store for
eligible objects of `zig build-obj`, `build-exe`, `build-lib` and `zig build`.
Put Forge options first. Use `forge help zig` for the driver options or
try [a Zig library with a C executable](hub.md#try-a-c-executable-with-a-zig-library)
in Forge Hub.

```sh
forge zig build-obj -OReleaseFast kernels.zig           # kernels.o, compiled by Forge
forge zig build-exe -OReleaseFast main.zig -lc          # Forge's object, linked by zig
forge zig --forge-explain build-lib -OReleaseSmall lib.zig
forge zig build -Doptimize=ReleaseFast                  # each module of build.zig, compiled by Forge
forge zig fmt src/                                      # any other command: zig's, untouched
```

## How it works

For one root source file, zig writes the module's LLVM IR, optimized as the mode asks of LLVM, and no code (`-femit-llvm-ir -fno-emit-bin`). Forge lowers the IR (`forge-llvm-ir`), compiles it with its own optimizer and code generator, and keeps the object in the store. For `build-exe` and `build-lib`, zig then links the executable or the library from that object with the arguments as given, the root source file replaced by the object, and `--name` set to the root's name when the arguments give none (zig names what it makes after its first input, which may be an object or an archive): the C library, compiler-rt and the link options (`-l`, `-L`, `-rpath`, `-framework`, `-dynamic`, ...) stay zig's. Exit codes and signals are zig's: a `SIGINT`, `SIGTERM`, `SIGHUP` or `SIGQUIT` that stops a build ends `forge zig` with the same signal, once Forge has removed its temporary files.

| zig's mode | Forge |
|---|---|
| `-OReleaseFast`, `-OReleaseSafe` (`-Ofast`, `-Osafe` in zig 0.17) | `-O3` |
| `-OReleaseSmall` (`-Osmall`) | `-O2`, smallest code |
| `-ODebug` (zig's default) | zig alone: Forge's objects do not describe variables and types |

Forge's objects have line tables where zig's IR has source locations. So the stack trace of a panic names the functions, files and lines, as it does with zig's own objects. A debugger sees no variables.

A program that prints with `std.debug` or `std.Io`, and a ReleaseSafe build with its panic handler, are Forge's like any other. `@returnAddress()`, which they are made of, is an operation of Forge's IR. A function that asks for its return address is never inlined, and keeps its frame record.

An object of `build-obj` and of a static `build-lib` carries the module in Forge's IR (`.forge.ir`; `__DWARF,__forge_ir` on Mach-O) for link-time optimization with Rust ([below](#zig-in-a-rust-program)). `--forge-no-embed-ir` leaves it out. Executables and dynamic libraries do not carry it.

### Native executables on Apple Silicon

With Zig 0.16.0 or 0.17.1 and a single release object using `-lc`, Forge can omit `compiler_rt` when every unresolved symbol belongs to a small set of C library imports. Unknown symbols, memory intrinsics, extra link inputs and explicit targets keep the normal link path.

For the standard libSystem link, Forge can store an executable up to 16 MiB after checking Zig's actual link command. The key covers the object bytes, arguments, working directory, Zig and the selected SDK inputs. A comment-only edit can therefore reuse an image after recompiling the source. Forge links under the same filename in a private directory, then publishes atomically if the destination is still absent. A restored file respects the current umask. A file already present before lookup takes the ordinary link path. If publication reports an existing file, the build fails and leaves that file untouched. On other hard link errors, including unsupported file systems, Zig links the object directly to the destination.

A single-source build can also reuse the link layout when the object and executable each fit in 1 MiB and only the immediate bits of unrelocated ARM64 `MOVZ` instructions in `_main` change. Forge checks the entry point, reproduces the debug object reference, UUID and ad-hoc signature, and reports `relinked arm64 immediates`. Other instruction changes and changed embedded files take the ordinary link path.

## `forge zig build`

`forge zig build` takes the arguments of `zig build` and runs zig's own build runner. The steps, their order and parallelism, the options, the output, the exit code and `zig-out/` are zig's. The one difference is the compiler the runner starts: a stand-in for `zig` (`$FORGE_HOME/zig-build/<hash>/zig`, a link to `forge`). For each executable, library and object of a Release mode, the stand-in:

1. has zig write the IR of the compilation, with all its modules and options;
2. compiles it, and stores the object;
3. has zig link the object, with the C sources, libraries and options of the step.

Forge lowers IEEE binary128 (`fp128`) through the platform floating-point ABI and compiler runtime. For ReleaseFast and ReleaseSafe executables, the stand-in first asks zig for LLVM IR before optimization (`--verbose-llvm-ir`). If that form cannot be lowered, Forge retries with optimized IR. ReleaseSmall, libraries and objects keep the optimized path.

On Apple Silicon, Forge places internal functions near their direct callers in unsectioned release executables. It limits duplication of large shared helpers, keeps functions with a page-sized stack buffer out of the frames of their callers and recognizes two patterns in Zig's unoptimized IR. Mixed comparisons of `usize` and `isize` can use native words while retaining the full unsigned range. Complete fills of a local 16-byte vector can use one unaligned load. Partial fills, volatile accesses and loops with other effects retain their original instructions.

Set `FORGE_ZIG_DEBUG_LINES=1` to let Forge compile Debug executables in the build graph, including host code generators. They keep line tables. Their debug information omits variables and types. Leave this option unset for full Debug builds.

Zig 0.17.1 uses a standalone build runner called `maker`. With debug line tables enabled on Apple Silicon, Forge can compile this tool from the standard Zig distribution. Only the runner uses the portable CPU model and ReleaseSafe. The project keeps its own target settings. Custom SDKs and launchers can still use Zig's original runner.

With this opt-in, Forge can compile the `configurer` executable that evaluates `build.zig` on Zig 0.17.0 and 0.17.1. On 0.17.1 it can also compile the test executables requested by `b.addTest`. Forge records both the source files read by Zig's front end and the link inputs. This lets `maker` invalidate its graph after a change to an imported build script. An unchanged build can skip the configurer entirely. Test filters participate in the object key and go only to the test front end. The runner still decides which test artifacts to execute.

The [ZLS measurements](benchmarks.md#zig) cover both host tool settings. From a checkout of the `zigtools/zls` tag `0.17.1` with its dependencies available, run the following with Zig 0.17.1 on `PATH`.

```sh
FORGE_ZIG_DEBUG_LINES=1 forge zig --forge-explain build -j2 -Doptimize=fast -Dversion-string=0.17.1
zig-out/bin/zls --version
```

On a standard Apple Silicon installation with empty caches the explanation should show `compiled by Forge` for `maker`, `configurer`, `zls_gen`, `lsp-codegen` and `zls`. Zig provides the front end and linker. Subsequent builds can reuse Forge objects and verified Zig links.

The object key covers the compilation arguments, target, Zig and Forge. The store records the contents of every input Zig reports, including the standard library. An unchanged object still works in a fresh checkout at the same path without `.zig-cache`. On Apple Silicon with Zig 0.16.0 or 0.17.1, Forge can reuse a silent link response for a single native executable object. This requires the original Zig cache, the same arguments, SDK, compiler inputs and the same executable bytes. The 0.17.1 check includes the link configuration and the generated `builtin.zig` files in the global cache. Extra libraries, C sources, custom SDKs and cross targets always go through Zig. A changed input prevents reuse.

By default, Zig compiles the build script, tests and Debug steps. Unsupported compilations and steps that run programs or translate C headers stay with Zig. Compiler errors are reported once. `--forge-explain` describes each compilation.

The whole build stays zig's with `--forge-mode=cache`, with `--watch`, `--webui`, `--fuzz`, `--time-report`, `-fincremental` and `--build-runner` (zig then keeps its compilers running, or the runner is not its own), and with another zig than 0.16 and 0.17.

## Zig in a Rust program

A static library or an object of `forge zig` takes part in the link-time optimization of `forge build --release`. Zig functions are inlined into the Rust that calls them, and loops over them can become vector code. Nothing is needed but a `build.rs` that runs `forge zig` instead of `zig`:

```rust
use std::{env, path::PathBuf, process::Command};

fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    let status = Command::new("forge")
        .args(["zig", "build-lib", "-OReleaseFast", "-fPIC", "--name", "kernel", "src/kernel.zig"])
        .arg(format!("-femit-bin={}", out.join("libkernel.a").display()))
        .status()
        .unwrap();
    assert!(status.success());
    println!("cargo:rerun-if-changed=src/kernel.zig");
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=kernel");
}
```

The library can belong to the program, as here, or to a crate it depends on. An object of `build-obj` that the build script puts in an archive works the same.

- **The processor.** Without `-target` or `-mcpu`, zig compiles for the processor of the build machine, and Rust for any processor of the target. Forge still inlines a Zig function whose code gains nothing from the newer processor. On AArch64 that is every function without an intrinsic of an extension. On x86-64 it is those without vectors, loops, bit counts or `@mulAdd`. To inline the others, compile both for the same processor: `-mcpu=baseline` for zig, or `-C target-cpu=native` for Rust.
- **zig 0.16 on macOS.** Its archives may put an object where Apple's linker refuses it ("not 8-byte aligned"), with and without Forge. Run `ranlib` on the archive in the build script, which repairs it, or put an object of `build-obj` in an archive with `ar`. zig 0.17 does not need it.
- **Safety.** With `-OReleaseSafe`, the checks are inlined too and call zig's panic handler.
- **Left out.** Objects zig compiled itself are linked as usual, and so are archives linked with `+whole-archive`, and all Zig in a `staticlib` or a test harness. `FORGE_LTO_NATIVE=0` turns the step off for Zig as it does for [C and C++](cli.md#forge-cc-and-forge-c).

## Options

| Option | Effect |
|---|---|
| `--forge-mode=<mode>` | `forge` (the default); `cache`: zig compiles, and the store keeps the objects of `build-obj` (executables and libraries are left to zig's own cache); `off`: zig alone, untouched. Default: what `FORGE_ZIG` says, or `forge` |
| `--forge-explain` | Say on stderr what Forge compiled and how long it and zig took, what the store had, and why zig compiled alone |
| `--forge-frontend=<zig>` | The zig to run. Default: `FORGE_ZIG_BIN`, or `zig` on `PATH` |
| `--forge-no-embed-ir` | No `.forge.ir` in the objects |

Forge's options come before zig's command. When the zig found is a mise shim, `forge zig` runs the zig that `mise which zig` names (the shim itself when mise names none).

## The store

The key of an object holds:

- what zig resolves from the arguments (`zig build-obj ... --show-builtin`: its version, the target, the processor and its features, the modes);
- the version and the directory of zig's standard library (`zig env`), and the zig program itself, by content: a zig built again in place keeps its version;
- the arguments, but `-femit-bin` and the options of zig's reports (`--color`, `-j`, `--error-limit`, `-freference-trace`, the cache directories);
- the working directory;
- the module's own files, by content: the root, and every file its `@import`s and `@embedFile`s name, transitively, found as zig finds them (from the path that names the file, links not followed first);
- the variables zig reads that change an object: `ZIG_LIBC`, the C flags of Nix, `C_INCLUDE_PATH`, `CPLUS_INCLUDE_PATH`, `LIBRARY_PATH`, `SDKROOT`, `DEVELOPER_DIR`;
- the `forge` binary, and the `FORGE_*` settings of its code generation.

A module whose files the key cannot know is compiled and not stored: one with `@cImport`, with an `@import` of a module named on the command line, or with an `@embedFile` of something else than a plain string literal, and one built with `--zig-lib-dir` or `ZIG_LIB_DIR`. When Forge does not compile a module for a reason that lasts, the store keeps zig's object under the same key; for an executable or a library it keeps the reason, so the next build goes to zig at once. After a failure that may not happen again (a timeout, zig writing no IR), nothing is stored. `forge store gc` collects these entries like the others.

On Zig 0.16 and 0.17, an object cache miss gets a fresh local source cache. Editing a file in place and restoring its modification time cannot cause Zig to reuse its old parse under the new content key. Forge uses a private temporary directory when the requested cache directory allows other writers. The global library cache stays shared.

The store keeps only an object zig or Forge wrote during the build, never a file an earlier build left at its path, and nothing when a file of the module changed while it compiled. Nothing is stored with `-ofmt`, or for an object format other than ELF, Mach-O and COFF.

## What stays zig's

zig compiles alone, as it would without Forge:

- Debug builds unless the executable opt-in above applies;
- for `build-obj`, `build-exe` and `build-lib` on the command line: C, C++ and assembly sources, modules (`-M`, `--dep`), response files, a second root source file, and the options `forge zig` does not know (`forge zig build` takes C sources and modules);
- `-fno-llvm`, `-flto`, `-fsanitize-thread`, `-fsanitize-c`, `-ffuzz`, `-fstack-check`, `-mno-red-zone`, `-mcmodel`, `-ofmt`, `-fincremental`, `-fno-strip` (the debug information zig keeps), and `-fcompiler-rt` in an object;
- other outputs than the object: `-femit-asm`, `-femit-llvm-ir`, `-femit-llvm-bc`, `-femit-h`, `-femit-docs`, `-fno-emit-bin`;
- the modules Forge does not compile: those with assembly outside of a function, with inline assembly other than that of `std.debug` and Linux system calls, with `@frameAddress()`, with `c_longdouble` on x86-64, and with vectors of more than 4096 bits or of integers of an unusual width (`<8 x i10>`). On Linux, that is every executable that does not link the C library (`-lc`): zig's `_start` and its threads are inline assembly. It is also one that links musl on x86-64, where zig brings functions on `long double`.

Forge compiles for the targets it compiles C for: AArch64 and x86-64, on macOS and Linux.

On a compile error, zig runs a second time, alone: its errors (once) and its exit code are what the command gives.

## Settings

| Variable | Effect |
|---|---|
| `FORGE_ZIG` | The mode: `off`, `cache` or `forge` |
| `FORGE_ZIG_BIN` | The zig to run |
| `FORGE_NATIVE_TIMEOUT` | Seconds Forge may take on one module before zig compiles it (default 120) |

`FORGE_ZIG` and `FORGE_ZIG_BIN` never reach a Rust build: they are not in the keys of Rust units, and they leave the whole-program cache on.
