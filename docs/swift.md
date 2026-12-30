# `forge swiftc` and `forge swift`

`forge swiftc` uses the selected Swift 6 driver and libraries on macOS and Linux. It reuses objects across builds and compiles supported optimized LLVM IR with Forge by default. `forge swift` runs Swift commands, including [SwiftPM builds and tests](#packages-forge-swift). Place Forge options before the first Swift argument.

```sh
forge swiftc -O main.swift -o app                       # Forge objects linked by swiftc
forge swiftc --forge-mode=cache -O main.swift -o app    # cached swiftc objects
forge swiftc --forge-explain -Osize -c kernels.swift
forge swiftc --version
forge swift build -c release
forge swift test -c release -Xswiftc -enable-testing
```

Forge 0.3.0 was tested on Apple Silicon with **Apple Swift 6.4.4** from
Xcode 27.3. The [swift-format results](benchmarks.md#swift) cover a cold
release build, a one-file change, an unchanged build and recursive formatting.
SwiftPM debug builds stay with Swift. Use
`forge help swift` and `forge help swiftc` for [Forge options](cli.md#forge-swift-and-forge-swiftc).
`forge swift --help` and `forge swiftc --help` request the native tools'
help. For a mixed project, see [the macOS example in Forge Hub](hub.md#run-the-macos-example).

## How it works

`swiftc -###` prints the plan of a command without running it: one frontend command for each object, then the link. Forge runs that plan, and takes each object from the store when it is there. On a miss, the mode determines which compiler produces the object.

- In `forge` mode (the default), the frontend writes optimized LLVM IR (`-emit-ir`). Forge lowers the IR with `forge-llvm-ir` and runs its optimizer and code generator.
- In `cache` mode, the frontend runs as planned.

For a construct Forge cannot lower, a supported Xcode or Linux frontend can finish that object from the existing optimized IR. This includes direct compilation of asynchronous Swift code on Linux. Forge checks the target, backend options, exit status, diagnostics and object format. If the check fails, the original source job runs again. Direct builds with supplementary outputs and custom drivers use the source job immediately. The store records Swift as the producer of these objects.

Forge saves eligible, diagnostic-free plans in the local store. A body edit can reuse a plan while still recompiling the module. Forge validates the driver build, frontend, SDK and Xcode selection, target and deployment settings, working directory, ordered sources, imports, plugin paths and arguments. It asks swiftc again if a record is stale or damaged. It also skips plan reuse when `TOOLCHAINS` is set or any of `ADDITIONAL_SWIFT_DRIVER_FLAGS`, `RC_DEBUG_OPTIONS`, `RC_DEBUG_PREFIX_MAP`, `RC_XBS` and `RC_BASE_PROJECT_NAME` is nonempty. Complex imports or conditional compilation can require a fresh plan after an edit. `--forge-explain` reports discovery and reuse separately from object hits.

For a named WMO object with the Apple driver (Swift's `-wmo -c -module-name M`), a fresh output directory can reuse the plan. The absolute object path must keep the same filename. Forge binds the destination on each replay. Additional outputs, debug builds and custom drivers keep the entire path in the request key.

For single-object whole-module builds (`-O -wmo`), Forge reads the driver's response files, filelists and supplementary output map during discovery. It preserves separate module emission and interface checks. Dependencies, serialized diagnostics, binary modules, documentation, source information, interfaces and ABI descriptors are stored and restored with the object. Unknown or ambiguous output requests go back to swiftc.

For independent Apple Swift jobs that differ only by primary source and destination, Forge can group up to eight primary files per frontend process. The dependency list and object for each file stay separate. If the batch produces a diagnostic, Forge retries individual jobs so the original order and attribution of diagnostics survive a cache hit. The Swift driver continues to own explicitly requested incremental and batch schedules.

Then the planned link runs on those objects, so the runtime libraries, the frameworks and the link options (`-l`, `-L`, `-framework`, `-Xlinker`, ...) stay swiftc's. Exit codes and signals are swiftc's: a `SIGINT`, `SIGTERM`, `SIGHUP` or `SIGQUIT` that stops a build ends `forge swiftc` with the same signal, once Forge has removed its temporary files, and one that is ignored stays ignored.

| swiftc's level | Forge |
|---|---|
| `-O`, `-Ounchecked` | `-O3` |
| `-Osize` | `-O2`, small code |
| none, `-Onone` | Swift generates native objects. Eligible plans and objects can be reused. |

A response file containing driver options or another response file stays with swiftc. A simple list of Swift sources can use the build store. Named pipes and devices used for source input or object output stay with Swift, including when a previous invocation cached an ordinary file at the same path.

Use `-v` to print the commands of the selected Swift toolchain. Verbose builds and job reports leave the original frontend in the displayed commands. This also applies to `swift build`, `swift run` and `swift test`, including `-Xswiftc -v`. To inspect Forge's own decisions, put `--forge-explain` before the Swift arguments.

An explicit debugging request uses Swift's debug information. On macOS, the selected Swift driver handles debug links and dSYM generation in one invocation. See [SwiftPM](#packages-forge-swift) for the implicit release setting.

An eligible `-c` object or static library member carries Forge IR. On Mach-O this lives in `__DWARF,__forge_ir`. Forge can use it for cross-language link-time optimization with Rust or C. The linker keeps the native object when the portable representation cannot retain its metadata or ELF properties. `--forge-no-embed-ir` omits the payload. Swift's own `-lto=llvm-thin` and `-lto=llvm-full` use native Swift bitcode and its corresponding link command. The store checks the bitcode format before reuse.

### Why the IR after LLVM's optimizer

`-emit-irgen` gives the IR before LLVM's passes. It has coroutines (asynchronous functions, `yield`, `_modify` accessors) that only LLVM's passes take apart, which Forge has no operation for: of eight sample programs (arithmetic, generics, classes, strings, errors, dictionaries, Foundation, `async`), Forge compiles one from that IR, and all eight from what `-emit-ir` gives. LLVM's vectorizer writes vectors wider than a register; Forge takes them apart as LLVM's code generator does.

### `async` and `await`

LLVM splits an asynchronous function where it can suspend, in functions of the `swifttailcc` convention: each gets its context (`swiftasync`), and ends by calling the next one, or the caller's continuation. On AArch64 macOS Forge compiles them as swiftc does:

- the context is in `x22`, an actor or another `self` in `x20`. An error that an asynchronous function throws is in `x20` too, where the caller's continuation takes it as its `self` (`x21` has the errors of synchronous functions only);
- the last call is a jump, always, and the function that makes it takes its own stack arguments away: a chain of calls of any depth uses no stack. A call that cannot be a jump is refused, never made a call that returns;
- the frame keeps the context just below the frame record, and bit 60 of the saved `x29` says so, which is how debuggers, crash reports and Instruments find the tasks that wait. For a target older than macOS 12 the bit comes from the runtime (`swift_async_extendedFramePointerFlags`), as in swiftc's code. These frames are described in DWARF when compact unwind has no words for the registers they save.

Swift handles objects that use asynchronous calling conventions unsupported by Forge, including those on x86-64 and Linux.

## Options

| Option | Effect |
|---|---|
| `--forge-mode=<mode>` | `forge` (default) compiles supported optimized objects with Forge. `cache` stores swiftc's objects. `off` runs swiftc alone. A flag overrides `FORGE_SWIFT`, which takes precedence over `FORGE_SWIFT_MODE`. |
| `--forge-explain` | Say on stderr what Forge compiled and how long it and swiftc took, what the store had, and why swiftc compiled |
| `--forge-frontend=<swiftc>` | The swiftc to run. Default: `FORGE_SWIFT_BIN`, or `swiftc` on `PATH` |
| `--forge-no-embed-ir` | No `__DWARF,__forge_ir` in the objects |
| `--forge-help` | Forge's options (`--help` is swiftc's) |

A script named `swift` or `swiftc` on `PATH` may run `forge swift "$@"` or `forge swiftc "$@"`: Forge then runs the next program of that name on `PATH`, and says so and stops when there is no other.

Forge's options come before swiftc's arguments. When the swiftc found is a mise shim, `forge swiftc` runs the swiftc that `mise which swiftc` names.

## The store

The key of an object holds:

- the frontend command of the plan, word for word: it names the target, the SDK, the level, the module and the files;
- the contents of `swift-frontend` and an identity for the driver, using the selected Xcode driver binary when available or the driver's version output otherwise,
- on Apple targets, the SDK path and contents of `SDKSettings.json` and `SystemVersion.plist`,
- every source file of the command, by content (the code of one file depends on the others of its module);
- the bridging header (`-import-objc-header`) and what it includes between quotes, transitively, by content (a line that ends in `\` goes on in the next one, as for Clang);
- the working directory;
- the variables that change what the frontend does: `SDKROOT`, `DEVELOPER_DIR`, `TOOLCHAINS`, `MACOSX_DEPLOYMENT_TARGET`, `CCC_OVERRIDE_OPTIONS`, `LIBRARY_PATH`, and all that begin with `SWIFT`;
- the mode, the `forge` binary, and the `FORGE_*` settings of its code generation.

### Linux

Linux builds can use a Swift installation from `PATH` without Xcode, `SDKROOT` or a mandatory `-sdk`. Forge locates Swift's resources under the installation prefix.

An explicit sysroot (`-sdk DIR`) enters the key by content, with the names of all its files. An absolute link or one that leads out of it, a special file, more than 10,000 entries or more than 256 MiB disable reuse. Clang then takes no header from the host, with one exception: if the sysroot has no GCC, it uses the one next to itself. For a Swift in `/usr` that is the GCC of the host, so the key also has the `/usr/TRIPLE/include` directories described below and, with C++ interoperability, all the directories of the host. With a GCC next to a Swift installed elsewhere, nothing is stored.

Without one, or with `-sdk /`, Clang takes the headers of the host. The frontend's dependency file does not name them, since the modules of the C library are `[system]` modules. The key has the name, size, inode and times of every file in `/usr/local/include`, `/include` and `/usr/include`, through links, so objects are compiled again after an upgrade of `libc6-dev`. C++ interoperability adds the installations of GCC in `/usr/lib/gcc`, `/usr/lib/gcc-cross`, `/usr/lib64/gcc` and `/opt/rh`. More than 10,000 files disable reuse. A direct build whose SDK only `SDKROOT` names is not stored.

A GCC can have the C library of its target in `/usr/TRIPLE/include`, like the cross compilers of Debian and Ubuntu (`libc6-dev-arm64-cross`). Clang reads it before `/usr/include` when it finds that GCC. The key has each of these directories whose triple is one of Linux, whatever the target, and the installations of GCC in `/usr` as soon as there is one. In C, the key does not have those next to a GCC of `/opt/rh` (`/opt/rh/*/root/usr/TRIPLE/include`), which Clang prefers to the one in `/usr` when no sysroot is given. A Swift in `/usr` that has a GCC beside it takes that one first.

Forge does not analyze the headers of these directories, nor those of the directories `CPATH` and its relatives name. If one includes a file outside of them (`#include "/opt/lib/config.h"`, or a path through `..`) from a `[system]` module, neither the key nor the dependency file has that file, and an edit of it goes unseen. Keep such files in one of the directories, or build with `--forge-mode=off`.

For Linux cross compilation with `-resource-dir`, Forge includes the names and contents of the external Swift `linux` and `shims` trees in the key. A newly installed module can change a `canImport` result. Symbolic links, more than 10,000 entries or more than 256 MiB disable reuse. The C headers come from the explicit sysroot or from the host, as above.

For an SDK-less Linux target, Forge asks the driver for the jobs on every build. The store can reuse native and Forge objects whose dependencies are covered. Swift ELF objects preserve protected exports, protected references to other partitions, linker retention and the `.swift1_autolink_entries` section. The weak stub for inlined methods keeps each module's vtable aliases even when the linker sees several copies. Forge reruns `swift-autolink-extract` on the planned objects before linking, including after a store hit. Other extraction plans stay with swiftc.

### Validation and reuse

Warnings are kept with the object and said again when it comes from the store. The link always runs with fresh input paths. Eligible macOS links reuse the validated Apple linker command. `FORGE_CC_LINK_PLAN=0` keeps those links on Clang.

Forge checks the frontend dependency file against the key. It skips storage if an input changed during compilation or lies outside the tracked inputs and selected toolchain resources. Direct Swift builds can track joined `-Xcc -DNAME` and `-Xcc -UNAME` arguments from the native compiler. C++ interoperability uses native code generation and can reuse objects with bounded `-I` trees. The key covers file contents and missing paths. Symlinks, special files, unbounded searches, unknown compiler flags, unresolved include queries, and headers or module maps that name a file outside these trees disable reuse. Clang resolves the names in a linked file from the directory of the link, so a header or a module map reached through a link to another directory also disables reuse when it names other files. Additional framework paths or untracked Clang options also leave compilation to the native tools when caching is the only requested service.

In a package, an edit that changes a source file runs swiftc's frontend again on its module. Forge then compiles only the files whose LLVM IR changed, and takes the other objects from the store by the text of their IR. An object, a module or its documentation that comes out the same stays in place with its time, as with swiftc, so SwiftPM does not link again.

When Forge does not compile a module for a reason that lasts, the store keeps swiftc's object under the same key, so the next build does not ask again. After a failure that may not happen again (a timeout, no IR), nothing is stored. `forge store gc` collects these entries like the others.

The store trusts whoever can write in it, as it does for Rust: its entries are checked against corruption, not forgery ([Security](security.md)).

## Packages: `forge swift`

SwiftPM owns package resolution, scheduling and linking. Release builds, tests and runs use Forge's frontend by default. Swift handles scripts, `package` operations, the REPL and ordinary debug builds. On macOS, Forge can enter the selected Xcode SwiftPM tool through `xcrun` directly. Custom launchers, toolchain overrides and `--forge-mode=off` retain the original dispatch.

```sh
forge swift build -c release                            # Forge objects
forge swift --forge-mode=cache build -c release         # cached swiftc objects
forge swift run -c release app --its-option
forge swift --forge-explain test -c release -Xswiftc -enable-testing
```

Forge's options (`--forge-mode`, `--forge-explain`, `--forge-no-embed-ir`, and `--forge-frontend=<swift>` for the `swift` to run) come before swift's command. `--forge-explain` says, once swift is done, what became of each module:

```text
forge swift: Core: compiled by Forge in 13.0 ms (3 objects, 132 functions; swiftc wrote the IR in 522.0 ms; 40182 bytes of .forge.ir), stored
forge swift: app: from the store (1 object, compiled by Forge)
```

SwiftPM resolves the package, plans the build and links, with either of its build systems (`swiftbuild`, the default of Swift 6.4, and `native`), and swiftc's driver plans each module. Forge uses the driver's `-driver-use-frontend-path` option so incremental builds, the dependency graph, macros, plugins and test bundles stay under SwiftPM's control.

On a fresh macOS package build or test with the default Xcode SDK and build system, Forge can prepare the SDK file metadata cache while SwiftPM plans the build. Only a Swift Build task with the same tool, SDK and output under the new scratch directory can receive it. Swift Build still runs the normal validation step. Existing cache directories, explicit SDKs and custom toolchains are left alone.

With Apple's system Swift, Forge can start SwiftPM from a mirror of the selected Xcode toolchain. This lets SwiftPM reuse successful host and target compiler help and version queries. Target information still comes from the live host. The mirror uses the selected swiftc for driver jobs and keeps the installed plugin and runtime search paths. Executables continue to work after removal of the cache. Both build systems can use this in Forge mode. Cache mode also uses it for optimized builds with an explicit `--build-system native`. Verbose commands, explicit SDKs, toolchain overrides and `--forge-mode=off` bypass the mirror.

- What is in the store comes back after `.build` is deleted, in another build of the same package at the same path: the objects, the module (`.swiftmodule`, `.swiftdoc`), the dependency files and the diagnostics of each target together.
- The `native` engine and some Linux builds pass implicit search directories. Forge tracks eligible absolute module and header paths by content, with limits of 10,000 entries and 64 MiB per search. It checks the dependency files and scans again before storing the results. An input that appears during compilation can prevent publication. The selected Apple platform and toolchain are already covered by their own identities.
- For a `.systemLibrary` target, SwiftPM names only the module map. Forge puts the directory of the map in the key, with its headers. The dependency file leaves out the headers of a `[system]` module and those that say `#pragma GCC system_header`. If one of them can read a file outside the directories in the key (through an absolute path, `..`, or a name that a macro makes), Forge stores nothing, and `--forge-explain` names the file. An `extern module` whose map is outside these directories has the same effect.
- SwiftPM test targets can enable cross-import overlays and index system modules. When Swift produces an index, Forge preserves the unit output paths and leaves the objects out of the store so the frontend runs the indexer each time.
- Swift generic code can temporarily save and restore its stack around values of dynamic size. Forge accepts balanced scopes with a known set of live allocations at every control-flow merge. If the saved pointer escapes or the paths disagree, Swift handles the object.
- In optimized builds for ARM64, Swift functions with the same machine code can share a strong body that the linker cannot replace. Each keeps its own aligned entry point. A stack trace or a profile may name the shared body. `-Onone` or `FORGE_NO_ICF=1` disables sharing.
- At O3, when a non-leaf function has more than four call sites, Forge normally caps the base inlining threshold at 10 outside loops. Setting `FORGE_INLINE_THRESHOLD` overrides both the usual base threshold and this limit. Other inlining rules still apply.
- A release object with a `noinline optnone` function keeps the frontend's optimizations for its other functions. Forge compiles that partition at O0 and omits its link-time IR so the protected function stays unoptimized. `--forge-explain` identifies such partitions.
- For optimized builds on macOS and Linux, the selected Swift frontend can finish any rejected partitions from its optimized IR, including a module with no Forge objects. This avoids repeating type checking and optimization for the whole module. A failure or an additional diagnostic triggers the original source compilation. The log distinguishes mixed objects from a module compiled entirely by one compiler.
- On ARM64 with Xcode or a Linux Swift installation, Forge limits further SIL inlining into large callers when generating IR for a partitioned whole-module SwiftPM release build. This applies to a normal `-O` build with implicit debug information. It leaves `-Osize`, `-Ounchecked`, primary-file jobs, custom frontends and Swift's own object generation unchanged.
- SwiftPM requests `-g` by default in release builds. In the default mode, Forge emits line tables for source locations. On macOS and with the Linux ARM64 toolchain it requests those tables directly during IR generation. Use `-Xswiftc -g`, `--debug-info-format` or `--forge-mode=cache` for Swift's full debug information.
- For link-time optimization with Rust or C, take the static library of `--build-system native` (`libCore.a`), or the objects of the default build system in `.build/out/Intermediates.noindex`. The library the default build system makes has passed through `ld -r`, which leaves out what is in `__DWARF`, Forge's IR with it.
- swift runs alone with `--toolchain`, `--toolset`, `--swift-sdk` or `--destination`, and when `SWIFT_EXEC` is set: they can name another compiler.

### Builds that swiftc's driver plans

`-incremental`, `-enable-batch-mode`, `-output-file-map`, `-num-threads` and build-system protocols such as `-parseable-output` stay with swiftc's driver. It decides which files are dirty and schedules the frontends. Each cached primary still depends on every source the frontend sees, including sources listed in files.

For a recognized optimized link on macOS and Linux, the driver can reuse temporary objects even if it gives them a fresh scratch directory. The key keeps each filename and its place in the command. An explicit object destination, extra output, debug information, unknown option or driver override keeps the full path in the key.

The driver looks for its tools and the standard library around the frontend it is given. That is a copy of the toolchain made of symbolic links, in `.build/forge-swift` for a package and in Forge's home (`cache/swift-frontend`) for `forge swiftc`, where `swift-frontend` is `forge`. Copies not used for 30 days go when another is made. Every command of the driver's reaches the toolchain's frontend as it is, except the ones that compile optimized objects (`-frontend -c`). Their key has, beside what the key of an object has:

- the content of the files that list others (response files, `-filelist`, `-output-filelist`, `-supplementary-output-file-map`), not their names, which change with each build;
- every module the map of `-explicit-swift-module-map-file` names, by content, and every other file an option names (`-fmodule-file=NAME=FILE`, ...). Relative paths start at the working directory, as for the frontend, and nothing is stored when a module of the map is not there;
- `CPATH` and its relatives. A command that names all its modules looks for no header itself. For another, the names, sizes and times of all the files in these directories are in the key, up to 10,000 files; with more, nothing is stored.

The frontend's dependency file must refer to a tracked input, a known toolchain resource or a header covered by a compiled Clang module in the key. Implicit header reads via `-Xcc -include`, `-imacros`, `-include-pch` or a bridging header disable storage in this path. Unknown options leave the job with Swift. When an object-only link job has an empty supplementary map, the key can omit the random part of an Apple driver scratch directory while retaining the ordered destination names.

If a directly launched frontend cannot find a header or module, Forge retries through swiftc's driver so the frontend inherits the launcher's `CPATH`. Implicit modules from these directories share a persistent Clang module cache under `$FORGE_HOME/cache/swift-modules`. Its path depends on the compiler, SDK, target and header directory contents. Compiled modules remain available to `dsymutil` after the frontend exits and when the store restores debug objects. This prevents a same-size header edit within one second from reusing a stale compiled module. An explicit `-module-cache-path` remains the caller's choice.

## What stays swiftc's

Swift handles commands without a Swift source file, standalone module emission, parsing, type checking, assembly, LLVM IR and bitcode emission, and driver queries such as `--version` and `-print-target-info`. The driver also handles flags or schedules Forge cannot model.

The Swift frontend produces unoptimized objects, debug objects, native LTO bitcode and C++ interoperability objects. It also handles unsupported targets and constructs such as 16-byte atomics, certain wide vector comparisons, dynamic stack allocation and `fp128`. The store can retain these outputs when all required inputs are known. Forge compiles a whole object at a time. A different object in the same build can use another backend.

Forge supports AArch64 and x86-64. An Xcode build that invokes swiftc directly stays with that compiler. Install the selected Swift toolchain and the target's libraries, SDK or sysroot as required by Swift. A compile error returns Swift's diagnostics and exit code.

## Settings

| Variable | Effect |
|---|---|
| `FORGE_SWIFT` | `forge` (default), `cache` or `off`. `FORGE_SWIFT_MODE` is an alias when `FORGE_SWIFT` is unset. |
| `FORGE_SWIFT_BIN` | The swiftc to run. `forge swift` runs the `swift` next to it |
| `FORGE_NATIVE_TIMEOUT` | Seconds Forge may take on one module before swiftc compiles it (default 120) |

`FORGE_SWIFT`, `FORGE_SWIFT_MODE` and `FORGE_SWIFT_BIN` leave Rust build keys and the whole-program cache unchanged.
