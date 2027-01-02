# `forge blood`

Build and run host executables and static archives with the official [Blood v0.0.28](https://github.com/anomalyco/blood/releases/tag/v0.0.28)
distribution, its standard library and Forge's optimizer and code generator.
Forge also supports [v0.0.26](https://github.com/anomalyco/blood/releases/tag/v0.0.26),
[v0.0.25](https://github.com/anomalyco/blood/releases/tag/v0.0.25)
and [v0.0.19](https://github.com/anomalyco/blood/releases/tag/v0.0.19).
Keep each release's `std-store` beside its own `blood` executable. Install
Clang for the host. The reference hosts are macOS arm64, Linux arm64 and
Linux x86-64.

Forge compiles supported application objects by default. Blood still owns
the package graph and runtime. See the [bgrep 0.1.9 results with Blood 0.0.26](benchmarks.md#blood),
the [CLI reference](cli.md#forge-blood) and [Blood packages and mixed-language modules in Forge Hub](hub.md#blood-packages).

```sh
forge help blood                              # Forge options
forge blood --help                            # Blood's help
forge blood check                             # Blood's diagnostics
forge blood --forge-explain build --release -o app
forge blood build --release --emit staticlib --rt-prefix dsp_rt --emit-header dsp.h -o libdsp.a
forge blood run --dev -- "one argument"
forge blood run --release hello.blood -- arg
```

Run package commands in the directory containing `package.blood`. Pass Forge options first. The program's arguments after Blood's `--` stay intact. For a complete example, run the following from the Forge checkout with `forge` and `blood` on `PATH`.

```sh
cd crates/forge-tool/tests/blood
forge blood --forge-explain run --release -- 10
# total=20
```

| Option | Effect |
|---|---|
| No mode selected | Use Forge for supported host executables and `--emit staticlib` archives. Pass other commands and outputs to Blood with the original arguments. |
| `--forge-mode=forge` | Require Forge code generation and a verified application link or static archive for `build` and `run`. |
| `--forge-mode=cache` | Cache Clang's application objects. Unsupported command shapes run directly under Blood. |
| `--forge-mode=off` | Invoke the official compiler directly, including its own caches and backend selection. |
| `--forge-frontend=PATH` | Select `blood`. Defaults to `FORGE_BLOOD_BIN` or `blood` on `PATH`. |
| `--forge-explain` | Show the producer, store result, BLAKE3 object digest and verified link count on stderr. |
| `--forge-no-embed-ir` | Omit Forge IR from optimized objects. Level zero already omits it. |

Set `FORGE_BLOOD` to `forge`, `cache` or `off` to select the default. A command-line mode wins. `BLOOD_CC` can select a native Clang driver. An explicit launcher disables reuse of Clang-produced objects. The default mode preserves self-profiling and explicit Blood settings for native backends, LTO, the daemon on older releases, direct linking and the object cache by running Blood alone when needed. By default on Linux, Forge looks for the highest numbered executable Clang on `PATH`. A non-executable file of the same name earlier on `PATH` cannot hide that driver. `FORGE_STORE` and `FORGE_NATIVE_TIMEOUT` work as for the other IR frontends.

## Compiler boundary

Blood owns package discovery, dependencies, type checking, language semantics, standard library, runtime and the native link. The adapter uses the `BLOOD_CC` jobs from the actual executable build. A standalone `--emit ir` export does not describe that link.

For each LLVM IR unit defining Blood application functions, Forge lowers the full module with `forge-llvm-ir`, optimizes at the requested level and emits a native object. Optimized objects carry a `Blood` IR payload by default. On Linux x86-64, Forge can also compile and cache optimized support IR for the host, including the shared runtime. Clang handles other support jobs, native sources and custom compiler overrides for support units. A module that just declares the application entry cannot satisfy strict mode.

Forge selects the LLVM IR and Clang job path, disabling direct dev code generation, in-process libLLVM, the host-wide object cache, the build daemon on older releases and native LTO for intercepted builds. The helper has a Clang basename so Blood can select LLD and safe identical code folding on Linux. For paths that fit a kernel interpreter line, a regular driver delegates to Forge and forwards the Clang configuration probes from Blood 0.0.25, 0.0.26 and 0.0.28. For other paths, or if the file system there does not allow execution, Forge uses an alias and leaves receipt eligibility to Blood. For eligible release builds on Linux x86-64, Forge can reuse a Clang link plan and invoke LLD directly when the versioned tools match and no compiler override is in effect. Within one build, Forge can replay a repeated verbose linker lookup after checking Clang's actual answer, search paths and tool identities. It keeps both output streams intact. Other builds keep the Clang link path. Forge's store keys cover the IR bytes, effective compiler flags, compiler identities, Forge settings, mode and payload policy. An edit that leaves a unit's IR unchanged can still hit.

For v0.0.26 and v0.0.28, Forge accepts the fixed `-ffile-compilation-dir=.` and
`-fdebug-compilation-dir=.` options and includes both in the object key.
It preserves the spin-loop instructions emitted for structured concurrency
(`ISB SY` on AArch64 and `PAUSE` on x86-64) and the `std.mem.volatile_zero`
compiler memory barrier.

On the default stripped Linux x86-64 release link, Forge can inline hidden `fastcc` integer functions across verified application objects at `-O3`. It recompiles callers with direct calls inside loops using the embedded IR. Small links can import scalar leaves. In a nested loop, a call with at least twelve integer arguments and a constant can also justify importing a larger body. Forge limits code growth, checks each caller's signature and CPU features, and verifies the rebuilt ELF definitions and references. Each imported function keeps its unique owner. Data and runtime calls still resolve to their original symbols. The linker keeps the owners and selects the shared source locations.

`--forge-explain` lists each changed object's digest as `linked=`. Only the complete link can reuse that copy. An edit reuses independently compiled units and checks the new link again. Explicit LTO settings, profiling and `--forge-no-embed-ir` disable the import.

For the standard stripped x86-64 Linux link, Forge asks LLD to keep code on separate pages. On a matching PIE up to 16 MiB, it can replace the two adjacent writable load segments with one before Blood hashes the staged output. This saves one mapping at startup and costs one extra 4 KiB file page in addition to the alignment padding. Virtual addresses, TLS, immediate binding and the page boundary protected by GNU RELRO stay intact. The same layout applies when restoring a link from verified objects. A custom compiler driver or link recipe keeps its own layout.

Before linking, Forge checks the actual object bytes in Blood's link response against the objects it compiled for this build or an earlier one, including store hits. A missing, discarded or unverified application object fails the build. `--forge-explain` reports verification after a successful link. A program can then return a nonzero exit status normally.

For `run`, Blood starts a launcher in private staging. The kernel invokes Forge directly, through a short private alias under `/tmp` if the store's path has spaces or is long. The store must allow execution. A `run` that keeps nothing (see below) needs it in both the staging directory selected by `TMPDIR` and `/tmp`, and changing `TMPDIR` alone cannot fix a restricted `/tmp`. This preserves names such as `app.config` on Linux and loader settings such as `DYLD_LIBRARY_PATH` on macOS. Blood still filters `BLOOD_PROFILE_*`. Forge checks the digest of the linked executable, runs it under the file name Blood chose, which its help and errors show, and removes its build overrides. Nested commands inherit the caller's settings. The launcher and its configuration contain no saved environment values. Forge removes staging on normal exit and handled interruptions. A hard kill or machine crash can leave temporary files behind.

## Static libraries (`--emit staticlib`)

`forge blood build --emit staticlib` (and Blood's `--staticlib` alias) compiles host static archives with Forge's optimizer and code generator. Pass `-o OUT` and optionally `--rt-prefix <NAME>` and `--emit-header <PATH>`:

```sh
forge blood --forge-explain build --release --emit staticlib --rt-prefix dsp_rt --emit-header dsp.h -o libdsp.a
```

- **Command rules**: `--emit staticlib`, `--rt-prefix` and `--emit-header` are build-only options. `--rt-prefix` and `--emit-header` require `--emit staticlib`, and `--emit staticlib` requires `-o OUT`. `--pgo` is not supported with `--emit staticlib`. In default or `cache` mode, invalid or unsupported combinations pass through to Blood; `--forge-mode=forge` rejects them with an error.
- **PIC and shared-safe TLS**: Staticlib application shards (and eligible support shards on Linux x86-64) compile with position-independent, shared-safe TLS (`R_X86_64_TLSGD`, lazy binding) so the resulting archive can link into both executables and shared libraries (`cdylib` / `c-shared`). Staticlib shards omit embedded IR and disable direct LLD and cross-unit LTO imports.
- **Trap handling with `_setjmp`**. Blood can wrap an `@export` in a trap handler that calls `_setjmp`. Forge sends the entire shard containing this returns-twice call to Clang, even under `--forge-mode=forge`. In dev builds Blood can inline the user's function body into that wrapper, so Clang also compiles the inlined code. Other unsupported IR still fails strict mode.
- **Verified staticlib receipts**. After a partial rebuild, Forge checks the archive against the objects compiled this time and the still-present objects from the previous build. For loose members it compares the object digests. With `--rt-prefix`, Blood combines the objects into `prelink.o`, so Forge checks the complete set of application symbol definitions against the recorded input shards. The receipt counts both new and reused objects. An unchanged build must also match the recorded archive digest and file mode.
- **Mixing Blood with Rust and other languages**: See [Blood packages in Forge Hub](hub.md#blood-packages) to connect Blood libraries and executables with Rust, C, C++, Zig, Go, Swift, Objective-C and Objective-C++ through typed `fh1` contracts and automatic per-module `--rt-prefix` isolation.

## Incremental builds

Blood tracks the sources, packages, native inputs, flags and environment of a build. Forge lets it reuse earlier results, but only those of the same compilers. `blood/` in the Forge store has a private Blood database for each combination of the Forge executable and settings, mode, Blood, native Clang (with its shared libraries, SDK and selecting environment) and current directory. The stock compiler never sees that database, and Forge never uses the project's own.

- **No change**: Blood finds its product up to date and starts no compiler. Forge then requires the output's digest to be the one it recorded for the same command line. `--forge-explain` reports `retained` objects.
- **Edit**: Blood compiles the units it finds changed. Every application object in the link still needs a record of its compilation, by digest.
- **`run`**: Blood keeps the launcher, and Forge the last 16 programs, by digest. On Linux, Blood 0.0.25, 0.0.26 and 0.0.28 pin workspace programs by file descriptor. Forge executes the verified file through `/proc/self/fd` too. The file keeps the per-process name that Blood chose. Older versions and scripts use a program path. If Forge cannot keep the build once the program has run, such as on a full disk, it warns on stderr and the program's exit status stands. Before that, or for `build`, it is an error.
- **`run` of a script**: Blood 0.0.25, 0.0.26 and 0.0.28 include the emitter, standard library and toolchain in the script key. Forge selects a private cache for each group of settings and validates cached launchers in the supported layouts. This separates settings that change an image (`BLOOD_CPU`, `BLOOD_KEEP_SYMS` and others), `PATH` and `LIBRARY_PATH`. It stores a digest of these. Any other `BLOOD_*` variable, which can be a secret, leaves no trace. The compiler controls reuse within each cache. Blood 0.0.19 can reuse a script after the linker at the same path changes.
- **Damage**: Forge names the result it cannot verify, then builds again without the product, and if necessary without the database. It never accepts the result or another compiler's in its place.
- **Damaged database**: Blood repairs its caches, but not the files that an edit starts from. It fails if it cannot read them. If a build fails and these files do not have the contents that the last build left, Forge puts this one database aside and builds once more. The new database stays if that helps. If not, the sources can be at fault, and the old one comes back. Blood's first error stays on the terminal, so an error in the sources can show twice. With `--json`, stdout only has the report of the last attempt, and an earlier one goes to stderr. A program that `run` started never starts again. If a retained executable loses its owner's execute permission, Forge rejects it before starting the program and can relink it.
- **Container images**: a later `RUN`, or a container of the image, goes on with the state of an earlier layer. overlayfs does not rename a directory of a lower layer, so Forge moves its files one by one, which copies them to the current layer. A database that Forge puts aside takes its whole size there, and again in each later layer or container that puts it aside.
- **Concurrent builds** in one directory use up to eight databases. A `run` holds one until the program exits.
- **Killed builds**: Blood can outlive a Forge that was killed, and a signal can also end Blood before its compiler jobs. They hold the database until the last one ends, even if Forge ends with an error, so the next build takes another one, and `forge store gc` leaves theirs. A link of theirs is dropped, so it cannot replace a newer product. A program of `run` that outlives Blood holds nothing: its file in the store can go while it runs. A signal that Forge handles, such as Ctrl-C, casts no doubt on the database. After a hard kill or a crash, Forge cannot tell half an edit from damage: each build that fails is tried twice, until one needs a new database.

A retained object can still need a new link. For full executable reuse,
use a short, private store path without whitespace so Forge can install a
regular compiler launcher. Look for `of the retained product` in the
`--forge-explain` output to confirm that Blood reused the executable.

On macOS, Blood checks the physical path of `ld`. Several launchers in
`/usr/bin` can be hard links to the same file. If the reported path changes,
Blood may link again even when all application objects are retained. For
repeatable checks, select the Xcode tools and SDK together in a subshell.

```sh
(
  export SDKROOT="$(xcrun --sdk macosx --show-sdk-path)"
  export PATH="$(dirname "$(xcrun --find ld)"):$PATH"
  forge blood --forge-explain build --release -o app
  forge blood --forge-explain build --release -o app
)
```

When the compiler digest cache directory is absent, Forge can read the native toolchain in parallel with Forge and Blood. Setting `FORGE_JOBS=1`, `FORGE_THREADS=1` or `BLOOD_JOBS=1` keeps those reads serial.

For a non-interactive Linux `build [ENTRY] --release -o NAME`, Forge can verify an unchanged build without restarting Blood. The optional entry must be a dotted name. An explicit local toolchain (`BLOOD_TOOLCHAIN=local`, `BLOOD_TOOLCHAIN_AUTO=0`) is supported. Scripts, runs, frozen builds and custom toolchain files go through Blood. A candidate build holds its output until Blood exits so Forge can check for a successful report with no diagnostics. Only a shortcut hit reports `unchanged package inputs verified` under `--forge-explain`.

For a standalone package, Forge requires a simple manifest with the default source root and no dependencies or FFI. It reads regular Blood source files recursively. A regular `package.blood` in a subdirectory marks a separate package, as in Blood. Forge checks that boundary on each build. It skips a real top-level `.git/` directory and regular `README.md`, `AGENTS.md`, `.gitignore`, `.gitattributes` and `.c` files. Unknown files, symlinks, special files, compile-time inputs or an oversized tree send the build through Blood.

The workspace shortcut is limited to Linux x86-64, a matching versioned Clang and LLD pair, an explicit entry, literal local members (including trailing `/*` and `/**` globs) and default source roots. Forge inventories all member trees. It rejects external dependencies, custom batches, opaque inputs and native sources in the selected packages. An FFI symbol grant alone can be eligible. Each linked object must have an application or support IR attestation, or be a recognized standard input. Forge reconciles LLD's dependency file with the ordered library searches, including the supported system linker scripts. It rechecks higher priority candidates even when they were dangling links. Unknown objects, scripts or search rules send the build through Blood.

Forge hashes member sources before and after the build under short Linux read leases. A lease excludes existing writers, including writable shared mappings. The workspace shortcut requires tmpfs, ext4 or Btrfs, working read leases, settled file versions and unchanged manifests. On XFS, overlayfs or a volume that refuses the lease, Blood checks the build itself and can still reuse its native receipt. Forge coordinates builds by output path, fingerprints the staged executable before publication and checks its contents, mode and identity through an open descriptor after publication. On a hit it rehashes the executable and rechecks the inputs and the output path before returning. The standalone object-only restore below does not apply to workspaces.

For the standard packs imported by hard link, a change to the file stamps forces a fresh content check. An additional link alone leaves the bytes unchanged.

Forge checks the database state, product contents and full file mode, recorded link receipt and object attestations. In a terminal Blood prints its own report and can use its own receipt after the same checks pass. It checks the identities of Blood, Clang and the adjacent standard store. A `std-store.current` pointer beside the invoked or resolved binary or in its `../share/blood/` disables the shortcut. Forge follows Blood's Linux linker search, including versioned `ld.lld`, unversioned `ld.lld` and the fallback `ld`. It checks the selected path, resolved path, file identity and content digest, including a linker beside Clang when present. The key covers the native link environment, including `LLD_VERSION`, `LD_LIBRARY_PATH`, `LD_RUN_PATH`, `SOURCE_DATE_EPOCH` and `TZ`. A request for `LLD_REPRODUCE` bypasses the private database and the shortcut so LLD can write the requested archive. Forge leaves ambiguous inputs to Blood. If a previously saved shortcut fails these checks, Forge withholds the old native receipt so Blood links again. Blood can still reuse unchanged objects.

If the database and output are both missing, the same standalone checks can identify a previous set of objects in the Forge store. For the default stripped Linux x86-64 link with LLD, Forge records the order and digests of the link inputs and the expected product digest and mode. It reads the verified objects from the store and any required archive from the installed standard library. The object list includes the data-only ELF anchor used by Blood 0.0.25, 0.0.26 and 0.0.28. Forge accepts the exact default library lists of the supported releases. Forge runs Clang again with the checked link options and rechecks the inputs. It publishes only a byte-identical result with the original mode, without replacing an existing file. The index contains no executable. A missing object, a different link recipe or a failed check sends the command through Blood. This path reports `relinked from verified objects` and keeps its own proof separate from Blood's native receipts.

The first build in a new directory can take matching application and support objects from the Forge store. Their keys are separate. Support objects never count towards the application link check. Forge turns off Blood's host-wide object cache.

Forge uses a temporary database, and relinks each time, if `BLOOD_CC` names a script or something other than Clang, if a variable such as `CCC_OVERRIDE_OPTIONS`, `CC_PRINT_OPTIONS` or `COMPILER_PATH` changes what Clang does, if `blood/` is a symbolic link or others can access it, or for a `run` whose store path cannot be in a launcher (whitespace or an interpreter line above 254 bytes on Linux 5.1 and later, 126 bytes elsewhere). These Clang environment overrides also disable the Clang object store in cache mode.

Blood v0.0.26 and v0.0.28 can pin their standard store by digest in `backing.seal`. Older
releases use a backing pack. Forge checks the files in the active database
layout before reusing a build.

`--offline` on `build` and `run` (Blood 0.0.26 and 0.0.28) keeps Forge active. Forge passes it on, and Blood decides whether every dependency is available. These builds do not use the unchanged-build shortcut above.

In Blood 0.0.25, 0.0.26 and 0.0.28, `--read-only-store` requires an accepted head. Run `blood check` after an edit and use `--slot NAME` consistently to select a named store. `--frozen` controls dependency resolution. In Blood 0.0.19, `--frozen` checks the accepted head. Forge leaves these options to Blood and skips its own retained database. A `build` with one of them keeps its compiler driver in the staging directory selected by `TMPDIR`. Select a file system that allows execution. On one mounted with `noexec` the build still works through the alias, but Blood 0.0.25, 0.0.26 and 0.0.28 cannot check the Clang configuration through it, so it can repeat work that a receipt would save. Forge itself must be installed outside such a file system, and a `run` always needs execution there (see [Compiler boundary](#compiler-boundary)). When a workspace run can publish a launcher, Forge keeps that launcher in private staging.

A native PGO build also skips database reuse because Blood cannot inspect a Forge profile.

### Disk space

A database takes from 13 MB for a small package to 700 MB for an application in a large workspace, and 63 MB more if Blood is installed on another file system and cannot link its files there. Linked files do not count, as removing them frees nothing. Together they have a limit: `store.max_size` if it is set (`forge store config set --max-size 20G`), else 10 GiB, the default of the host-wide cache that Forge turns off. As for the C/C++ object cache, the limit is for `blood/` alone, and not shared with the rest of the store. If Forge cannot read `$FORGE_HOME/config.toml` or its `max_size`, or does not trust the file, it says so and no limit applies until that is fixed: the file may have a higher one than the default. Other settings there do not matter for this, even if one is invalid.

Above the limit, databases go until the others take 90% of it: first any that is above it on its own, then the least recently used ones. One unused for 14 days goes in any case. An eviction only costs time: the next build in that directory starts with an empty database.

- **Builds** apply both rules before they start a new database, and at their end if they measured their own. They do that if they compiled or linked anything, or if it was last measured at least five minutes ago. The size of each database is on record, so other builds, such as one with nothing to do, look at no file for this. An interrupted build leaves it to the next one that applies the limit, but a `run` does it once its program ends, also with Ctrl-C. If another process is choosing what to remove, a build waits at most two seconds, then goes on without this step.
- **`forge store status`** measures and counts the databases. **`forge store gc`** measures them too, and takes `--max-size`, `--all`, `--lock-timeout` and an `--older-than` below 14 days.
- **What stays**: a database that a build or its program still uses, the last one used of the others if it fits the limit on its own (`forge store gc` removes that one too if it has to), and any file that Forge did not put in `blood/`, unless it is inside the `db/`, `cache/`, `builds/`, `programs/` or `objects/` of a database that goes. Forge follows no symbolic link in it. Your outputs are elsewhere.

The limit is not exact:

- Databases in use count, but stay.
- If those leave too little room for the last one used of the others, both stay. With a limit of 1 GB and a `run` that holds 700 MB, a build of 700 MB elsewhere keeps its database for the next build, and the two take 1.4 GB. Once the program ends, the next cleanup makes up for it. Until then, builds in two other directories can remove each other's database.
- If the system does not let Forge delete a file of a database that goes, all the rest of it goes. `forge store gc` and `forge store status` count what is left, `gc` says why and ends with 1, and each cleanup tries again. No other database goes for it. Builds in that directory keep nothing while such a rest is in their way.
- Nothing goes while neither `forge blood` nor `forge store gc` runs.
- A database that is above the limit on its own goes at the end of its build, which says so, and the others stay. Each build in that directory then starts over, so raise `store.max_size` if it is too small for one.
- Every store (`FORGE_STORE`, `[store.projects]`) has its own `blood/` and its own limit.

## Native profile-guided optimization

Select `--forge-mode=forge` for Forge profiles. With no mode selected, Blood handles native PGO. Use a separate training directory for each application and build configuration. In strict mode the requested profile format is Forge's `.fprof`. For example, from `crates/forge-tool/tests/blood` with the compiler on PATH:

```sh
export FORGE_BLOOD=forge
profiles=$(mktemp -d)
forge blood --forge-explain build --release --pgo generate="$profiles" -o train
./train 1000
forge blood --forge-explain build --release --pgo use="$profiles" -o optimized
./optimized 10
```

The first build instruments Forge application modules with atomic edge counters. Normal process exit writes a file per module. A crash or forced termination can lose counts. The runtime honors `FORGE_PGO_GEN_OUT` if set. The second build reads a file or merges a directory of `.fprof` files. It snapshots the merged counters once and includes their digest in application object keys. Training again can cause a cache miss at the same path. On a miss, explain output reports the actual instrumented or matched functions, including hot and cold counts for profile use. A hit reuses the already profiled object and verifies its receipt again. No speedup is implied.

- `--pgo` is a **build-only** Blood option. Use `off`, `generate`, `generate=DIR` or `use=PATH`. Bare generation uses the build working directory. Explicit settings override the environment. For `run --release`, use the environment and unset both PGO variables to disable profiling.
- `BLOOD_PGO_USE` takes precedence over `BLOOD_PGO_GENERATE`. Empty values, `0`, `no`, `false` and `off` disable a variable. For generation, `1`, `yes`, `true` and `on` select the default directory. Other values name the output directory. Active PGO settings require release mode. Blood builds default to release and runs default to dev.
- Missing, corrupt, empty and incompatible profiles fail strict builds. All functions in each profiled module must match. Retrain after source or compiler changes. Blood's native support modules remain unprofiled. Use `--forge-mode=off` for LLVM `.profraw` and `.profdata`. Cache mode passes active Blood PGO requests directly to Blood.

## Scope

- The adapter follows the job layout and symbol conventions of [Blood 0.0.28](https://github.com/anomalyco/blood/tree/c3b7430d145ebedb7248e0b92a86780d14c8c211), [Blood 0.0.26](https://github.com/anomalyco/blood/tree/5e39bf1df33b6f948a10ad29dc8060682bf0233d), [Blood 0.0.25](https://github.com/anomalyco/blood/tree/427981f4d5a53da52eaa1f70b75170bd23c2de46) and [Blood 0.0.19](https://github.com/anomalyco/blood/tree/2d107f137191b2c89b36998034017627a48fbf34). Other versions can change these conventions.
- Forge passes `check`, `new`, `guide`, `map`, `show`, `pkg`, `toolchain`, `lint`, `cache`, `help`, `version`, `fmt` and `lsp` to Blood. With no mode selected, `load`, `update`, `daemon` (older releases), `test`, `bench`, `profile`, `--symbols`, explicit databases, cross targets, other non-executable outputs (`cdylib`, `ir`), instrumentation and native LTO also go directly to Blood.
- Strict mode refuses `BLOOD_COMPTIME_NATIVE=1` and `BLOOD_COMPTIME_DIFF=1`. Cache mode passes unsupported requests directly to Blood.
- On x86-64, Forge compiles each function for the processor Blood names (`BLOOD_CPU`, `x86-64-v3` by default). A name such as `haswell` stands for its x86-64 level. `native` and options such as `-mavx2` add the features Blood lists. Strict mode refuses intrinsics beyond these and options the IR does not reflect, such as `-mno-red-zone`.
- Runtime-sized volatile fills, including slice `std.mem.volatile_zero`, use guarded volatile stores. With AVX2, long fills use a short byte prefix to align the destination. Each full 128-byte group uses four disjoint 32-byte stores. The tail uses whole 32-byte vectors, then 8-byte words and individual bytes. Slices shorter than a word use the byte loop directly. Large volatile copies and moves remain unsupported.
- Large aggregate loads, stores, field updates and extractions can use private copies above 256 scalar leaves. The limit is 1 MiB per value, a 2 MiB temporary frame budget per function including alignment, and alignment up to 64 bytes. Indirect calls retain the source ABI. Large first-class arguments, returns, phis, selects and volatile aggregate accesses can still be refused. This does not establish support for self-hosting Blood.
- On arm64 macOS, Forge refuses a function or a call with an `i1`, `i8` or `i16` member of an aggregate on the stack, or an array of one member with `alignstack`, if `clang -O0` and optimized Clang disagree about its place ([details](cli.md#llvm-ir-input-experimental)). A dev build links objects of both compilers. No module of Blood 0.0.19 that was examined has such an argument.
- Forge objects lack Clang's source-level debug information. Unsupported IR is an error in strict mode (except for the targeted `_setjmp` trap-firewall fallback in `--emit staticlib` mode). By default, a refused application module goes to the native compiler with its original flags. Forge verifies the object at link time and names its producer on fresh and retained links. The default and strict modes use different databases. A failed link or a program exit never triggers a switch of compiler.
- [Hub](hub.md#blood-packages) supports both standalone Blood executables and mixed-language Blood libraries and executables through typed `fh1` contracts. Blood remains responsible for each Blood package's own dependencies.

## Reproduce the checks

This recipe uses a temporary toolchain and the unmodified upstream examples. Run it from a Forge checkout with the pinned Rust toolchain, Git, curl, shasum and Clang installed.

```sh
(
  set -eu
  tmp=$(mktemp -d)
  trap 'rm -rf "$tmp"' EXIT
  tmp=$(cd "$tmp" && pwd -P)
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) host=macos-arm64 ;;
    Linux-aarch64) host=linux-arm64 ;;
    Linux-x86_64) host=linux-x86_64 ;;
    *) echo "Use a reference host" >&2; exit 2 ;;
  esac
  url=https://github.com/anomalyco/blood/releases/download/v0.0.28
  asset=blood-0.0.28-$host.tar.gz
  (
    cd "$tmp"
    curl -fsSLO "$url/SHA256SUMS.txt"
    printf '%s  SHA256SUMS.txt\n' 4aeba791cf32f29ca111e3b9774d04d0cbb91a7f79244fd4e271384c8a890150 | shasum -a 256 -c -
    curl -fsSLO "$url/$asset"
    grep -F "  $asset" SHA256SUMS.txt | shasum -a 256 -c -
    tar -xzf "$asset"
  )
  git clone -q --depth 1 --branch v0.0.28 https://github.com/anomalyco/blood.git "$tmp/upstream"
  test "$(git -C "$tmp/upstream" rev-parse HEAD)" = c3b7430d145ebedb7248e0b92a86780d14c8c211
  export FORGE_BLOOD_BIN="$tmp/blood"
  cargo test --locked -j2 --target-dir target -p forge-tool --test forge_blood --test forge_blood_reuse --test blood_cache --test forge_hub -- --test-threads=1
  scripts/ci/blood.sh "$PWD/target/debug/forge" "$tmp/blood" "$tmp/upstream/skills/blood/examples"
)
```

The Rust integration suite checks the multi-file package, stored object and decoded IR, nonzero exits, edits, warm package and script caches, damaged and competing incremental states, named slots, read-only and stale heads, generic specialization after edits, structured concurrency in dev and release, nested commands, environment settings, Linux linker selection, Hub and strict rejection. The script compares stdout, stderr and exit status for `hello`, `top3`, `byte_keys`, `bytes` and `filter`. Each example file is copied byte-for-byte into a package with its own entry point.
