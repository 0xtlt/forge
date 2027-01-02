# Architecture

Forge separates the build driver from code generation. The `forge` binary
wraps Cargo for Rust and provides [language drivers](cli.md#language-drivers)
for C, C++, Objective-C, Objective-C++, Zig, Go, Swift and Blood. Each driver
works with the language's own build tools and can reuse results from the
shared store. [Forge Hub](hub.md) schedules modules and generates bindings
from typed interfaces. Blood packages currently build as standalone targets.

The compiler core works on a shared SSA representation. Its optimizer and
backends do not link libLLVM. Several drivers read textual LLVM IR produced
by external compilers. Go has its own integration with the Go compiler.
See [ARCHITECTURE.md](../ARCHITECTURE.md) for the design rationale.

## Crate map

| Crate | Role |
|---|---|
| [`forge-ir`](../crates/forge-ir) | SSA IR with block parameters: flat `Vec` storage, `u32` handles, 32-byte instructions. Builder with on-the-fly SSA construction, text format and parser, verifier, CFG / dominator / loop analyses |
| [`forge-opt`](../crates/forge-opt) | Target-independent optimizer: inlining, scalar, memory and loop passes, vectorizers. See its [README](../crates/forge-opt/README.md) |
| [`forge-codegen`](../crates/forge-codegen) | Target-independent machine layer: the `TargetIsa` trait, triples, i128 legalization, register allocator, parallel moves, stack protector |
| [`forge-aarch64`](../crates/forge-aarch64) | AArch64: instruction selection, Apple / AAPCS64 / Windows ABIs, frames, encoder. See its [README](../crates/forge-aarch64/README.md) |
| [`forge-x86_64`](../crates/forge-x86_64) | x86-64: instruction selection, System V and Win64 ABIs, frames, encoder |
| [`forge-wasm`](../crates/forge-wasm) | wasm32: Forge IR to relocatable WebAssembly objects (Linking Convention v2) for `wasm-ld` / `rust-lld` |
| [`forge-object`](../crates/forge-object) | Object writers: Mach-O, ELF, COFF, plus DWARF line tables and identical-code folding |
| [`forge-interp`](../crates/forge-interp) | Reference interpreter and random program generator, used for differential testing of passes |
| [`forge`](../crates/forge) | Facade: verify, optimize, parallel code generation, object bytes. `lookup_isa(triple)` picks the backend |
| [`forge-lto`](../crates/forge-lto) | Link-time optimization over the modules that C and C++ objects carry, without rustc: one module from the objects of a link. The plugin shares its symbol and call rules |
| [`rustc_codegen_forge`](../crates/rustc_codegen_forge) | The rustc plugin: MIR -> Forge IR, rustc integration, whole-program LTO |
| [`forge-tool`](../crates/forge-tool) | Cargo wrapper, shared store, IR tools and drivers for `cc`, `c++`, `zig`, `go`, `swift`, `swiftc` and `blood`. `hub` builds module graphs and `std` manages optional libraries |
| [`forge-llvm-ir`](../crates/forge-llvm-ir) | Parses textual LLVM IR in Rust, checks target and ABI constraints and lowers supported constructs to Forge IR |
| [`forge-cc-native`](../crates/forge-cc-native) | Experimental standalone C frontend for LP64 targets. It parses C directly, separately from the Clang-based `forge cc` driver |
| [`forge-iface`](../crates/forge-iface) | Validates Hub contracts, computes layouts and fingerprints, and generates bindings |
| [`forge-allocator-core`](../crates/forge-allocator-core), [`forge-allocator-os`](../crates/forge-allocator-os), [`forge-allocator-abi`](../crates/forge-allocator-abi) | [Forge Alloc](forge-alloc.md) engine, operating system support, Rust and C entry points |
| [`forge-allocator`](../crates/forge-allocator) | Standalone Rust application entry point for `ForgeAlloc` |
| [`forge-std`](../crates/forge-std), [`forge-rt`](../crates/forge-rt) | [Forge Std](../crates/forge-std/README.md) module selection and shared `CompactStr` string type |
| [`forge-hash`](../crates/forge-hash) | [Hashes](hash.md), message authentication and fast table hashing |
| [`forge-regex`](../crates/forge-regex) | [Regular expressions](regex.md) with SIMD literal search, lazy DFAs and a Thompson VM |
| [`forge-serde`](../crates/forge-serde), [`forge-serde-derive`](../crates/forge-serde-derive) | Serialization and deserialization traits and derive macros |
| [`forge-json`](../crates/forge-json), [`forge-std-json`](../crates/forge-std-json) | [JSON](json.md) implementation and its versioned C ABI |
| [`forge-yaml`](../crates/forge-yaml), [`forge-toml`](../crates/forge-toml) | YAML and TOML readers and writers |
| [`forge-time`](../crates/forge-time), [`forge-log`](../crates/forge-log) | [Fixed-offset time](time.md) and [structured logging](log.md) |

## Compilation pipeline

```text
forge-tool
  +- Cargo, language drivers and the shared store
  +- Forge Hub -> forge-iface -> bindings and module builds

Inputs to Forge SSA IR
  Rust                                -> rustc MIR -> rustc_codegen_forge
  C, C++, Objective-C, Objective-C++  -> Clang -> forge-llvm-ir
  Zig, Swift, Blood                   -> native frontend -> forge-llvm-ir
  Go                                  -> compiler overlay -> selected Go SSA
  C (experimental)                    -> forge-cc-native

Forge SSA IR -> forge-opt
  +- forge-codegen -> forge-aarch64 or forge-x86_64
  |    +- forge-object -> Mach-O, ELF or COFF
  +- forge-wasm -> relocatable WebAssembly objects
```

The available targets depend on the driver. Each native build tool keeps
control of linking. All nine drivers use Forge by default for supported
builds. [Go](go.md) sends eligible functions to Forge and keeps its object
format, runtime metadata and linker. [Swift](swift.md) uses Forge for
supported optimized jobs and keeps ordinary debug builds with Swift.
[Forge Alloc](forge-alloc.md) and [Forge Std](serialization.md) are optional
libraries, independent of the choice of frontend. The `forge-std` dependency
always includes `forge-rt`, `forge-serde` and the token-based derives.
Three formats are enabled by default. `full` adds allocation, hashing, time,
logging and regex. The allocator module and `forge-allocator` both re-export
the same `ForgeAlloc` from `forge-allocator-abi`.

For Rust, `rustc` handles parsing, type checking, borrow checking,
monomorphization and codegen unit (CGU) partitioning. The plugin lowers
MIR to `forge_ir::Module` per CGU. `forge::compile_module` runs on
`rustc_codegen_ssa` workers and hands objects back to rustc for linking.

With [experimental dev relinking](cli.md#relinking-dev-builds), Forge compares libraries in one of two ways.

**Per item, without Cargo incremental.** The compiler always publishes its fresh metadata, and each dependent decides for itself. Next to the metadata the backend writes a *map*: a hash for each item a dependent can observe, split into its outline, definition, body and body with locations, plus the names in each module, the inherent methods, the trait impls and the exported symbols. For each crate it also writes the *reads*. It wraps rustc's queries about other crates and records which item and which part each one asked for, along with every name in the sources and the modules imported with a glob. A query that Forge doesn't know, or one about a whole crate, counts as reading everything. On the next build the wrapper compares the old and new maps in the places that were read. If none differ it restores the saved outputs, and replaces the hashes of the dependencies inside the saved metadata.

Metadata refers to another crate's items and macro calls by number. rustc chooses those numbers anew in each build. The map gives the number rustc wrote for each of their hashes. For the reads, the backend runs rustc's encoders over the values in the metadata tables, in file order, checking the bytes and noting where they put foreign numbers (`relink/metadata/sites.rs`). Before restoring a library, Forge looks up each of those hashes in the current maps and patches the saved metadata. This includes indirect dependencies. A missing hash or a number that needs a different number of bytes means a compile.

Most numbers follow the order of the sources. The first 127 need only one byte, so the backend gives those to definitions that stand for nothing. Otherwise a new item would push another one over that limit, and its users would compile.

The backend keeps the path hashes of the last build, by which it recognizes impls, and the order of source files. It arranges for rustc to number the files of known modules first so that adding a module doesn't move later files. A record started from nothing gets a new identity, which is a part of the map: if it is lost or damaged, all dependents compile.

Impls have no name, and neither do the `const _` blocks many derives put theirs in, so rustc counts them within their module. That count is in the symbols of their functions and in the path hashes by which two builds are compared. Right after name resolution the backend replaces it (`relink/impls.rs`) by a hash of the trait and type, as they are spelled. An inherent impl goes by its type, and where there are several also by one of its items; it keeps its number for as long as one of its items is still there. So an impl or a derive added above others doesn't rename those. rustc's counter can't be set, so the backend counts to the number with definitions it throws away: there are 65,536 numbers, and a crate with more than a quarter as many impls keeps rustc's.

Code that dependents compile a copy of has the source locations of its panics in it, so a line added above a generic function would change the object of each crate that calls it. At opt-level 0 and without debug info, the library defines those locations itself, in one table for each such function (`relink/locations.rs`), and a copy refers to an entry of the table. The entries are the places in the function's generic MIR that can ask for a location, in order. That MIR is compared without positions, so a reused copy and a new table agree on them, and linking is enough to report the new line. The table's name contains which blocks the entries belong to, and is a part of the body's hash. Where a copy can't tell which entry it needs, it has the location in it as before, and records that it read the body with locations.

`cargo check` and Clippy generate no code. There the backend is LLVM's with a guard around it, and it writes the map and the reads when rustc asks it for the target CPU, which is after the analysis and the metadata. Cargo changes the time of a check's metadata file once the check is over, and dependents may already have started. So they recognize the file by its inode, length and crate hash.

**The whole interface, with Cargo incremental.** A library without a previous candidate announces its metadata immediately. Otherwise the wrapper waits only for the backend's interface fingerprint at the start of codegen. A match lets it publish the **kept** metadata before Cargo starts dependents. A session-local record identifies the announced metadata while the rlib is still being built. Only on success does the wrapper patch the rlib stub to agree with the announced crate hash and save reusable outputs. The incremental compiler keeps the fresh metadata as its own work product.

The backend walks from what dependents can name or resolve to everything that leads to: effectively public items, impls, lang and diagnostic items, and externally visible symbols. The pinned compiler's metadata tables say which values rustc wrote for each definition. The backend encodes those values again with rustc's own derived encoders and hashes the result, so a new field or variant can't be missed. (Both ways of comparing use these values; the map keeps them per item.) Only identities are replaced: a definition becomes its path hash, an allocation the hash of its contents, and a span, expansion or hygiene context a number in order of first use. Encoding a local definition adds it to the walk. A private item that nothing public leads to never enters the hash and doesn't renumber anything that does.

An impl of a private trait or for a private type joins once both are reached. Before that, trait selection in another crate can't pick it. Exported MIR is walked after all other definitions, with its locations. An unknown table, a value that can't be encoded or a shape the walk doesn't know gives no proof, and dependents compile.

The last part of the proof is the hashes of the dependencies. `verify` ignores that one, because it compiles against fresh dependencies; all other parts must match. Per item, it compares the whole map and the whole metadata instead, with those hashes replaced. Shared generic instances are compared as a set: the new library must still have every instance a dependent could have linked to. New ones don't matter, because retained metadata doesn't list them. All of this depends on the exact rustc encoder: a different version needs a new audit, not just a version bump.

Retained metadata includes its own source line tables. For exported MIR without a table of locations, macro definitions and expansions, and caller-location shims, Forge compares file identity, span length, hygiene and both endpoints by line and column (bytes and Unicode characters). Public macro tokens and their expansion parents also need file offsets and source hashes: downstream proc macros can inspect `Span::byte_range()` and `source_text()`.

Dependents only evaluate the MIR of a constant, or of a `const fn` without optimized MIR. A free constant without generics was already evaluated here, so its value is hashed and the positions in its MIR are left out. For the others positions are left out if the MIR makes no call that could pass on its location: no `#[track_caller]` function, intrinsic, trait method or function pointer.

Forge cannot use rustc's incremental span hash directly: it can use parent-relative offsets or truncated columns. After an edit that hash doesn't see, usually a comment, rustc keeps the old metadata, and its source hashes disagree with this compile's source map. Such a proof can only confirm the previous one: if they match, dependents stay valid, and otherwise everything compiles and Forge saves nothing for the library. Each fresh interface gets a new session generation, even if incremental rustc emitted identical metadata bytes. Only a matching proof lets dependents keep using the old generation.

A workspace library that cannot be relinked itself, such as one built with LLVM, always runs rustc. Forge identifies it by a hash of its fresh metadata, its sources and its configuration instead of its file time. The configuration matters because such a library can re-export a proc macro whose behavior changed. The sources matter because incremental rustc can keep metadata that holds an old source hash.

Dependents can restore local outputs or rerun the native linker with saved objects and today's rlibs. Cargo still schedules each dirty unit; Forge does not edit its fingerprints.

Relink keeps two kinds of macro evidence separate. It writes the ordinary **transitive** impure-macro and manifest-reader sidecars for the metadata it announces, the final archive and any restored outputs. For **local** reuse it checks rustc's expansion IDs from the previous successful compile of the same inputs, including calls that returned no tokens. An impure or manifest-reading expansion, or an incomplete report, requires a fresh compile but does not prevent comparison of the resulting interface. A consumer that did not expand those macros can still skip rustc. The published askama and sqlx macros are an exception: `relink/macros.rs` knows which files they look for, and hashes what can't be seen in dep-info, such as the list of templates or an empty migration directory. Only a macro library whose dep-info names its sources in Cargo's registry counts as published. That only holds if the sources have the call, so the report also names each call that another crate's macro made or defined, with the macros in between (`called` lines). Where that could have named an input, the crate is compiled.

The impl names and the metadata format depend on the exact compiler. `relink/rustc-commit` names the one they were checked against. The plugin only has this code if it is built for that commit (`forge_relink` in `build.rs`), and `forge` only turns relinking on for it. The backend also notes when it starts and ends each of these steps, so a crash in one costs the record and not the build.

- **Shared IR.** Unwinding uses one terminator (`invoke`) after an ordinary call. Each instruction is a fixed-size enum, and variable-length operands share one pool.
- **Reuse rustc's MIR optimizer.** rustc already inlines and does GVN and SROA on MIR. Forge's passes handle what MIR cannot: CSE on address arithmetic, inlining after monomorphization, mem2reg after inlining, LICM, bounds-check elimination.
- **Crate-wide optimization.** Optimized builds use rustc's local-ThinLTO hooks: the CGUs come back unoptimized and are linked into one module, so inlining crosses CGU boundaries and duplicated `#[inline]` bodies are optimized once.
- **Parallelism.** Each CGU is lowered on rustc's thread pool and compiled on a worker. Functions inside a module are independent, so the backend also fans out per function. Threads come from a jobserver shared by every `forge` build on the machine.
- **Direct encoding.** Instruction selection emits machine instructions that are encoded straight to bytes, with no assembler and no textual round-trip.

Adding a target means writing a new `forge-<isa>` crate that implements `TargetIsa`, plus an object writer in `forge-object` if the format is new. The IR, optimizer, register allocator and rustc frontend are target-independent.

## The front-end and the store

`forge` sets itself as Cargo's `RUSTC_WRAPPER`, like sccache does. Cargo keeps doing dependency resolution, scheduling, fingerprints and build scripts. `forge` sees every rustc invocation, so it can choose the backend per crate and fall back to LLVM for a crate it cannot compile.

- **The store** (`~/.forge/store`) holds one blob per distinct content and one manifest per unit. Files are cloned in and out with APFS `clonefile` on macOS, `FICLONE` on Linux filesystems with reflinks and block cloning on Windows ReFS (Dev Drive), so a hit costs no disk space. Other filesystems copy.
- **The key** of a unit is a domain-separated BLAKE3 digest over everything that determines rustc's output (see [Security -> What the key covers](security.md#what-the-key-covers)).
- **Workspaces across checkouts.** In store keys, the workspace root is normalized to `/forge-workspace`; in compiler outputs and debug info, it is remapped to `.` so debuggers resolve sources directly from any checkout without configuration. A new git worktree therefore takes its unchanged workspace crates from the store. `FORGE_RELOCATE_WORKSPACE=0` turns this off.
- **Native C/C++ cache.** On Unix, the objects that build scripts compile with `cc`, `clang`, `gcc` (and their C++ variants) are cached in `$FORGE_HOME/native-cache`. If `ccache` is on `PATH`, Forge uses it instead.
- **Zig working caches.** Cargo scripts can reuse private, locked Zig caches on Unix. Forge keeps the requested install path and runs the build graph unless it can verify a closed installation recipe. See [Zig builds from Cargo scripts](cli.md#zig-builds-from-cargo-scripts).

Full design notes: [Engineering notes -> Design](engineering-notes.md#design).

## Whole-program LTO

Forge has its own whole-program mode instead of LLVM's LTO. Each library writes its optimized Forge IR module next to its rlib (`lib<name>.forge-lto`, with large bodies as LZ4 blocks). The executable links every library module into its own, internalizes every function that only Rust code can reach, and optimizes and compiles that one module in parallel.

A native `cdylib` built with `-C lto` needs the IR of every static dependency outside the sysroot. A plain rlib compiled for LTO (`-C linker-plugin-lto`, or without `-C embed-bitcode=no`) also holds a copy of its modules, as it would hold LLVM bitcode. The link uses that copy when the files beside the rlib are missing or do not match, so a compiler cache or build system that only keeps the outputs rustc declares needs nothing else. Builds through `forge` do not pass these flags, and their rlibs hold no copy. Neither does a library that is also a `cdylib` or `staticlib`: keep `lib<name>.forge-lto` alongside its rlib, on both the first build and cache hits. If the link reports `missing Forge LTO IR`, rebuild the affected dependency and preserve both files together.

On x86-64 Linux with glibc, Rust O3 whole-program builds specialize shared helpers in the library sidecars as well as in the final module. This lets the optimizer remove temporary allocations before it saves the library bodies for reuse. With unwinding, both stages use the same inlining budget to account for cleanup paths. With `panic = "abort"`, the library uses the normal O3 call-site and code growth budgets and the linker uses the O3 loop budget. Size profiles, profile-guided builds and explicit inlining thresholds keep their own policies.

For automatic whole-program builds with unwinding, the nightly wrapper shares generic instantiations across crates and uses MIR optimization level 1. This avoids repeating MIR inlining and value numbering on cleanup paths before Forge runs its O3 passes. Both flags enter the unit cache key. Explicit MIR and generic-sharing options take precedence. Incremental builds, test harnesses, build scripts and aborting profiles keep rustc's usual pipeline.

| Setting | Effect |
|---|---|
| Release profile with no `lto` key | `FORGE_LTO=auto` enables whole-program mode for executables on Darwin, Linux (AArch64 and x86-64, glibc and musl) and x64 Windows. Tests are excluded. Libraries that never produced IR stay native without a warning |
| `lto = true` / `"fat"` / `"thin"` in the profile | `FORGE_LTO=1` (rustc itself is told nothing) |
| `lto = false` | Off |
| `lto = "off"` | Off, and rustc gets `-C lto=off`, so it skips the per-crate merge of an optimized crate's codegen units too (each is optimized alone): larger binaries. `forge` warns unless `FORGE_LTO` is set |
| `FORGE_LTO=0` / `local` / `1` / `auto` | Overrides the profile. `0` turns whole-program mode off (preserving `lto = "off"` when set in the profile). `local` keeps whole-program mode off while overriding `lto = "off"` to Cargo's `lto = false` so Forge keeps its per-crate CGU merge (sharing store keys with `lto = false`, without affecting plain `cargo` or `--llvm`). `1` and `auto` enable whole-program mode and also override `lto = "off"` so rustc omits `-C lto=off` |
| `FORGE_LTO_RAW=1` | Libraries write unoptimized modules, and the executable optimizes everything from scratch (more cross-crate inlining, about twice the work) |
| `FORGE_DYLIB_LTO=1` | Same step for a Rust `dylib`. It keeps global what rustc exports and makes the rest local |
| `FORGE_DYLIB_EXPORTS=<list>` | With `FORGE_DYLIB_LTO=1`, narrows every Rust `dylib` crate in the build to comma-separated exact canonical symbol names or trailing-`*` prefixes (without Mach-O's leading `_`, e.g. `__rustc_codegen_backend,rust_metadata_*`), restricting both the LTO export contract and linker exports across normal, cached, fallback, and `-Zno-link`/`-Zlink-only` split builds while preserving `#[used]` constructors and unmerged dependencies |
| `FORGE_LTO_NATIVE=0` | Leaves the C and C++ that `FORGE_CC=forge` and `FORGE_CXX=forge` compiled, and the Zig of `forge zig`, out of the step (see below) |
| `FORGE_LAZY_LIBS=0` | Libraries keep their native objects. By default under `forge`, a plain rlib on Darwin and x64 Windows stops after writing its module, and its object becomes a stub. A link that needs its code compiles the module on demand |

A plain rlib records the modules it wrote, including `.forge-c-ir` for bundled native code. Keep them alongside the matching rlib when copying build products. If a required module is missing, corrupt or from another build, and the rlib holds no copy of it, `FORGE_LTO=1` fails the link. With `FORGE_LTO=auto`, Forge warns on stderr and uses the library's native code when available. It can still optimize the other dependencies if it can scan the library's native objects.

A deferred library has no native Rust object. In `auto` mode, if its Rust module is unavailable, Forge retries with native libraries. If only its `.forge-c-ir` is unavailable, Forge compiles the Rust module on demand and skips whole-program LTO for that link. Rebuild the affected library to restore whole-program optimization.

A dependency without a module (the prebuilt std) is a boundary. With `FORGE_BUILD_STD=1`, std becomes part of the program as well. Each whole-program object is also stored (`lto/<key>/<key>.o`), so relinking an unchanged program skips the optimizer and code generator. After an edit of the program's own crate or of a dependency, the functions it did not change come from a second cache (`crates/forge-ir/src/body_cache.rs`), which holds the functions of the program's latest build, with or without debug information. A function is found again as long as its body, its source lines when it has debug information, and the declarations it reaches are the same: a new function elsewhere compiles alone. `FORGE_TIME=1` prints the hits of each phase, and `FORGE_CGU_CACHE=verify` compiles everything again without the cache, even when the object is stored, and fails when a byte differs. Implementation: `crates/rustc_codegen_forge/src/lto.rs`.

With `FORGE_CC=forge` or `FORGE_CXX=forge`, the step takes in C or C++ as well, and always the Zig that [`forge zig`](zig.md#zig-in-a-rust-program) compiled. A library that bundles a static library writes the C modules it finds in that archive's objects next to its own (`lib<name>.forge-c-ir`), and the executable merges them, with those of the static libraries it links itself. An object is merged whole or not at all, and only when the program reaches it. The merged module defines every global symbol of the objects it took, so the linker never loads them from the rlib. Assembly, files that Forge left to the C compiler, and objects whose symbols are also defined elsewhere stay native. A `staticlib` keeps its C native too, because its archive already holds every object. So does any program whose linker arguments ask for whole libraries (`--whole-archive`, `-all_load`, `-force_load`) or use `--wrap`, which has no effect on calls inside one object. Implementation: `crates/rustc_codegen_forge/src/lto/c_ir.rs`.

In C++, any number of objects define a template, an inline function or a virtual table. The IR marks these definitions (`Linkage::is_odr`), and the merged module has one copy of each, which can be inlined, but from which nothing is concluded about the calls that stay: the linker may keep another object's copy. In an object file they are weak symbols, in COMDAT groups on ELF (`crates/forge-object/src/elf.rs`, `Groups`). When the program links, a function of this kind becomes private to the merged module (`Reach::private_copies` in `c_ir.rs`) if no native object and no export list names it and the source does not compare its address, such as a constructor. Variables, their guards, type information and constants always stay shared. An object whose shared definitions use one of its own `static` variables stays native.

### C and C++ alone

`forge cc -flto` and `forge c++ -flto` link without rustc. Here the order is the other way around: the linker runs first, on the native code of the objects, and says what it loads (`-map` on macOS, `--trace` elsewhere). That list is the program: the order of the objects, the members of archives, the libraries. `forge_lto::program::link` merges the modules of the objects in it, under the same rules as above, and makes local every symbol that no native object, dynamic symbol table or linker option names. The object of the merged module takes the place of the first object it stands for, the linker runs again, and the list of what it loads now is compared with the first one: the same objects and members, each as many times, and their constructors in the same order. So are the exported symbols and the shared libraries of the two programs. An object that `ld -r` joined from code of several compilers is a native one, as its module does not have all of it. A difference, an unknown linker option or any failure means the link of the native objects, which is always valid. The optimized object and its functions are cached under the same store as the objects. Implementation: `crates/forge-tool/src/forge_cc_lto.rs` and `crates/forge-lto/src/program.rs`.

## Environment variables

User-facing variables (`FORGE_HOME`, `FORGE_STORE`, `FORGE_POWER`, `FORGE_THREADS`, ...) are listed in the [CLI reference](cli.md#environment-variables). The variables below tune or debug the backend. They are part of each unit's store key, so changing one recompiles the affected units.

### Debug knobs

| Variable | Effect |
|---|---|
| `FORGE_DUMP_IR=1` | Print the Forge IR of every function to stderr, before optimization |
| `FORGE_DUMP_FILTER=<s>` | Only dump functions whose symbol contains `s` |
| `FORGE_DUMP_MODULE=1` | Print each module to stderr before code generation (input for `crates/forge/examples/compile_ir`) |
| `FORGE_VERIFY=1` | Run the IR verifier (always on in debug builds of the plugin) |
| `FORGE_VERIFY_EACH_PASS=1` | Run the verifier after every pass and panic naming the pass |
| `FORGE_OPT=0..3` | Override the optimization level |
| `FORGE_OPT_DISABLE=pass1,pass2` | Skip passes (bisecting miscompiles) |
| `FORGE_PRINT_AFTER=<pass>\|inline\|all` | Print each function after a pass. `FORGE_PRINT_FUNC=<substr>` limits it |
| `FORGE_TIME=1` | Per-CGU backend timings. Under `forge` they reach its stderr, never rustc's: cargo does not replay them and the store does not keep them, and turning them on recompiles nothing |
| `FORGE_OPT_TIME=1` | Per-pass optimizer timings |
| `FORGE_RA_EDIT_STATS=1` | One `raedits` line per function: the register allocator's copies and moves |
| `FORGE_IR_ROUNDTRIP_MID=1` | Replace every body by its own text, read back, between the two optimizer phases |
| `FORGE_TEST_PANIC=<crate>` | Make the plugin panic in a crate (tests the LLVM fallback) |

### Code generation switches

| Variable | Effect |
|---|---|
| `FORGE_VECTORIZE=0` | No loop or SLP vectorizer |
| `FORGE_WASM_SIMD=1` / `0` | wasm32: `simd128` on / off whatever `-Ctarget-feature` says (`cfg` and vectorizers alike); off also turns `relaxed-simd` off |
| `FORGE_NO_VECTOR_SIMD=1` | Emulate portable SIMD / NEON intrinsics lane by lane |
| `FORGE_NO_WIDE_SIMD=1` | Emulate vectors wider than 128 bits lane by lane |
| `FORGE_X86_EXPOSE=<groups>` | x86-64: expose only these groups of CPU features to run-time detection (`avx`, `avx2`, `fma`, `avx512`, `ext`, or `none`); unset exposes all of them. See [x86-64 CPU features](x86-64-cpu-features.md) |
| `FORGE_NO_V256=1` / `FORGE_NO_V512=1` | x86-64: no `v256` / `v512` instructions inside function bodies (128-bit, resp. 128/256-bit, lowering instead); the `ymm` / `zmm` ABI is kept |
| `FORGE_X86_QRED_ZMM=1` | x86-64 O3: opt into a 512-bit tier for simple contiguous qword min/max scans in AVX512F+VL functions, entered at 128 or more elements. Shorter scans use the YMM/scalar loops, though vector register copies can still use the function's ZMM-sized frame. Off by default; `FORGE_NO_V512` takes priority. |
| `FORGE_NO_CRATE_OPT=1` | Optimize each CGU alone |
| `FORGE_NO_DEAD_BUFFERS=1`, `FORGE_NO_BOUNDED_SLOTS=1` | Keep heap buffers nobody reads, and small ones of a size known at run time (see [`forge-opt`](../crates/forge-opt/README.md)) |
| `FORGE_NO_TAIL_CALLS=1` | No tail calls |
| `FORGE_INLINE_THRESHOLD=<n>` | Inliner threshold |
| `FORGE_UNWIND_CALL_COST=<n>` | Extra inlining cost per call that may unwind |
| `FORGE_NO_UNWIND=1` | Compile without unwinding: no cleanup pads or LSDAs |
| `FORGE_NO_DEBUGINFO=1` | No DWARF even with `-Cdebuginfo` |
| `FORGE_NO_ICF=1` | No identical-code folding in the object writer (as `-Z merge-functions=disabled`), and no merging of duplicate function bodies in `forge-opt` (which `-Z merge-functions=disabled` keeps). Without it, functions fold from `opt-level=2` on (and at `s` and `z`), as with LLVM, and constants from `opt-level=1` |
| `FORGE_NO_DEVIRT=1`, `FORGE_NO_ARGFACTS=1`, `FORGE_NO_FASTPATH=1`, `FORGE_NO_PARAM_MERGE=1`, `FORGE_NO_SPECIALIZE=1` | Turn off individual optimizations (see [`forge-opt`](../crates/forge-opt/README.md)) |
| `FORGE_NO_ALLOC_REDIRECT=1`, `FORGE_NO_ALLOC_FAST_PATH=1` | Executables call the `__rust_alloc` shim, and no direct `malloc` / `free` (64-bit Apple and Linux GNU/musl) |
| `FORGE_AARCH64_FP16=0` | Promote `f16` arithmetic to `f32` on AArch64 (see [`f16`](f16.md)) |
| `FORGE_AARCH64_DOTPROD=0` / `1` | AArch64: without / with `udot`/`sdot` whatever the target's baseline (on for Apple Silicon) |
| `FORGE_NO_FAST_O0=1` | Disable the fast `-O0` backend codegen path (keep full regalloc and AArch64/x86-64 machine passes at `-O0`) |
| `FORGE_X86_NO_PEEPHOLE=1`, `FORGE_X86_NO_EDGE_HOIST=1`, `FORGE_X86_NO_TAIL_MERGE=1`, `FORGE_X86_NO_DISPATCH_COPIES=1` | Turn off x86-64 emitter optimizations |
| `FORGE_NO_INT_SCHED=1`, `FORGE_NO_CCMP_GUARD=1`, `FORGE_NO_EDGE_CSEL=1`, `FORGE_NO_EDGE_COPY_HOIST=1`, `FORGE_NO_NARROW_PEEPHOLE=1` | Turn off AArch64 emitter optimizations |

Every optimizer and emitter switch, with its exact effect and source location, is listed in [Engineering notes -> Use it](engineering-notes.md#use-it).

## Using the plugin without `forge`

```sh
cargo build --release -p rustc_codegen_forge
RUSTFLAGS="-Zcodegen-backend=$PWD/target/release/librustc_codegen_forge.dylib" \
  cargo +nightly-2026-11-13 build --release --target aarch64-apple-darwin
```

Passing `--target` keeps build scripts and proc-macros on LLVM, because they run inside the compiler. `forge` handles that routing (on macOS and Linux glibc hosts it compiles proc-macros and their libraries with Forge too), the LLVM fallback and the store for you.
