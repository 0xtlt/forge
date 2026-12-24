# Engineering notes

Concise internal design notes for Forge's store, Windows targets, unwinding, and x86-64 inline assembly. For user guides see the [README](../README.md), [CLI reference](cli.md), [Architecture](architecture.md), and [Cross-compilation](cross-compilation.md).

## Design

`forge` runs as Cargo's `RUSTC_WRAPPER`: Cargo keeps dependency resolution, scheduling, fingerprints, and build scripts, while `forge` selects the backend per unit, checks the content-addressed store, and otherwise runs `rustc` and caches its outputs.

Each unit records its configuration scope in Cargo's dep-info so changing the backend, `--llvm`, or codegen `FORGE_*` flags rebuilds only affected units:

- Target code depends on the backend plugin and its options.
- Host code compiled by LLVM (build scripts; proc-macros under `--no-host-macros`) does not depend on the Forge plugin.
- Metadata-only units (`check`, `clippy`) depend only on path-affecting settings.

Plain `cargo check` (e.g. from rust-analyzer) and `forge build` share the same `target/` directory: metadata, build scripts, and host-only proc-macros are reused across both without recompiling, while target artifacts compiled by plain Cargo are invalidated by their missing configuration ID.

**Unit keys** are domain-separated BLAKE3 digests over `rustc -vV` and path, plugin content hash, arguments, Cargo crate environment, SDK variables, codegen `FORGE_*` variables, working directory, `OUT_DIR` contents (normalizing compiler probe paths), `rerun-if-changed` directory trees, codegen input files, `--extern` artifact IDs, and dep-info source/env inputs. Outputs get adjacent `.id` sidecars binding key and content hash. Outputs that embed the target directory or use non-portable incremental codegen are not stored. On MSVC, debug-info object paths are remapped to `/forge-objects` and stripped host binaries link with `/DEBUG:NONE /Brepro`.

**Store layout & security.** Blobs live under `v2/blobs/<blake3>` and are cloned copy-on-write (`clonefile`, `FICLONE`, ReFS block cloning) or hardlinked/copied into `target/`. Every hit verifies BLAKE3 digests before files reach `target/`. Directories are `0700`, files are written atomically (`0600`) without following symlinks, and `forge store verify` quarantines damaged or unexpected entries under `v2/quarantine`. `forge store gc` holds `v2/gc.lock` (shared by builds, exclusive for GC) and evicts final links before libraries to stay within `store.max_size`.

### Workspace crates in several checkouts

Workspace builds canonicalize the workspace root to `/forge-workspace` in keys (remapping debug info and `file!()` to `.` via `--remap-path-prefix` and `-Wl,-oso_prefix,.` on macOS) and `OUT_DIR` to `/forge-out-dir/<crate>`. Units that embed the checkout path, read `CARGO_MANIFEST_DIR`, run under `clippy`, or set custom `--remap-path-prefix` stay tied to their checkout.

Outside CI, portable zstd incremental sessions (`v2/incr/` and `v2/incr-packs/`) cache clean workspace incremental directories (solid V2 `.zst` packs below 4 MiB or without reusable blocks; 1 MiB block-deduplicated V3 `.chunk` packs for larger/repeating sessions up to 1 GiB, after leak-scanning for checkout/target paths). Store hits lazily record a pending pointer under `<incremental>/.forge-pending/` and materialize the session on the first warm edit. If `rustc` crashes after restoring a session, Forge drops the restored session and retries clean without marking the crate LLVM-only. `FORGE_RELOCATE_WORKSPACE=0` disables workspace relocation.

## Windows

### Windows ARM64 MSVC

`aarch64-pc-windows-msvc` emits COFF objects with COMDAT sections, `.pdata`/`.xdata` unwind info, TEB TLS, and Microsoft ARM64 variadic layout (opt-in via `FORGE_EXPERIMENTAL_WINDOWS=1`). Run `scripts/windows/run.sh` with `WINDOWS_LINKER` / `WINDOWS_RUNNER` when cross-testing.

Known limits: Rust panic unwinding is not yet supported on ARM64 MSVC, and named homogeneous float-struct parameters in LLVM-compiled variadic callees use a different layout from MSVC.

### Windows x64 GNU

`x86_64-pc-windows-gnu` supports hosting both `rustc_codegen_forge.dll` and `forge.exe` under MinGW-w64 (opt-in via `FORGE_EXPERIMENTAL_WINDOWS=1`). It implements Win64 positional calling convention, COFF COMDATs, `.pdata`/`.xdata` SEH unwinding (MinGW personality + LSDA), PE TLS, DLL imports, `___chkstk_ms` stack probes, and whole-program LTO.

For stripped release builds, the packaged backend can re-emit function/data-sectioned archives for `std`/`core`/`alloc` via nightly `llvm-tools` so MinGW `ld` drops unused system DLL imports. Differential testing runs via `scripts/windows/test-x64.ps1`, `scripts/windows/test-x64-ffi.ps1`, and `scripts/windows/test-x64-rust-abi.ps1`, and release packaging via `scripts/windows/package-release.ps1`.

### Windows x64 MSVC

`x86_64-pc-windows-msvc` shares the Win64 ABI and AMD64 COFF writer (opt-in via `FORGE_EXPERIMENTAL_WINDOWS=1`), probing frames with `__chkstk`, using `rust-lld` (`lld-link`) when cross-linking, and implementing `panic=unwind` via MSVC C++ EH (`forge_codegen::wineh` outlines cleanup/catch funclets with `.pdata` ranges and `__CxxFrameHandler3` `FuncInfo`, matching `rust_panic&` through `__forge_eh_catch_typeinfo`).

## Unwinding

`panic=unwind` is supported on `aarch64-apple-darwin`, `aarch64-unknown-linux-gnu`, `x86_64-apple-darwin`, `x86_64-unknown-linux-gnu`, `x86_64-pc-windows-gnu`, and `x86_64-pc-windows-msvc`.

- **IR:** Invoking calls are ordinary `call` instructions followed by `invoke normal, unwind pad` (`catch pad` for `catch_unwind`); pads begin with `landingpad`. `forge_ir::unwind::split_unwind_edges` gives each unwind edge its own argument-free pad before codegen.
- **Optimizer:** `fnattr` infers `nounwind` bottom-up; `cfg_simplify` turns `nounwind` invokes into jumps and drops resume-only pads; `chain_resumes` forwards inlined `_Unwind_Resume` chains directly; `dse` preserves caller-visible stores before unwinding calls.
- **Backends & objects:** Calls end their machine block so live values sit in callee-saved registers or stack slots across unwind edges. Pads receive the exception pointer in `x0` (AArch64) or `rax` (x86-64). Mach-O emits compact unwind with `rust_eh_personality` and `__TEXT,__gcc_except_tab` LSDAs; ELF emits per-function `.gcc_except_table.*` sections and `.eh_frame` FDEs with `zPLR` indirect PC-relative personality references (`DW.ref.rust_eh_personality`) in address order.

## Inline assembly on x86-64

`crates/rustc_codegen_forge/src/asm_x86_inline.rs` assembles eligible `asm!` blocks once per distinct template via `cc -c` and passes them to `forge-x86_64` as calls to synthetic imports named `__forge_x86_asm_<hex>` followed by `_`-separated tokens:

| Token | Meaning |
|---|---|
| `i<t><n>` | Next call arg goes in register `n` before the code (`<t>`: `q` GPR, `s`/`d`/`v` XMM) |
| `s` | Next call arg is a `symbol_addr` referenced by relocations (never materialized) |
| `tls` | Next call arg is a `tls_addr` for an ELF local-exec relocation |
| `o<t><n>` | Next call result comes from register `n` after the code |
| `kg<n>` / `kx<n>` | Code clobbers GPR / XMM `n` |
| `r<offset><kind><arg>a<addend>` | 32-bit reloc at `offset` against `arg`: `c` call, `p` RIP-rel, `g` GOT, `t` TPOFF32 (`m` prefix for negative addends) |
| `t` | Code may use the stack or read `rbp` (forces aligned `rbp` frame) |
| `a<bytes>` | Code alignment (power of two, 2..=64) |

`forge-x86_64` (`src/asm.rs`, `src/lower/asm.rs`) emits `MInst::Asm` in place, staging `r11`/`xmm15` operands through per-asm slots, reserving `align - 1` NOPs before `place_aligned_asm`, and rewriting single register-only legacy SSE `addpd`/`mulpd` bytes to VEX under AVX. Templates with other sections, `.org`, alignment >64, symbol definitions, non-operand symbol refs, wide vector operands (`ymm`/`zmm`), or `may_unwind` fall back to an assembled SysV wrapper (rejecting raw `rsp`/`rbp`/bare-`rip` reads there).

Blocks with `label` operands (`asm goto`) lower via `exit_stubs` in `crates/rustc_codegen_forge/src/asm.rs`: each label stub records its index (0 = fallthrough, `k` = `k`-th label) in a free GPR (in-place) or wrapper slot/return register, and the caller switches on that index after writing outputs.
