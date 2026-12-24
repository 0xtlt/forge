//! `rustc_codegen_forge`: a rustc codegen backend lowering MIR to Forge IR.

#![feature(rustc_private)]
#![allow(clippy::too_many_arguments)]

extern crate rustc_abi;
extern crate rustc_ast;
extern crate rustc_attr_ir;
extern crate rustc_codegen_llvm;
extern crate rustc_codegen_ssa;
extern crate rustc_const_eval;
extern crate rustc_data_structures;
extern crate rustc_errors;
#[cfg(windows)]
extern crate rustc_fs_util;
extern crate rustc_hir;
extern crate rustc_index;
extern crate rustc_lint_defs;
extern crate rustc_metadata;
extern crate rustc_middle;
#[cfg(test)]
extern crate rustc_serialize;
extern crate rustc_session;
extern crate rustc_span;
#[cfg(forge_rustc_1_100)]
extern crate rustc_structures;
extern crate rustc_symbol_mangling;
extern crate rustc_target;

// Prevents duplicating functions and statics that are already part of the host rustc process.
#[allow(unused_extern_crates)]
extern crate rustc_driver;

mod abi;
mod asm;
mod backend;
mod base;
mod constant;
mod driver;
mod intrinsics;
mod lto;
mod num;
mod place;
mod shims;
mod simd;
#[cfg(all(test, unix))]
mod source_tests;
#[cfg(test)]
pub(crate) mod test_support;
mod timings;
mod unit_report;

use std::any::Any;

use rustc_codegen_ssa::traits::CodegenBackend;
use rustc_codegen_ssa::{CompiledModules, CrateInfo, TargetConfig};
use rustc_data_structures::unord::UnordSet;
use rustc_middle::dep_graph::WorkProductMap;
use rustc_middle::ty::TyCtxt;
use rustc_session::config::OutputFilenames;
#[cfg(forge_rustc_1_100)]
use rustc_session::{CodegenBackendInit, EarlySession, IncrCompSession, Session};
#[cfg(not(forge_rustc_1_100))]
use rustc_session::{IncrCompSession, Session};
use rustc_span::{Symbol, sym};
use rustc_target::spec::Arch;

#[cfg(forge_rustc_1_100)]
pub(crate) use rustc_structures::{CrateType, NativeLibKind};
#[cfg(not(forge_rustc_1_100))]
pub(crate) use rustc_session::config::CrateType;
#[cfg(not(forge_rustc_1_100))]
pub(crate) use rustc_attr_ir::NativeLibKind;

#[cfg(forge_rustc_1_100)]
pub(crate) type InitSession = EarlySession;
#[cfg(not(forge_rustc_1_100))]
pub(crate) type InitSession = Session;

pub struct ForgeCodegenBackend {
    #[cfg(not(forge_rustc_1_100))]
    thin_lto: std::sync::atomic::AtomicBool,
    /// When `__FORGE_LLVM_CODEGEN=1`, delegates codegen to LLVM while keeping Forge's metadata decisions.
    llvm: Option<Box<dyn CodegenBackend>>,
}

impl ForgeCodegenBackend {
    fn new() -> Self {
        ForgeCodegenBackend {
            #[cfg(not(forge_rustc_1_100))]
            thin_lto: std::sync::atomic::AtomicBool::new(driver::crate_wide_opt(false)),
            llvm: None,
        }
    }
}

pub(crate) const WASM_MEMORY_SIZE: &str = "__forge_wasm_memory_size";
pub(crate) const WASM_MEMORY_GROW: &str = "__forge_wasm_memory_grow";
pub(crate) const WASM_MEMORY_ATOMIC_WAIT32: &str = "__forge_wasm_memory_atomic_wait32";
pub(crate) const WASM_MEMORY_ATOMIC_WAIT64: &str = "__forge_wasm_memory_atomic_wait64";
pub(crate) const WASM_MEMORY_ATOMIC_NOTIFY: &str = "__forge_wasm_memory_atomic_notify";

pub(crate) fn is_win64(target: &rustc_target::spec::Target) -> bool {
    target.arch == Arch::X86_64 && target.is_like_windows
}

#[inline]
pub(crate) fn layout_align(layout: rustc_middle::ty::layout::TyAndLayout<'_>) -> rustc_abi::Align {
    #[cfg(forge_rustc_1_102)]
    {
        layout.align
    }
    #[cfg(not(forge_rustc_1_102))]
    {
        *layout.align
    }
}

fn init_common(sess: &InitSession) {
    use rustc_session::config::LtoCli;
    #[cfg(forge_rustc_1_100)]
    let lto = sess.early_lto();
    #[cfg(not(forge_rustc_1_100))]
    let lto = sess.opts.cg.lto;
    // `-C lto` (cargo's `lto = true`, "fat", "thin") is Forge's
    // whole-program mode (see `lto`): the crate that links reads the
    // Forge IR its dependencies wrote next to their rlibs (cargo builds
    // them with `-C linker-plugin-lto`) and links what has none (the
    // prebuilt std) from its rlib.
    match (sess.target.requires_lto, lto) {
        (true, _) => sess.dcx().fatal("rustc_codegen_forge does not support targets that require LTO"),
        (false, LtoCli::Yes | LtoCli::Fat | LtoCli::NoParam | LtoCli::Thin) if sess.opts.incremental.is_some() => {
            sess.dcx().fatal("rustc_codegen_forge: `-C lto` needs a non-incremental build (set `incremental = false` in the profile)")
        }
        (false, _) => {}
    }
    // Refuse targets Forge has no ABI / object format for before any
    // code is generated.
    if let Err(e) = backend::check_target(&sess.target.llvm_target) {
        sess.dcx().fatal(format!("rustc_codegen_forge: {e}"));
    }
    if sess.target.arch == Arch::Wasm32 {
        // Unwinding is WebAssembly exception handling (`try_table`,
        // `throw`); Forge has no other scheme for wasm32.
        if sess.opts.cg.panic.unwrap_or(sess.target.panic_strategy).unwinds() && !wasm_exception_handling_enabled(sess) {
            sess.dcx().fatal(
                "rustc_codegen_forge: wasm32 panic=unwind needs the `exception-handling` target feature; drop -Ctarget-feature=-exception-handling or use -Cpanic=abort",
            );
        }
        let cli_cpu = sess.opts.cg.target_cpu.as_deref();
        if let Some(e) = wasm1_error(cli_cpu, sess.target.cpu.as_ref(), &sess.target.features, &sess.opts.cg.target_feature) {
            sess.dcx().fatal(e);
        }
    }
    // Exploit mitigations Forge does not implement must not vanish
    // silently: say which ones the code compiled here lacks.
    for missing in unsupported_mitigations(&sess.opts) {
        sess.dcx().warn(format!(
            "rustc_codegen_forge: {missing} is not implemented by the Forge backend; this crate's code is built without it (use `forge build --llvm`, or drop the flag)"
        ));
    }
    // Validate PGO environment configuration once per rustc process.
    if let Err(e) = pgo_mode() {
        sess.dcx().fatal(format!("rustc_codegen_forge: {e}"));
    }
    // rustc's jobserver client (`jobserver::Proxy`) has installed the
    // `jobserver` crate's `SIGUSR1` handler, which neither restarts
    // reads nor resets itself: macOS cannot report that, so say it.
    backend::ir::threads::trust_existing_sigusr1();
}

impl CodegenBackend for ForgeCodegenBackend {
    fn name(&self) -> &'static str {
        "forge"
    }

    #[cfg(forge_rustc_1_100)]
    fn init(&mut self, sess: &EarlySession) -> CodegenBackendInit {
        // LLVM's target machine features; the rest is what Forge says, so
        // that the MIR rustc writes in the metadata is the same.
        let global_backend_features = match self.llvm.as_mut() {
            Some(llvm) => llvm.init(sess).global_backend_features,
            None => {
                init_common(sess);
                vec![]
            }
        };
        CodegenBackendInit {
            global_backend_features,
            replaced_intrinsics: vec![],
            fallback_intrinsics: vec![sym::type_id_eq],
            thin_lto_supported: driver::crate_wide_opt(sess.opts.incremental.is_some()),
        }
    }

    #[cfg(not(forge_rustc_1_100))]
    fn init(&self, sess: &Session) {
        match &self.llvm {
            Some(llvm) => llvm.init(sess),
            None => init_common(sess),
        }
        self.thin_lto.store(driver::crate_wide_opt(sess.opts.incremental.is_some()), std::sync::atomic::Ordering::Relaxed);
    }

    #[cfg(not(forge_rustc_1_100))]
    fn fallback_intrinsics(&self) -> Vec<Symbol> {
        vec![sym::type_id_eq]
    }

    #[cfg(not(forge_rustc_1_100))]
    fn thin_lto_supported(&self) -> bool {
        self.thin_lto.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn target_config(&self, sess: &InitSession) -> TargetConfig {
        let _ = rustc_codegen_ssa::target_features::internal_target_features::<1>(sess, |feature| std::iter::once(feature).collect(), |_| false);
        let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
        let rust_features = sess.target.rust_target_features();
        let implied = |feature: &str| {
            rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
        };
        let target_features = match sess.target.arch {
            Arch::AArch64 => {
                let host_native = if cpu == "native" { host_aarch64_native_features() } else { Vec::new() };
                aarch64_target_config_features(cpu, &sess.target.features, &sess.opts.cg.target_feature, &host_native, &implied)
                    .into_iter().map(Symbol::intern).collect()
            }
            Arch::X86_64 => {
                let host_native = if cpu == "native" { host_x86_native_features() } else { Vec::new() };
                x86_target_config_features(cpu, &sess.opts.cg.target_feature, &host_native, &implied)
                    .into_iter().map(Symbol::intern).collect()
            }
            Arch::Wasm32 => {
                let mut features: Vec<Symbol> = wasm_cfg_features(cpu, &sess.target.features, &sess.opts.cg.target_feature)
                    .into_iter().map(Symbol::intern).collect();
                for (on, name) in [
                    (wasm_simd_enabled(sess), "simd128"), (wasm_atomics_enabled(sess), "atomics"),
                    (wasm_tail_call_enabled(sess), "tail-call"), (wasm_exception_handling_enabled(sess), "exception-handling"),
                    (wasm_relaxed_simd_enabled(sess), "relaxed-simd"),
                ] {
                    if on { features.push(Symbol::intern(name)); }
                }
                features
            }
            _ => vec![],
        };
        TargetConfig {
            internal_target_features: UnordSet::from_iter(target_features),
            has_reliable_f16: false,
            has_reliable_f16_math: false,
            #[cfg(forge_rustc_1_100)]
            has_reliable_f16b: false,
            has_reliable_f128: false,
            has_reliable_f128_math: false,
        }
    }

    fn print_version(&self) {
        println!("Forge backend version: {}", env!("CARGO_PKG_VERSION"));
    }

    /// rustc's own loader, with every dylib query noted for `forge`'s
    /// wrapper (see `unit_report`). With LLVM generating the code
    /// (`__FORGE_LLVM_CODEGEN`) the guard stays unarmed: such a unit is not
    /// stored whole on the strength of it.
    fn metadata_loader(&self) -> Box<rustc_metadata::creader::MetadataLoaderDyn> {
        let inner = Box::new(rustc_codegen_ssa::back::metadata::DefaultMetadataLoader);
        Box::new(unit_report::GuardedLoader::new(inner, self.llvm.is_none()))
    }

    fn has_mnemonic(&self, _sess: &Session, mnemonic: &str) -> bool {
        mnemonic == "ret"
    }

    fn provide(&self, providers: &mut rustc_middle::util::Providers) {
        if let Some(llvm) = &self.llvm {
            return llvm.provide(providers);
        }
        let _ = DEFAULT_PARTITION.set(providers.queries.collect_and_partition_mono_items);
        providers.queries.collect_and_partition_mono_items = partition_mono_items;
    }

    fn target_cpu(&self, sess: &Session) -> String {
        if let Some(llvm) = &self.llvm {
            return llvm.target_cpu(sess);
        }
        match sess.opts.cg.target_cpu {
            Some(ref name) => name,
            None => sess.target.cpu.as_ref(),
        }
        .to_owned()
    }

    fn codegen_crate(&self, tcx: TyCtxt<'_>) -> Box<dyn Any> {
        if let Some(llvm) = &self.llvm {
            return llvm.codegen_crate(tcx);
        }
        if let Err(e) = lto::check_cli_crate_types(tcx.sess, tcx.crate_types()) {
            tcx.dcx().fatal(e);
        }
        if let Err(e) = lto::check_dylib_exports() {
            tcx.dcx().fatal(e);
        }
        // For the tests of what `forge` does when the plugin panics.
        if std::env::var("FORGE_TEST_PANIC").is_ok_and(|c| c == tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str()) {
            panic!("FORGE_TEST_PANIC: asked to panic in this crate");
        }
        if timings::enabled() {
            timings::backend_started(tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE).as_str());
        }
        driver::note_deferred_deps(tcx);
        if let lto::Role::Link { paths, .. } = driver::lto_role(tcx)
            && std::env::var_os("FORGE_LTO_ONLY").is_none() {
                // The crate's source, as rustc hashed it while reading: all
                // the cache needs to guess that nothing changed.
                let mut hint = lto::Key::new();
                for f in tcx.sess.source_map().files().iter().filter(|f| f.cnum == rustc_hir::def_id::LOCAL_CRATE) {
                    hint.field(format!("{:?}", f.src_hash).as_bytes());
                }
                let program = format!("{:x}", tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64());
                lto::prefetch(paths, hint.hex(), program);
            }
        driver::lower_ahead(tcx);
        Box::new(rustc_codegen_ssa::base::codegen_crate(driver::ForgeDriver, tcx))
    }

    fn join_codegen(
        &self,
        ongoing_codegen: Box<dyn Any>,
        sess: &Session,
        incr_comp_session: Option<&IncrCompSession>,
        outputs: &OutputFilenames,
        crate_info: &CrateInfo,
    ) -> (CompiledModules, WorkProductMap) {
        if let Some(llvm) = &self.llvm {
            return llvm.join_codegen(ongoing_codegen, sess, incr_comp_session, outputs, crate_info);
        }
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        if let Some(session) = incr_comp_session {
            // The `-working` directory rustc finalizes. Before 1.100 it is
            // also where the previous session's files were linked.
            #[cfg(forge_rustc_1_100)]
            let working = &session.new_session_directory;
            #[cfg(not(forge_rustc_1_100))]
            let working = &session.session_directory;
            unit_report::incremental(working);
        }
        let (mut modules, products) = ongoing_codegen
            .downcast::<rustc_codegen_ssa::back::write::OngoingCodegen<driver::ForgeDriver>>()
            .unwrap()
            .join(sess, incr_comp_session, crate_info);
        // The native code of the dependencies that left it to this link.
        match driver::deferred_objects(outputs) {
            Ok(more) => modules.modules.extend(more),
            Err(e) => lto::missing_native_code(sess, e),
        }
        match driver::lto_assembly_objects(outputs) {
            Ok(more) => modules.modules.extend(more),
            Err(e) => sess.dcx().fatal(e),
        }
        timings::backend_done();
        (modules, products)
    }

    fn link(
        &self,
        sess: &Session,
        mut compiled_modules: CompiledModules,
        mut crate_info: CrateInfo,
        metadata: rustc_metadata::EncodedMetadata,
        outputs: &OutputFilenames,
    ) {
        if let Some(llvm) = &self.llvm {
            return llvm.link(sess, compiled_modules, crate_info, metadata, outputs);
        }
        let link_started = timings::enabled().then(|| (crate_info.local_crate_name.to_string(), timings::now_us()));
        #[cfg(feature = "backend")]
        let apple_ld = apple_ld_executable(sess, &crate_info);
        #[cfg(not(feature = "backend"))]
        let apple_ld = false;
        if apple_ld {
            hide_rust_symbols_of_executable(sess, &mut crate_info);
        }
        let linked_drop_sidecars = lto::filter_dylib_link_exports(sess, &mut crate_info, &compiled_modules);
        if let Err(e) = lto::relink_upstream_objects(sess, &mut crate_info) {
            sess.dcx().fatal(e);
        }
        match lto::upstream_archive_objects(sess, outputs, &crate_info) {
            Ok(more) => compiled_modules.modules.extend(more),
            Err(e) => sess.dcx().fatal(e),
        }
        let strip_list = if apple_ld {
            strip_local_labels(sess, &mut crate_info, &compiled_modules, outputs)
        } else {
            None
        };
        #[cfg(forge_sectioned_std)]
        let _sectioned = windows_std_archive(sess, &mut crate_info);
        let wasm_outputs = wasm_shrink_targets(sess, &crate_info, outputs);
        rustc_codegen_ssa::back::link::link_binary(
            sess,
            &rustc_codegen_ssa::back::archive::ArArchiveBuilderBuilder,
            compiled_modules,
            crate_info,
            metadata,
            outputs,
            self.name(),
        );
        for (obj_path, drop_path) in linked_drop_sidecars {
            if !obj_path.exists() {
                let _ = std::fs::remove_file(drop_path);
            }
        }
        if let Some(p) = strip_list {
            let _ = std::fs::remove_file(p);
        }
        shrink_wasm_outputs(sess, &wasm_outputs);
        if let Some((krate, start)) = link_started {
            timings::linked(&krate, start);
        }
    }
}

/// The linked `.wasm` files to shrink after `link_binary`: executables and
/// cdylibs of an optimized `wasm32` build.
fn wasm_shrink_targets(sess: &Session, crate_info: &CrateInfo, outputs: &OutputFilenames) -> Vec<std::path::PathBuf> {
    if !cfg!(feature = "backend")
        || !sess.target.is_like_wasm
        || sess.opts.optimize == rustc_session::config::OptLevel::No
    {
        return Vec::new();
    }
    crate_info
        .crate_types
        .iter()
        .filter(|&&t| matches!(t, CrateType::Executable | CrateType::Cdylib))
        .filter_map(|&t| {
            match rustc_session::output::out_filename(sess, t, outputs, crate_info.local_crate_name) {
                rustc_session::config::OutFileName::Real(p) => Some(p),
                rustc_session::config::OutFileName::Stdout => None,
            }
        })
        .collect()
}

/// Is `bytes` a WebAssembly component, the output of a `wasm32-wasip2`
/// link (`wasm-component-ld`), and not a core module? Both start with
/// `\0asm`; the four bytes after it are the version, `0x0d`, and the layer,
/// `1` (a core module: version `1`, layer `0`).
#[cfg(any(feature = "backend", test))]
fn is_wasm_component(bytes: &[u8]) -> bool {
    bytes.len() >= 8 && bytes[..4] == *b"\0asm" && bytes[4..8] == [0x0d, 0x00, 0x01, 0x00]
}

/// A bad cache entry is a miss. Never publish or use a result without
/// checking it against the current link, including on a cache hit.
#[cfg(feature = "backend")]
fn shrink_linked_wasm(bytes: &[u8], record: Option<&lto::library::Record>) -> Result<Option<Vec<u8>>, String> {
    use forge_wasm::shrink::{check_shrunk, shrink_wasm};
    if let Some(out) = record.and_then(|r| r.read())
        && out.len() < bytes.len()
        && check_shrunk(bytes, &out).is_ok()
    {
        if forge_ir::time::enabled() {
            forge_ir::time::print(format_args!("reused shrunk wasm"));
        }
        return Ok(Some(out));
    }
    let out = shrink_wasm(bytes)?;
    if out.len() >= bytes.len() {
        return Ok(None);
    }
    check_shrunk(bytes, &out).map_err(|e| format!("the result fails its check: {e}"))?;
    if let Some(r) = record {
        r.write(&[], &out);
    }
    Ok(Some(out))
}

/// Re-encode the padded LEB128s `wasm-ld` leaves in each linked module
/// (`forge_wasm::shrink`). A module that fails to parse, or whose shrunk
/// copy fails the structural check against it
/// (`forge_wasm::shrink::check_shrunk`), is left as linked. So is a
/// component, without a warning: the shrinker reads core modules, and the
/// ones a component embeds are not rewritten.
fn shrink_wasm_outputs(sess: &Session, paths: &[std::path::PathBuf]) {
    #[cfg(feature = "backend")]
    for p in paths {
        let Ok(bytes) = std::fs::read(p) else { continue };
        if is_wasm_component(&bytes) {
            continue;
        }
        let record = lto::library::Record::for_linked_wasm(p, &bytes);
        match shrink_linked_wasm(&bytes, record.as_ref()) {
            Ok(Some(out)) => {
                if let Err(e) = std::fs::write(p, out) {
                    sess.dcx().fatal(format!("rustc_codegen_forge: writing {}: {e}", p.display()));
                }
            }
            Ok(None) => {}
            Err(e) => sess.dcx().warn(format!("rustc_codegen_forge: not shrinking {}: {e}", p.display())),
        }
    }
    #[cfg(not(feature = "backend"))]
    let _ = (sess, paths);
}

#[cfg(test)]
mod wasm_component_tests {
    use super::is_wasm_component;

    #[test]
    fn a_component_header_is_told_from_a_core_module_s() {
        // What `wasm-component-ld` writes for `wasm32-wasip2`.
        assert!(is_wasm_component(b"\0asm\x0d\x00\x01\x00"));
        assert!(is_wasm_component(b"\0asm\x0d\x00\x01\x00\x00\x04name"));
        // A core module, which is shrunk.
        assert!(!is_wasm_component(b"\0asm\x01\x00\x00\x00"));
        assert!(!is_wasm_component(b"\0asm\x01\x00\x00\x00\x01\x04\x01\x60\x00\x00"));
        // Another version or layer, another file, a short one: the
        // shrinker's own check reports those.
        for other in [
            &b"\0asm\x0d\x00\x00\x00"[..],
            b"\0asm\x01\x00\x01\x00",
            b"\0asm\x0c\x00\x01\x00",
            b"\0asm\x0d\x00\x01",
            b"\0asm",
            b"",
            b"\x7fELF\x0d\x00\x01\x00",
            b"\x0d\x00\x01\x00\0asm",
        ] {
            assert!(!is_wasm_component(other), "{other:?}");
        }
    }

    /// The shrinker refuses a component: the reason `shrink_wasm_outputs`
    /// skips one first, where it would otherwise warn on every
    /// `wasm32-wasip2` link.
    #[test]
    #[cfg(feature = "backend")]
    fn the_shrinker_only_reads_core_modules() {
        let component = b"\0asm\x0d\x00\x01\x00";
        assert!(is_wasm_component(component));
        assert_eq!(forge_wasm::shrink::shrink_wasm(component).unwrap_err(), "not a WebAssembly 1.0 module");
        let module = b"\0asm\x01\x00\x00\x00";
        assert!(!is_wasm_component(module));
        assert_eq!(forge_wasm::shrink::shrink_wasm(module).unwrap(), module);
    }
}

/// The hardening flags of `opts` whose code generation Forge lacks. The
/// linker-level ones (`relro-level`, PIE, NX stack, `/DYNAMICBASE`,
/// `/NXCOMPAT`) are rustc's linker arguments and apply as with LLVM;
/// overflow checks and debug assertions are MIR, which Forge compiles.
fn unsupported_mitigations(opts: &rustc_session::config::Options) -> Vec<&'static str> {
    use rustc_session::config::{CFGuard, CFProtection};
    // `-Z stack-protector` is implemented (`forge_codegen::stack_protect`).
    let mut missing = Vec::new();
    if opts.cg.control_flow_guard != CFGuard::Disabled {
        missing.push("-C control-flow-guard");
    }
    if opts.unstable_opts.cf_protection != CFProtection::None {
        missing.push("-Z cf-protection");
    }
    if opts.unstable_opts.branch_protection.is_some() {
        missing.push("-Z branch-protection");
    }
    if !opts.unstable_opts.sanitizer.is_empty() {
        missing.push("-Z sanitizer");
    }
    missing
}

/// For optimized, stripped executables, use the archive prepared from the
/// exact same sysroot at backend build time. The original rlib remains the
/// source of types, crate metadata and native library declarations.
#[cfg(forge_sectioned_std)]
fn windows_std_archive(sess: &Session, info: &mut CrateInfo) -> Option<impl Drop + use<>> {
    use rustc_middle::middle::dependency_format::Linkage;
    use rustc_session::config::{DebugInfo, OptLevel, Strip};
    use std::hash::Hasher;

    if sess.target.llvm_target != "x86_64-pc-windows-gnu"
        || info.crate_types != [CrateType::Executable]
        || sess.opts.optimize == OptLevel::No
        || sess.opts.debuginfo != DebugInfo::None
        || sess.opts.cg.strip == Strip::None
        || sess.opts.cg.linker_plugin_lto.enabled()
        || sess.opts.cg.link_dead_code == Some(true)
        || sess.opts.unstable_opts.export_executable_symbols
    {
        return None;
    }
    // Each same-toolchain archive is prepared independently. A custom-built
    // sysroot crate can coexist with the others.
    const ARCHIVES: &[(&str, u64, &[u8])] = include!(concat!(env!("OUT_DIR"), "/native-archives.rs"));
    let formats = info.dependency_formats.get(&CrateType::Executable)?;
    let dir = rustc_fs_util::TempDirBuilder::new().prefix("forge-std-").tempdir_in(std::env::temp_dir()).ok()?;
    for &c in &info.used_crates {
        if formats.get(c) != Some(&Linkage::Static) { continue }
        let Some(src) = info.used_crate_source.get_mut(&c) else { continue };
        let Some(path) = src.rlib.as_ref() else { continue };
        let Some(name) = path.file_name().and_then(|n| n.to_str()) else { continue };
        let Some(&(_, id, bytes)) = ARCHIVES.iter().find(|entry| entry.0 == name) else { continue };
        let Ok(input) = std::fs::File::open(path) else { continue };
        // A compiler input is immutable for the duration of the link.
        let Ok(map) = (unsafe { rustc_data_structures::memmap::Mmap::map(input) }) else { continue };
        let mut hash = std::collections::hash_map::DefaultHasher::new();
        hash.write(&map);
        if hash.finish() != id { continue }
        let replacement = dir.path().join(name);
        if std::fs::write(&replacement, bytes).is_ok() {
            std::sync::Arc::make_mut(src).rlib = Some(replacement);
        }
    }
    Some(dir)
}

/// Limit both symbol-table optimizations to Apple's linker. Ask rustc to
/// resolve the target defaults, `-C linker`, linker flavor and LLD feature
/// before checking the driver and its arguments.
#[cfg(feature = "backend")]
fn apple_ld_executable(sess: &Session, info: &CrateInfo) -> bool {
    use rustc_target::spec::{LinkerFlavor, Lld};

    if !sess.target.is_like_darwin || info.crate_types != [CrateType::Executable] {
        return false;
    }
    let (linker, flavor) = rustc_codegen_ssa::back::link::linker_and_flavor(sess);
    let args = sess.opts.unstable_opts.pre_link_args.iter().chain(&sess.opts.cg.link_args);
    matches!(flavor, LinkerFlavor::Darwin(_, Lld::No))
        && forge::uses_apple_ld(cfg!(target_os = "macos"), &linker, args.map(String::as_str))
}

fn push_link_arg(crate_info: &mut CrateInfo, arg: &str) {
    crate_info.used_libraries.push(rustc_codegen_ssa::NativeLib {
        kind: NativeLibKind::LinkArg,
        name: Symbol::intern(arg),
        cfg: None,
        verbatim: false,
        dll_imports: Vec::new(),
    });
}

/// Strips `GCC_except_table*` and folded-function alias symbols on Mach-O executables via `-non_global_symbols_strip_list`.
fn strip_local_labels(
    sess: &Session,
    crate_info: &mut CrateInfo,
    compiled_modules: &CompiledModules,
    outputs: &OutputFilenames,
) -> Option<std::path::PathBuf> {
    if env_flag("FORGE_KEEP_LOCAL_LABELS") || sess.opts.cg.link_args.iter().any(|a| a.contains("strip_list")) {
        return None;
    }
    let path = outputs.with_extension("forge-strip-list");
    let mut list = b"GCC_except_table*\n".to_vec();
    for name in folded_aliases(crate_info, compiled_modules) {
        list.extend_from_slice(&name);
        list.push(b'\n');
    }
    if path.to_str().is_none_or(|p| p.contains(',')) || std::fs::write(&path, list).is_err() {
        return None;
    }
    push_link_arg(crate_info, "-non_global_symbols_strip_list");
    push_link_arg(crate_info, path.to_str().unwrap());
    Some(path)
}

/// Finds non-local text aliases created by identical code folding across all link inputs.
fn folded_aliases(crate_info: &CrateInfo, compiled_modules: &CompiledModules) -> Vec<Vec<u8>> {
    use object::read::archive::ArchiveFile;
    use object::{Object as _, ObjectSymbol as _, SymbolKind};
    use rustc_data_structures::fx::FxHashSet as Set;
    use std::hash::Hasher as _;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[inline]
    fn hash_bytes(bytes: &[u8]) -> u64 {
        let mut h = rustc_hash::FxHasher::default();
        h.write(bytes);
        h.finish()
    }

    fn scan(data: &[u8], aliases: &mut Vec<Vec<u8>>, local_hashes: &mut Set<u64>) {
        let Ok(file) = object::File::parse(data) else { return };
        let mut seen: Set<(Option<object::SectionIndex>, u64)> = Set::default();
        for s in file.symbols() {
            // A weak definition is not folded, and the linker may take
            // another object's: it is no alias, and keeps no address named.
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            // Linker-private and assembler-local names are not in the
            // linked table: they keep no address named.
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            let first = seen.insert((s.section_index(), s.address()));
            if s.is_local() {
                local_hashes.insert(hash_bytes(name));
            } else if !first && !name.iter().any(|c| b"*?[\\\n".contains(c)) {
                aliases.push(name.to_vec());
            }
        }
    }

    fn scan_exact_locals(data: &[u8], suspect: &Set<&[u8]>, confirmed: &mut Set<Vec<u8>>) {
        let Ok(file) = object::File::parse(data) else { return };
        for s in file.symbols() {
            if !s.is_definition() || s.kind() != SymbolKind::Text || s.is_weak() || !s.is_local() {
                continue;
            }
            let Ok(name) = s.name_bytes() else { continue };
            if name.is_empty() || name[0] == b'l' || name[0] == b'L' {
                continue;
            }
            if suspect.contains(name) {
                confirmed.insert(name.to_vec());
            }
        }
    }

    let map = |p: &std::path::Path| {
        let file = std::fs::File::open(p).ok()?;
        // The file is an input of this link: nothing writes to it now.
        unsafe { rustc_data_structures::memmap::Mmap::map(file) }.ok()
    };

    let start = std::time::Instant::now();
    // `(is_rlib, path)` in deterministic order.
    let mut inputs: Vec<(bool, &std::path::Path)> = Vec::with_capacity(
        compiled_modules.modules.len() + crate_info.used_crates.len(),
    );
    for m in &compiled_modules.modules {
        if let Some(p) = m.object.as_deref() {
            inputs.push((false, p));
        }
    }
    for &cnum in &crate_info.used_crates {
        if let Some(rlib) = crate_info.used_crate_source.get(&cnum).and_then(|s| s.rlib.as_ref()) {
            inputs.push((true, rlib.as_path()));
        }
    }

    let for_each_obj = |is_rlib: bool, data: &[u8], f: &mut dyn FnMut(&[u8])| {
        if !is_rlib {
            f(data);
        } else if let Ok(archive) = ArchiveFile::parse(data) {
            for member in archive.members().flatten() {
                if member.name().ends_with(b".o")
                    && let Ok(obj) = member.data(data)
                {
                    f(obj);
                }
            }
        }
    };

    let scan_input = |(is_rlib, path): (bool, &std::path::Path)| -> (Vec<Vec<u8>>, Set<u64>) {
        let mut aliases = Vec::new();
        let mut local_hashes = Set::default();
        if let Some(data) = map(path) {
            for_each_obj(is_rlib, &data, &mut |obj| scan(obj, &mut aliases, &mut local_hashes));
        }
        (aliases, local_hashes)
    };

    type ScanResult = (Vec<Vec<u8>>, Set<u64>);
    let results: Vec<ScanResult> = if inputs.len() >= 2 && forge_ir::threads::limit() > 1 {
        let n = inputs.len();
        let slots: Vec<std::sync::Mutex<Option<ScanResult>>> =
            (0..n).map(|_| std::sync::Mutex::new(None)).collect();
        let next = AtomicUsize::new(0);
        forge_ir::threads::run(n, || loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n {
                break;
            }
            *slots[k].lock().unwrap() = Some(scan_input(inputs[k]));
        });
        slots.into_iter().map(|m| m.into_inner().unwrap().unwrap()).collect()
    } else {
        inputs.iter().copied().map(scan_input).collect()
    };

    let mut aliases = Vec::new();
    let mut local_hashes = Set::default();
    for (a, lh) in &results {
        aliases.extend(a.iter().cloned());
        local_hashes.extend(lh.iter().copied());
    }

    // Verify exact byte equality only for aliases whose 64-bit hash matched a local symbol.
    let suspect_hashes: Set<u64> = aliases
        .iter()
        .map(|n| hash_bytes(n))
        .filter(|h| local_hashes.contains(h))
        .collect();
    if !suspect_hashes.is_empty() {
        let suspect: Set<&[u8]> = aliases
            .iter()
            .filter(|n| suspect_hashes.contains(&hash_bytes(n)))
            .map(Vec::as_slice)
            .collect();
        let mut confirmed = Set::default();
        for (&(is_rlib, path), (_, lh)) in inputs.iter().zip(&results) {
            if suspect_hashes.iter().any(|h| lh.contains(h))
                && let Some(data) = map(path)
            {
                for_each_obj(is_rlib, &data, &mut |obj| scan_exact_locals(obj, &suspect, &mut confirmed));
            }
        }
        aliases.retain(|n| !confirmed.contains(n));
    }

    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("{} folded aliases found in {:?}", aliases.len(), start.elapsed()));
    }
    aliases
}

/// Suppresses export-trie entries for mangled Rust symbols in Mach-O executables (unless opted out).
fn hide_rust_symbols_of_executable(sess: &Session, crate_info: &mut CrateInfo) {
    if sess.opts.unstable_opts.export_executable_symbols || env_flag("FORGE_EXPORT_RUST_SYMBOLS") { return; }
    if sess.opts.cg.link_args.iter().any(|a| a.contains("export") || a.contains("rdynamic")) { return; }
    for p in ["__R[CMXYNIB]*".to_string(), format!("__ZN*17h{}E", "[0-9a-f]".repeat(16))] {
        push_link_arg(crate_info, "-unexported_symbol");
        push_link_arg(crate_info, &p);
    }
}

/// Entry point for a hot-plugged codegen backend (`-Zcodegen-backend=...`).
#[unsafe(no_mangle)]
pub fn __rustc_codegen_backend() -> Box<dyn CodegenBackend> {
    let mut backend = ForgeCodegenBackend::new();
    if std::env::var_os("__FORGE_LLVM_CODEGEN").is_some_and(|v| v == "1") {
        backend.llvm = Some(rustc_codegen_llvm::LlvmCodegenBackend::new());
    }
    Box::new(backend)
}

#[cfg(target_arch = "x86_64")]
fn host_x86_native_features() -> Vec<&'static str> {
    let mut out = Vec::new();
    macro_rules! detect {
        ($($feature:tt),*) => {
            $(if std::is_x86_feature_detected!($feature) {
                out.push($feature);
            })*
        };
    }
    detect!(
        "sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "pclmulqdq", "aes", "sha", "bmi1", "bmi2", "lzcnt", "avx", "avx2",
        "avx512f", "avx512bw", "avx512dq", "avx512vl", "avx512ifma", "fma", "f16c", "cmpxchg16b", "movbe", "xsave",
        "xsaveopt", "xsavec", "xsaves", "avx512vpopcntdq", "avxvnni"
    );
    // `std_detect` has no `lahfsahf`: LAHF/SAHF in 64-bit mode is CPUID
    // 0x8000_0001 ECX bit 0.
    #[allow(unused_unsafe)] // `__cpuid` is safe on newer toolchains.
    let lahfsahf = unsafe {
        use std::arch::x86_64::__cpuid;
        __cpuid(0x8000_0000).eax >= 0x8000_0001 && __cpuid(0x8000_0001).ecx & 1 != 0
    };
    if lahfsahf {
        out.push("lahfsahf");
    }
    out
}

#[cfg(not(target_arch = "x86_64"))]
fn host_x86_native_features() -> Vec<&'static str> {
    Vec::new()
}

/// x86-64 features Forge reports in `cfg(target_feature)`.
const X86_CFG_FEATURES: [&str; 34] = [
    "x87", "fxsr", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "popcnt", "pclmulqdq", "aes", "sha", "bmi1",
    "bmi2", "lzcnt", "avx", "avx2", "avx512bf16", "avx512bw", "avx512dq", "avx512f", "avx512ifma", "avx512vl",
    "avx512vpopcntdq", "fma", "f16c",
    "cmpxchg16b", "lahfsahf", "movbe", "xsave", "xsaveopt", "xsavec", "xsaves", "avxvnni",
];

/// The features of `-Ctarget-cpu=<cpu>` as LLVM defines the CPU, limited to
/// [`X86_CFG_FEATURES`] and given as its x86-64 level and the rest; the
/// features each one implies come with it. Every CPU has the baseline.
fn x86_cpu_features(cpu: &str) -> [&'static [&'static str]; 2] {
    const V2: &[&str] = &["cmpxchg16b", "lahfsahf", "popcnt", "sse4.2"];
    const V3: &[&str] = &[
        "cmpxchg16b", "lahfsahf", "popcnt", "sse4.2", "avx2", "bmi1", "bmi2", "f16c", "fma", "lzcnt", "movbe", "xsave",
    ];
    match cpu {
        "x86-64-v2" | "nehalem" => [V2, &[]],
        "westmere" => [V2, &["pclmulqdq"]],
        "silvermont" => [V2, &["movbe", "pclmulqdq"]],
        "goldmont" | "goldmont-plus" | "tremont" => {
            [V2, &["aes", "movbe", "pclmulqdq", "sha", "xsave", "xsavec", "xsaveopt", "xsaves"]]
        }
        "sandybridge" | "corei7-avx" => [V2, &["avx", "pclmulqdq", "xsave", "xsaveopt"]],
        "ivybridge" | "core-avx-i" => [V2, &["avx", "f16c", "pclmulqdq", "xsave", "xsaveopt"]],
        "bdver1" => [V2, &["aes", "avx", "lzcnt", "pclmulqdq", "xsave"]],
        "bdver2" => [V2, &["aes", "bmi1", "f16c", "fma", "lzcnt", "pclmulqdq", "xsave"]],
        "bdver3" => [V2, &["aes", "bmi1", "f16c", "fma", "lzcnt", "pclmulqdq", "xsave", "xsaveopt"]],
        "btver2" => [V2, &["aes", "avx", "bmi1", "f16c", "lzcnt", "movbe", "pclmulqdq", "xsave", "xsaveopt"]],
        "x86-64-v3" => [V3, &[]],
        "x86-64-v4" => [V3, &["avx512bw", "avx512dq", "avx512f", "avx512vl"]],
        "haswell" | "core-avx2" | "broadwell" => [V3, &["pclmulqdq", "xsaveopt"]],
        "bdver4" => [V3, &["aes", "pclmulqdq", "xsaveopt"]],
        "skylake" => [V3, &["aes", "pclmulqdq", "xsavec", "xsaveopt", "xsaves"]],
        "skylake-avx512" | "skx" | "cascadelake" | "cooperlake" => {
            [V3, &["aes", "pclmulqdq", "xsavec", "xsaveopt", "xsaves", "avx512f", "avx512bw", "avx512dq", "avx512vl"]]
        }
        "cannonlake" => {
            [V3, &[
                "aes", "pclmulqdq", "sha", "xsavec", "xsaveopt", "xsaves", "avx512f", "avx512bw", "avx512dq",
                "avx512vl", "avx512ifma",
            ]]
        }
        "icelake-client"
        | "icelake-server"
        | "tigerlake"
        | "rocketlake"
        | "sapphirerapids"
        | "emeraldrapids"
        | "graniterapids"
        | "graniterapids-d"
        | "znver4"
        | "znver5" => {
            [V3, &[
                "aes", "pclmulqdq", "sha", "xsavec", "xsaveopt", "xsaves", "avx512f", "avx512bw", "avx512dq",
                "avx512vl", "avx512ifma", "avx512vpopcntdq",
            ]]
        }
        "alderlake"
        | "raptorlake"
        | "meteorlake"
        | "arrowlake"
        | "arrowlake-s"
        | "lunarlake"
        | "pantherlake"
        | "gracemont"
        | "sierraforest"
        | "grandridge"
        | "clearwaterforest"
        | "znver1"
        | "znver2"
        | "znver3" => [V3, &["aes", "pclmulqdq", "sha", "xsavec", "xsaveopt", "xsaves"]],
        _ => [&[], &[]],
    }
}

/// `feature` and every feature it implies, transitively, by `implied` (the
/// features a Rust target feature implies directly, as rustc lists them).
fn implied_closure<'a>(feature: &'a str, implied: &dyn Fn(&str) -> &'static [&'static str]) -> Vec<&'a str> {
    let mut out = vec![feature];
    let mut next = 0;
    while let Some(&f) = out.get(next) {
        for &g in implied(f) {
            if !out.contains(&g) {
                out.push(g);
            }
        }
        next += 1;
    }
    out
}

/// Computes enabled features from `table` given baseline/CPU features and `+`/`-` flags.
fn resolve_cfg_features<const N: usize>(
    table: [&'static str; N],
    baseline: &[&str],
    cpu_features: [&[&str]; 2],
    flag_lists: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> [bool; N] {
    let mut on = [false; N];
    let mut set = |feature: &str, enable: bool| {
        let implied_by_feature = implied_closure(feature, implied);
        for (slot, cfg) in on.iter_mut().zip(table) {
            let hit = if enable {
                implied_by_feature.contains(&cfg)
            } else {
                implied_closure(cfg, implied).contains(&feature)
            };
            if hit {
                *slot = enable;
            }
        }
    };
    for feature in baseline.iter().copied().chain(cpu_features.into_iter().flatten().copied()) {
        set(feature, true);
    }
    for list in flag_lists {
        for token in list.split(',').map(str::trim) {
            if let Some(name) = token.strip_prefix('+') {
                set(name, true);
            } else if let Some(name) = token.strip_prefix('-') {
                set(name, false);
            }
        }
    }
    on
}

fn x86_target_config_features(
    cpu: &str,
    target_feature: &str,
    host_native: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> Vec<&'static str> {
    let cpu_features = if cpu == "native" { [host_native, &[][..]] } else { x86_cpu_features(cpu) };
    let on = resolve_cfg_features(X86_CFG_FEATURES, &["x87", "fxsr", "sse2"], cpu_features, &[target_feature], implied);
    X86_CFG_FEATURES.into_iter().zip(on).filter_map(|(f, on)| on.then_some(f)).collect()
}

#[cfg(target_arch = "aarch64")]
fn host_aarch64_native_features() -> Vec<&'static str> {
    let mut out = Vec::new();
    // Every Apple Silicon Mac is at least an M1; seed with its baseline (which
    // also covers features without `is_aarch64_feature_detected!` probes such
    // as `flagm2`, `lor`, `pan`, `pmuv3`, `ras`, and `vh`), then add any newer
    // features detected at run time (`bti` on M2+).
    #[cfg(target_os = "macos")]
    {
        for group in aarch64_cpu_features("apple-m1") {
            out.extend_from_slice(group);
        }
    }
    macro_rules! detect {
        ($($feature:tt),*) => {
            $(if std::arch::is_aarch64_feature_detected!($feature) && !out.contains(&$feature) {
                out.push($feature);
            })*
        };
    }
    detect!(
        "neon", "aes", "bti", "crc", "dit", "dpb", "dpb2", "flagm", "fp16", "jsconv", "lse", "lse2",
        "paca", "pacg", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs"
    );
    out
}

#[cfg(not(target_arch = "aarch64"))]
fn host_aarch64_native_features() -> Vec<&'static str> {
    Vec::new()
}

/// AArch64 features Forge reports in `cfg(target_feature)` (plus internal ABI `fp-armv8`).
const AARCH64_CFG_FEATURES: [&str; 28] = [
    "neon", "fp-armv8", "aes", "bti", "crc", "dit", "dpb", "dpb2", "flagm", "flagm2", "fp16", "jsconv", "lor", "lse",
    "lse2", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "sha2", "sha3", "ssbs", "vh",
];

/// The features of `-Ctarget-cpu=<cpu>` as LLVM defines the CPU, limited to
/// [`AARCH64_CFG_FEATURES`] and given as a base tier and the rest; the
/// features each one implies come with it. Every CPU starts with `neon`
/// unless the target spec or `-Ctarget-feature` turns it off.
fn aarch64_cpu_features(cpu: &str) -> [&'static [&'static str]; 2] {
    const V8_2: &[&str] = &["crc", "dpb", "fp16", "lor", "lse", "pan", "pmuv3", "ras", "rdm", "vh"];
    const V8_3: &[&str] = &["crc", "dpb", "fp16", "jsconv", "lor", "lse", "paca", "pacg", "pan", "pmuv3", "ras", "rcpc", "rdm", "vh"];
    const V8_4: &[&str] = &[
        "crc", "dit", "dpb", "flagm", "fp16", "jsconv", "lor", "lse", "lse2", "paca", "pacg", "pan", "pmuv3", "ras",
        "rcpc", "rcpc2", "rdm", "vh",
    ];
    const V8_5: &[&str] = &[
        "bti", "crc", "dit", "dpb", "dpb2", "flagm", "flagm2", "fp16", "jsconv", "lor", "lse", "lse2", "paca", "pacg",
        "pan", "pmuv3", "ras", "rcpc", "rcpc2", "rdm", "sb", "ssbs", "vh",
    ];
    match cpu {
        "apple-a7" | "apple-a8" | "apple-a9" | "cyclone" => [&["aes", "pmuv3", "sha2"], &[]],
        "apple-a10" => [&["aes", "crc", "lor", "pan", "pmuv3", "rdm", "sha2", "vh"], &[]],
        "apple-a11" | "a64fx" => [V8_2, &["aes", "sha2"]],
        "apple-a12" => [V8_3, &["aes", "sha2"]],
        "apple-a13" => [V8_4, &["aes", "sha3"]],
        "apple-a14" | "apple-m1" => [V8_4, &["aes", "dpb2", "flagm2", "sb", "sha3", "ssbs"]],
        "apple-a15"
        | "apple-a16"
        | "apple-a17"
        | "apple-m2"
        | "apple-m3"
        | "apple-m4"
        | "apple-m5"
        | "ampere1"
        | "ampere1a"
        | "ampere1b"
        | "oryon-1" => [V8_5, &["aes", "sha3"]],
        "cortex-a34" | "cortex-a35" | "cortex-a53" | "cortex-a57" | "cortex-a72" | "cortex-a73" => {
            [&["aes", "crc", "pmuv3", "sha2"], &[]]
        }
        "cortex-a55" | "cortex-a75" => [V8_2, &["aes", "rcpc", "sha2"]],
        "cortex-a65"
        | "cortex-a76"
        | "cortex-a77"
        | "cortex-a78"
        | "cortex-x1"
        | "neoverse-e1"
        | "neoverse-n1" => [V8_2, &["aes", "rcpc", "sha2", "ssbs"]],
        "cortex-a78c" => [V8_2, &["aes", "flagm", "paca", "pacg", "rcpc", "sha2", "ssbs"]],
        "cortex-a510"
        | "cortex-a520"
        | "cortex-a710"
        | "cortex-a715"
        | "cortex-a720"
        | "cortex-a725"
        | "cortex-x2"
        | "cortex-x3"
        | "cortex-x4"
        | "cortex-x925"
        | "neoverse-n2"
        | "neoverse-n3"
        | "neoverse-v2"
        | "neoverse-v3" => [V8_5, &[]],
        "neoverse-v1" => [V8_4, &["aes", "dpb2", "sha3", "ssbs"]],
        _ => [&[], &[]],
    }
}

fn aarch64_target_config_features(
    cpu: &str,
    target_features: &str,
    cli_features: &str,
    host_native: &[&str],
    implied: &dyn Fn(&str) -> &'static [&'static str],
) -> Vec<&'static str> {
    let cpu_features = if cpu == "native" { [host_native, &[][..]] } else { aarch64_cpu_features(cpu) };
    let mut on = resolve_cfg_features(AARCH64_CFG_FEATURES, &["neon"], cpu_features, &[target_features, cli_features], implied);
    // rustc checks internal ABI feature `fp-armv8` against prebuilt `std`; keep enabled with `neon` unless `-fp-armv8`.
    let fp_armv8_disabled = target_features
        .split(',')
        .chain(cli_features.split(','))
        .map(str::trim)
        .filter_map(|t| match t {
            "+fp-armv8" => Some(false),
            "-fp-armv8" => Some(true),
            _ => None,
        })
        .next_back()
        .unwrap_or(false);
    let neon_idx = AARCH64_CFG_FEATURES.iter().position(|&f| f == "neon").expect("neon");
    let fp_armv8_idx = AARCH64_CFG_FEATURES.iter().position(|&f| f == "fp-armv8").expect("fp-armv8");
    on[fp_armv8_idx] = on[neon_idx] && !fp_armv8_disabled;
    AARCH64_CFG_FEATURES.into_iter().zip(on).filter_map(|(f, on)| on.then_some(f)).collect()
}

/// The default AArch64 features of `target` before `-Ctarget-cpu` and
/// `-Ctarget-feature` overrides (what the system assembler starts with).
pub(crate) fn aarch64_default_target_features(target: &rustc_target::spec::Target) -> Vec<&'static str> {
    let rust_features = target.rust_target_features();
    let implied = |feature: &str| {
        rust_features.iter().find(|&&(name, ..)| name == feature).map_or(&[][..], |&(_, _, implied)| implied)
    };
    aarch64_target_config_features(target.cpu.as_ref(), &target.features, "", &[], &implied)
}

const WASM_CFG_FEATURES: [&str; 6] = ["bulk-memory", "multivalue", "mutable-globals", "nontrapping-fptoint", "reference-types", "sign-ext"];

fn wasm_cfg_features(cpu: &str, target_features: &str, cli_features: &str) -> Vec<&'static str> {
    let resolved = backend::wasm_features::resolve(cpu, [target_features, cli_features]);
    WASM_CFG_FEATURES.into_iter().filter(|feature| resolved.has(feature)).collect()
}

fn wasm1_error(cli_cpu: Option<&str>, target_cpu: &str, target_features: &str, cli_features: &str) -> Option<String> {
    let cpu = cli_cpu.unwrap_or(target_cpu);
    let missing = backend::wasm_features::resolve(cpu, [target_features, cli_features]).missing()?;
    let asked = if backend::wasm_features::resolve(cpu, []).has(missing) {
        format!("-Ctarget-feature=-{missing}")
    } else if cli_cpu.is_some() {
        format!("-Ctarget-cpu={cpu}")
    } else {
        format!("target cpu {cpu}")
    };
    Some(format!(
        "rustc_codegen_forge: wasm32 without `{missing}` ({asked}) requires LLVM; Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)"
    ))
}

fn wasm_cpu_and_flags(sess: &InitSession) -> (&str, impl Iterator<Item = &str> + Clone) {
    let cpu = sess.opts.cg.target_cpu.as_deref().unwrap_or(sess.target.cpu.as_ref());
    (cpu, sess.target.features.split(',').chain(sess.opts.cg.target_feature.split(',')))
}

pub(crate) fn wasm_simd_enabled(sess: &InitSession) -> bool {
    let (cpu, flags) = wasm_cpu_and_flags(sess);
    let mut on = cpu == "bleeding-edge";
    for f in flags {
        match f.trim() {
            "+simd128" | "+relaxed-simd" => on = true,
            "-simd128" => on = false,
            _ => {}
        }
    }
    on
}

pub(crate) fn wasm_atomics_enabled(sess: &InitSession) -> bool {
    let (cpu, flags) = wasm_cpu_and_flags(sess);
    wasm_feature_enabled(cpu, flags, "atomics")
}

pub(crate) fn wasm_tail_call_enabled(sess: &InitSession) -> bool {
    let (cpu, flags) = wasm_cpu_and_flags(sess);
    wasm_feature_enabled(cpu, flags, "tail-call")
}

pub(crate) fn wasm_exception_handling_enabled(sess: &InitSession) -> bool {
    let (cpu, flags) = wasm_cpu_and_flags(sess);
    let unwinds = sess.opts.cg.panic.unwrap_or(sess.target.panic_strategy).unwinds();
    wasm_exception_handling_feature(cpu, unwinds, flags)
}

fn wasm_exception_handling_feature<'a>(cpu: &str, unwinds: bool, flags: impl Iterator<Item = &'a str> + Clone) -> bool {
    let off = wasm_feature_enabled("generic", flags.clone(), "exception-handling");
    let on = wasm_feature_enabled("bleeding-edge", flags, "exception-handling");
    if on == off { on } else { unwinds || cpu == "bleeding-edge" }
}

fn wasm_feature_enabled<'a>(cpu: &str, flags: impl Iterator<Item = &'a str>, name: &str) -> bool {
    let mut on = cpu == "bleeding-edge";
    for flag in flags {
        match flag.trim().split_at_checked(1) {
            Some(("+", f)) if f == name => on = true,
            Some(("-", f)) if f == name => on = false,
            _ => {}
        }
    }
    on
}

pub(crate) fn wasm_relaxed_simd_enabled(sess: &InitSession) -> bool {
    let (cpu, flags) = wasm_cpu_and_flags(sess);
    wasm_relaxed_simd_requested(cpu, flags) && wasm_simd_enabled(sess)
}

fn wasm_relaxed_simd_requested<'a>(cpu: &str, features: impl Iterator<Item = &'a str>) -> bool {
    let mut on = cpu == "bleeding-edge";
    for f in features {
        match f.trim() {
            "+relaxed-simd" => on = true,
            "-relaxed-simd" | "-simd128" => on = false,
            _ => {}
        }
    }
    on
}

pub(crate) fn env_flag(name: &str) -> bool {
    std::env::var(name).is_ok_and(|v| !v.is_empty() && v != "0")
}

/// Validates that `FORGE_PGO_GEN` specifies an output directory (not an explicit
/// `.fprof` file path or an existing non-directory file), preventing silent
/// cross-module/cross-crate overwrites when multiple modules flush at exit.
pub(crate) fn validate_pgo_gen_dir(output_path: &str) -> Result<(), String> {
    let path = std::path::Path::new(output_path);
    if path.extension().is_some_and(|ext| ext.eq_ignore_ascii_case("fprof")) {
        return Err(format!(
            "FORGE_PGO_GEN expects an output directory, not a `.fprof` file path (`{output_path}`); each instrumented module writes its own `.fprof` file into that directory"
        ));
    }
    if let Ok(meta) = std::fs::metadata(path)
        && !meta.is_dir()
    {
        return Err(format!(
            "FORGE_PGO_GEN expects an output directory, but `{output_path}` already exists and is not a directory"
        ));
    }
    Ok(())
}

/// Active native Forge PGO mode for this rustc process, loaded and merged once
/// (cached in a `OnceLock` so `FORGE_PGO_USE` is never re-read per CGU).
pub(crate) fn pgo_mode() -> Result<crate::backend::PgoMode, String> {
    static PGO: std::sync::OnceLock<Result<crate::backend::PgoMode, String>> = std::sync::OnceLock::new();
    PGO.get_or_init(|| {
        let gen_path = std::env::var("FORGE_PGO_GEN").ok().filter(|v| !v.trim().is_empty());
        let use_path = std::env::var("FORGE_PGO_USE").ok().filter(|v| !v.trim().is_empty());
        match (gen_path, use_path) {
            (Some(_), Some(_)) => Err("FORGE_PGO_GEN and FORGE_PGO_USE cannot be set at the same time".to_string()),
            (Some(output_path), None) => {
                validate_pgo_gen_dir(&output_path)?;
                Ok(crate::backend::PgoMode::Gen {
                    output_path,
                    atomic: env_flag("FORGE_PGO_ATOMIC"),
                })
            }
            (None, Some(path)) => {
                let t0 = std::time::Instant::now();
                let profile = crate::backend::ir::pgo::PgoProfile::load(std::path::Path::new(&path))?;
                if forge_ir::time::enabled() {
                    forge_ir::time::print(format_args!(
                        "pgo: loaded {} fns from {} file(s) ({} ignored) at `{}` in {:?}",
                        profile.len(),
                        profile.files_loaded(),
                        profile.files_ignored(),
                        path.escape_debug(),
                        t0.elapsed()
                    ));
                }
                Ok(crate::backend::PgoMode::Use(std::sync::Arc::new(profile)))
            }
            (None, None) => Ok(crate::backend::PgoMode::Off),
        }
    })
    .clone()
}

/// Canonicalizes a `rustc` symbol name for Forge IR (handles `\x01` verbatim markers and Mach-O `_`).
pub(crate) fn canonical_symbol_name_for_target(name: &str, darwin: bool) -> &str {
    let Some(raw) = name.strip_prefix('\x01') else { return name };
    if darwin { raw.strip_prefix('_').unwrap_or(name) } else { raw }
}

pub(crate) fn canonical_symbol_name<'a>(tcx: TyCtxt<'_>, name: &'a str) -> &'a str {
    canonical_symbol_name_for_target(name, tcx.sess.target.is_like_darwin)
}

/// Canonical Forge IR symbol name of a monomorphized instance.
#[inline]
pub(crate) fn instance_symbol_name<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> &'tcx str {
    canonical_symbol_name(tcx, tcx.symbol_name(instance).name)
}

/// Assembler spelling of a canonical Forge IR symbol name.
#[inline]
pub(crate) fn asm_symbol_name(name: &str, darwin: bool) -> String {
    if let Some(raw) = name.strip_prefix('\x01') {
        raw.to_string()
    } else if darwin {
        format!("_{name}")
    } else {
        name.to_string()
    }
}

type PartitionFn = for<'tcx> fn(TyCtxt<'tcx>, ()) -> rustc_middle::mono::MonoItemPartitions<'tcx>;

/// rustc's `collect_and_partition_mono_items`.
static DEFAULT_PARTITION: std::sync::OnceLock<PartitionFn> = std::sync::OnceLock::new();

/// rustc's partitioning, except for a library that writes its module for
/// the whole-program mode (see `lto`) while rustc will not link its CGUs
/// into one (`-C linker-plugin-lto`, or `Lto::No` such as `-C opt-level=0`):
/// its CGUs become one, so that the module holds the whole crate.
fn partition_mono_items(tcx: TyCtxt<'_>, (): ()) -> rustc_middle::mono::MonoItemPartitions<'_> {
    use rustc_middle::mono::{CodegenUnit, MonoItemPartitions};
    let parts = DEFAULT_PARTITION.get().expect("rustc's partitioning")(tcx, ());
    let sess = tcx.sess;
    if parts.codegen_units.len() <= 1
        || !(sess.opts.cg.linker_plugin_lto.enabled() || sess.lto() == rustc_session::config::Lto::No)
        || !matches!(driver::lto_role(tcx), lto::Role::Write(_))
    {
        return parts;
    }
    let mut one = CodegenUnit::new(parts.codegen_units[0].name());
    for cgu in parts.codegen_units {
        one.items_mut().reserve(cgu.items().len());
        for (&item, &data) in cgu.items() {
            // Merging before lowering would lose which imports belong to
            // each assembly namespace. Keep the native rlib members in
            // this case, as for other libraries without a whole-crate IR.
            if matches!(item, rustc_middle::mono::MonoItem::GlobalAsm(_)) && !sess.target.is_like_wasm {
                return parts;
            }
            one.items_mut().insert(item, data);
        }
    }
    one.compute_size_estimate();
    one.make_primary();
    MonoItemPartitions { codegen_units: tcx.arena.alloc_from_iter([one]), all_mono_items: parts.all_mono_items }
}

#[cfg(all(test, feature = "backend"))]
mod wasm_feature_tests {
    use super::{
        WASM_CFG_FEATURES, wasm_cfg_features, wasm_exception_handling_feature, wasm_feature_enabled,
        wasm_relaxed_simd_requested, wasm1_error,
    };

    const TAIL: &str = "requires LLVM; Forge targets WebAssembly 2.0 and does not support WebAssembly 1.0 (MVP)";

    #[test]
    fn wasm2_cpu_and_feature_validation() {
        let err = |cpu: Option<&str>, cli: &str| wasm1_error(cpu, "generic", "", cli);
        let back = "+bulk-memory,+multivalue,+mutable-globals,+nontrapping-fptoint,+reference-types,+sign-ext";

        for cpu in [None, Some("generic"), Some("bleeding-edge")] {
            for f in ["", "+simd128", "-simd128", "+simd128,-simd128", "+relaxed-simd,+tail-call", "+bulk-memory,+sign-ext"] {
                assert_eq!(err(cpu, f), None);
                assert_eq!(wasm_cfg_features(cpu.unwrap_or("generic"), "", f), WASM_CFG_FEATURES);
            }
        }
        // MVP, wasm32v1-none, lime1, and unknown CPUs.
        assert_eq!(err(Some("mvp"), "").unwrap(), format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu=mvp) {TAIL}"));
        assert!(err(Some("mvp"), "+simd128").is_some() && err(Some("mvp"), "+bulk-memory,+sign-ext,+nontrapping-fptoint").is_some());
        assert!(wasm_cfg_features("mvp", "", "").is_empty());
        assert_eq!(wasm_cfg_features("mvp", "", "+sign-ext,+bulk-memory"), ["bulk-memory", "sign-ext"]);
        assert_eq!(err(Some("mvp"), back), None);
        assert_eq!(wasm_cfg_features("mvp", "", back), WASM_CFG_FEATURES);

        assert_eq!(wasm1_error(None, "mvp", "+mutable-globals", "").unwrap(), format!("rustc_codegen_forge: wasm32 without `bulk-memory` (target cpu mvp) {TAIL}"));
        assert_eq!(wasm_cfg_features("mvp", "+mutable-globals", ""), ["mutable-globals"]);
        assert_eq!(wasm1_error(Some("generic"), "mvp", "+mutable-globals", ""), None);
        assert_eq!(wasm1_error(Some("mvp"), "mvp", "+mutable-globals", "").unwrap(), format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu=mvp) {TAIL}"));
        assert_eq!(wasm1_error(None, "generic", "", "-sign-ext").unwrap(), format!("rustc_codegen_forge: wasm32 without `sign-ext` (-Ctarget-feature=-sign-ext) {TAIL}"));

        assert_eq!(err(Some("lime1"), "").unwrap(), format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu=lime1) {TAIL}"));
        assert_eq!(err(Some("lime1"), "+simd128,+bulk-memory").unwrap(), format!("rustc_codegen_forge: wasm32 without `reference-types` (-Ctarget-cpu=lime1) {TAIL}"));
        assert_eq!(wasm_cfg_features("lime1", "", ""), ["multivalue", "mutable-globals", "nontrapping-fptoint", "sign-ext"]);
        assert_eq!(err(Some("lime1"), "+bulk-memory,+reference-types"), None);
        assert_eq!(err(Some("lime1"), "+bulk-memory,+reference-types,-sign-ext").unwrap(), format!("rustc_codegen_forge: wasm32 without `sign-ext` (-Ctarget-feature=-sign-ext) {TAIL}"));

        for cpu in ["native", "genric"] {
            assert_eq!(err(Some(cpu), "").unwrap(), format!("rustc_codegen_forge: wasm32 without `bulk-memory` (-Ctarget-cpu={cpu}) {TAIL}"));
            assert!(err(Some(cpu), "+simd128").is_some() && wasm_cfg_features(cpu, "", "").is_empty());
            assert_eq!(err(Some(cpu), back), None);
        }
        for feat in ["bulk-memory", "bulk-memory-opt", "sign-ext", "nontrapping-fptoint", "mutable-globals", "multivalue", "reference-types", "call-indirect-overlong"] {
            for cpu in [None, Some("bleeding-edge")] {
                let e = err(cpu, &format!("+simd128,-{feat}")).unwrap();
                assert!(e.contains(&format!("wasm32 without `{feat}` (-Ctarget-feature=-{feat}) requires LLVM")) && e.ends_with(TAIL));
            }
            assert!(!wasm_cfg_features("generic", "", &format!("-{feat}")).contains(&feat));
        }
        assert!(err(None, "-bulk-memory,-bulk-memory-opt").is_some());
        assert_eq!(err(None, "-bulk-memory,+bulk-memory"), None);
        assert!(err(None, "+bulk-memory,-bulk-memory").is_some());
        assert_eq!(err(None, "-sign-ext,+simd128,+sign-ext"), None);
        assert!(err(None, "+sign-ext,+simd128,-sign-ext").is_some());
        assert_eq!(wasm1_error(None, "generic", "-multivalue", "+multivalue"), None);
        assert!(wasm1_error(None, "generic", "+multivalue", "-multivalue").is_some());
    }

    #[test]
    fn wasm_optional_features_and_relaxed_simd() {
        for (cpu, flags, feat, want) in [
            ("generic", "", "atomics", false), ("generic", "+atomics", "atomics", true),
            ("generic", "+atomics,-atomics", "atomics", false), ("bleeding-edge", "", "atomics", true),
            ("bleeding-edge", "-atomics", "atomics", false), ("generic", "+tail-call", "tail-call", true),
            ("bleeding-edge", "-tail-call,+tail-call", "tail-call", true),
        ] {
            assert_eq!(wasm_feature_enabled(cpu, flags.split(','), feat), want, "{cpu} {flags} {feat}");
        }
        for (cpu, unwinds, flags, want) in [
            ("generic", false, "", false), ("generic", true, "", true), ("bleeding-edge", false, "", true),
            ("generic", true, "-exception-handling", false), ("generic", false, "+exception-handling", true),
            ("bleeding-edge", true, "-exception-handling", false), ("generic", false, "-exception-handling,+exception-handling", true),
        ] {
            assert_eq!(wasm_exception_handling_feature(cpu, unwinds, flags.split(',')), want, "{cpu} {unwinds} {flags}");
        }
        for (cpu, tgt, cli, want) in [
            ("generic", "", "", false), ("generic", "", "+simd128", false), ("mvp", "", "", false),
            ("lime1", "+bulk-memory,+mutable-globals", "+simd128,+tail-call", false),
            ("generic", "", "+relaxed-simd", true), ("generic", "+relaxed-simd", "", true),
            ("generic", "", " +relaxed-simd ", true), ("generic", "", "+simd128,+relaxed-simd", true),
            ("bleeding-edge", "", "", true), ("bleeding-edge", "", "-atomics", true),
            ("bleeding-edge", "", "-relaxed-simd", false), ("bleeding-edge", "", "-simd128", false),
            ("generic", "", "+relaxed-simd,-relaxed-simd", false), ("generic", "", "-relaxed-simd,+relaxed-simd", true),
            ("generic", "", "+relaxed-simd,-simd128", false), ("generic", "", "-simd128,+relaxed-simd", true),
            ("generic", "+relaxed-simd", "-relaxed-simd", false), ("generic", "+relaxed-simd", "+simd128", true),
            ("generic", "", "+relaxed_simd,+relaxed-simd128,relaxed-simd", false),
        ] {
            assert_eq!(wasm_relaxed_simd_requested(cpu, tgt.split(',').chain(cli.split(','))), want, "{cpu} {tgt} {cli}");
        }
    }
}

#[cfg(test)]
mod symbol_name_tests {
    use super::{asm_symbol_name, canonical_symbol_name_for_target, validate_pgo_gen_dir};
    use crate::test_support::{
        ScratchDir, clean_rustc, compile_compare_llvm, forge_rustc, plugin, run_ok, run_stdout, rustc, workspace_root,
    };

    #[cfg(forge_rustc_1_102)]
    fn is_nightly() -> bool {
        rustc().arg("--version").output().ok().is_some_and(|o| String::from_utf8_lossy(&o.stdout).contains("nightly"))
    }

    #[test]
    fn symbol_names_and_pgo_gen_dir_validation() {
        for (raw, darwin, canon) in [
            ("\x01__ZN7SkPaint8setColorEj", true, "_ZN7SkPaint8setColorEj"),
            ("\x01_objc_msgSend", true, "objc_msgSend"),
            ("\x01raw_no_underscore", true, "\x01raw_no_underscore"),
            ("_plain_with_us", true, "_plain_with_us"), ("plain", true, "plain"),
            ("\x01_ZN7SkPaint8setColorEj", false, "_ZN7SkPaint8setColorEj"),
            ("\x01?setColor@SkPaint@@QEAAXI@Z", false, "?setColor@SkPaint@@QEAAXI@Z"),
            ("\x01raw", false, "raw"), ("plain", false, "plain"),
        ] {
            assert_eq!(canonical_symbol_name_for_target(raw, darwin), canon);
        }
        for (raw, darwin, asm) in [
            ("_ZN7SkPaint8setColorEj", true, "__ZN7SkPaint8setColorEj"),
            ("\x01raw_no_underscore", true, "raw_no_underscore"),
            ("\x01__ZN7SkPaint8setColorEj", true, "__ZN7SkPaint8setColorEj"),
            ("_ZN7SkPaint8setColorEj", false, "_ZN7SkPaint8setColorEj"),
            ("\x01_ZN7SkPaint8setColorEj", false, "_ZN7SkPaint8setColorEj"),
        ] {
            assert_eq!(asm_symbol_name(raw, darwin), asm);
        }

        let dir = ScratchDir::new("pgo-gen-validate");
        let file = dir.write("already_a_file", "hello");
        for ext in ["out.fprof", "out.FPROF"] {
            assert!(validate_pgo_gen_dir(&dir.join(ext).to_string_lossy()).unwrap_err().contains("output directory"));
        }
        assert!(validate_pgo_gen_dir(&file.to_string_lossy()).unwrap_err().contains("not a directory"));
        assert!(validate_pgo_gen_dir(&dir.path().to_string_lossy()).is_ok());
        assert!(validate_pgo_gen_dir(&dir.join("new_dir").to_string_lossy()).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn rust_x01_link_name_links_against_cpp_end_to_end() {
        use std::process::Command;
        let Some(plugin) = plugin() else { return };
        if !Command::new("c++").arg("--version").output().is_ok_and(|o| o.status.success()) { return; }
        let dir = ScratchDir::new("x01-link-name");
        let cpp = dir.write("paint.cpp", r#"
#include <cstdint>
struct SkPaintLike { uint32_t color; static const uint32_t kDefaultColor; void setColor(uint32_t c); uint32_t getColor() const; };
const uint32_t SkPaintLike::kDefaultColor = 0x11223340u;
void SkPaintLike::setColor(uint32_t c) { color = c; }
uint32_t SkPaintLike::getColor() const { return color; }
"#);
        let (obj, lib) = (dir.join("paint.o"), dir.join("libpaint.a"));
        run_ok(Command::new("c++").args(["-std=c++17", "-c"]).arg(&cpp).arg("-o").arg(&obj), "c++");
        run_ok(Command::new("ar").args(["rcs"]).arg(&lib).arg(&obj), "ar");
        let (prefix, cpp_std) = if cfg!(target_os = "macos") { ("_", "c++") } else { ("", "stdc++") };
        let raw_asm = if cfg!(target_arch = "aarch64") {
            r#"core::arch::global_asm!(".globl forge_raw_no_prefix", "forge_raw_no_prefix:", "mov w0, #77", "ret");"#
        } else {
            r#"core::arch::global_asm!(".globl forge_raw_no_prefix", "forge_raw_no_prefix:", "mov eax, 77", "ret");"#
        };
        let rs = dir.write("main.rs", &format!(r#"
{raw_asm}
#[repr(C)] struct SkPaintLike {{ color: u32 }}
#[unsafe(no_mangle)] pub extern "C" fn forge_unified_fn() -> u32 {{ 99 }}
unsafe extern "C" {{
    #[link_name = "\u{{1}}{prefix}_ZN11SkPaintLike13kDefaultColorE"] static DEFAULT_COLOR: u32;
    #[link_name = "\u{{1}}{prefix}_ZN11SkPaintLike8setColorEj"] fn paint_set_color(this: *mut SkPaintLike, c: u32);
    #[link_name = "\u{{1}}{prefix}_ZNK11SkPaintLike8getColorEv"] fn paint_get_color(this: *const SkPaintLike) -> u32;
    #[link_name = "\u{{1}}{prefix}forge_unified_fn"] fn unified_alias() -> u32;
    #[link_name = "\u{{1}}forge_raw_no_prefix"] fn raw_no_prefix() -> u32;
}}
fn main() {{ unsafe {{
    let mut p = SkPaintLike {{ color: 0 }};
    paint_set_color(&mut p, DEFAULT_COLOR + 5);
    assert_eq!((paint_get_color(&p), unified_alias(), raw_no_prefix()), (0x11223345, 99, 77));
}} }}
"#));
        for opt in ["0", "2"] {
            let bin = dir.exe(&format!("main_{opt}"));
            run_ok(forge_rustc(&plugin).args(["--edition=2024", &format!("-Copt-level={opt}"), "-L", &format!("native={}", dir.display()), "-l", "static=paint", "-l", cpp_std]).arg(&rs).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
        }
    }

    /// UI diagnostic parity: layout errors (spanless & spanned), duplicate main, `tail_call_track_caller`, unsigned `-Ctarget-feature`.
    #[test]
    fn ui_diagnostics_and_layout_errors() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("ui-diags");

        // 1. Spanless vtable layout error.
        let vtable = dir.write("vtable.rs", "pub trait Trait {}\nimpl<T> Trait for T {}\npub fn foo(x: &[u8; usize::MAX]) -> &dyn Trait { x as &dyn Trait }\n");
        let out = forge_rustc(&plugin).args(["--crate-type=lib", "--emit=mir", "-Cdebuginfo=0", "--error-format=json", "--out-dir"]).arg(dir.path()).arg(&vtable).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        let line = err.lines().find(|l| l.contains("\"message\":\"values of the type `[u8; usize::MAX]` are too big for the target architecture\"")).unwrap_or_else(|| panic!("{err}"));
        assert!(!out.status.success() && line.contains("\"spans\":[]"), "{line}");

        // 2. Spanned size_of_val layout error.
        let too_big = dir.write("too_big.rs", "#![feature(core_intrinsics)]\n#![allow(internal_features)]\n#[repr(C)]\npub struct Example([u8; isize::MAX as usize], [u16]);\npub fn check(x: *const Example) -> usize {\n    unsafe { std::intrinsics::size_of_val(x) }\n}\n");
        let out = forge_rustc(&plugin).args(["--crate-type=lib", "-Cdebuginfo=0", "--error-format=json", "--out-dir"]).arg(dir.path()).arg(&too_big).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        let line = err.lines().find(|l| l.contains("are too big for the target architecture\",")).unwrap_or_else(|| panic!("{err}"));
        assert!(!out.status.success() && line.contains("\"line_start\":6,\"line_end\":6,\"column_start\":14,\"column_end\":45,\"is_primary\":true"), "{line}");

        // 3. Duplicate main diagnostic without ICE.
        let dupe = dir.write("dupe.rs", "fn main() { extern \"Rust\" { fn main(); } unsafe { main(); } }\n");
        let out = forge_rustc(&plugin).arg(&dupe).arg("-o").arg(dir.exe("dupe")).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains("entry symbol `main` declared multiple times") && !err.contains("panicked at") && !err.contains("internal compiler error"), "{err}");

        // 4. Tail call of #[track_caller] emits warning at exact span and runs.
        let tc = dir.write("become.rs", "#![expect(incomplete_features)]\n#![feature(explicit_tail_calls)]\nfn a(x: u32) -> u32 {\n    become b(x);\n}\n#[track_caller]\nfn b(x: u32) -> u32 { x + 42 }\nfn c(x: u32) -> u32 { become a(x); }\nfn main() { assert_eq!(c(12), 54); }\n");
        let tc_bin = dir.exe("become");
        let out = run_ok(forge_rustc(&plugin).arg("-Zdeduplicate-diagnostics=no").arg(&tc).arg("-o").arg(&tc_bin), "become");
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(err.matches("warning: tail calling a function marked with `#[track_caller]` has no special effect").count(), 1, "{err}");
        assert!(err.contains("become.rs:4:12") && err.contains("`#[warn(tail_call_track_caller)]` on by default"), "{err}");
        run_ok(&mut std::process::Command::new(&tc_bin), "become run");

        // 5. `-Ctarget-feature=banana` warns once.
        let lib = dir.write("tf.rs", "pub fn f() {}\n");
        let out = run_ok(forge_rustc(&plugin).args(["--crate-type=rlib", "-Ctarget-feature=banana", "-Zdeduplicate-diagnostics=no", "--out-dir"]).arg(dir.path()).arg(&lib), "tf");
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(err.matches("warning: ignoring feature with missing prefix in `-Ctarget-feature`: `banana`").count(), 1, "{err}");
        assert!(err.contains("warning: 1 warning emitted"), "{err}");
    }

    /// UI runtime regressions: extern type offset panic, linkonce statics, scalar-pair niche transmute,
    /// O0 anon-const dedup, large `black_box` stack slot reuse, and consistent ended-scope local addresses.
    #[test]
    fn ui_runtime_regressions() {
        use std::process::Command;
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("ui-runtime");

        // 1. Extern type field offset panics at runtime, not compile time.
        let ext_rs = dir.write("offset.rs", r#"
#![feature(extern_types)]
extern "C" { type Opaque; }
struct Newtype(Opaque);
struct S { i: i32, j: i32, a: Newtype }
fn main() {
    let buf = [7i32; 4];
    let x: &Newtype = unsafe { &*(&buf as *const _ as *const Newtype) };
    std::hint::black_box(&x.0);
    let x: &S = unsafe { &*(&buf as *const _ as *const S) };
    assert_eq!(*std::hint::black_box(&x.i) + *std::hint::black_box(&x.j), 14);
    eprintln!("sized fields read");
    if std::env::args().count() > 1 { std::hint::black_box(&x.a); }
}
"#);
        for opt in ["0", "3"] {
            let bin = dir.exe(&format!("off-{opt}"));
            run_ok(forge_rustc(&plugin).arg(format!("-Copt-level={opt}")).arg(&ext_rs).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
            let fail = Command::new(&bin).arg("u").env("RUST_BACKTRACE", "0").output().unwrap();
            let err = String::from_utf8_lossy(&fail.stderr);
            assert!(!fail.status.success() && err.contains("sized fields read\n") && err.contains("attempted to compute the size or alignment of extern type `Opaque`"), "{err}");
        }

        // 2. Linkonce/weak statics (Unix).
        #[cfg(unix)]
        {
            let lo = dir.write("lo.rs", r#"
#![feature(linkage)]
#[linkage = "linkonce"] pub static ONCE: u32 = 4;
#[linkage = "linkonce_odr"] pub static ONCE_ODR: u32 = 5;
#[linkage = "weak"] pub static WEAK: u32 = 7;
#[linkage = "weak_odr"] pub static WEAK_ODR: u32 = 8;
fn main() { assert_eq!([&ONCE, &ONCE_ODR, &WEAK, &WEAK_ODR].map(|v| *std::hint::black_box(v)), [4, 5, 7, 8]); }
"#);
            let bin = dir.exe("lo");
            run_ok(forge_rustc(&plugin).arg(&lo).arg("-o").arg(&bin), "linkonce");
            run_ok(&mut Command::new(&bin), "linkonce run");
        }

        // 3. Scalar-pair transmute with differing field widths + O0 anon-const dedup.
        let tr = dir.write("tr.rs", r#"
#![allow(dead_code, ambiguous_wide_pointer_comparisons)]
use std::{sync::Arc, task::{Wake, Waker}};
enum Foo { A, B }
struct Bar { a: usize, b: usize }
trait T { fn id(&self) -> usize; }
impl<X> T for X { fn id(&self) -> usize { std::mem::size_of::<X>() } }
#[inline(never)] fn eq(a: *const dyn T, b: *const dyn T) -> bool { a == b }
fn main() {
    let v0: Option<(usize, Foo)> = unsafe { std::mem::transmute(Bar { a: 0, b: 0 }) };
    let v1: Option<(usize, Foo)> = unsafe { std::mem::transmute(Bar { a: 1, b: 0 }) };
    assert!(matches!(v0, Some((0, Foo::A))) && matches!(v1, Some((1, Foo::A))));
    assert!(eq(&0u8 as *const _, &0u8 as *const _) && !eq(&0u8 as *const _, &1u8 as *const _));
    const A: [u8; 2] = [b'h', b'i']; const B: &'static [u8; 2] = &A; const C: *const u8 = B as *const u8;
    assert_eq!(&A as *const u8, C);
    struct Noop; impl Wake for Noop { fn wake(self: Arc<Self>) {} }
    let w = Waker::from(Arc::new(Noop)); let c = w.clone();
    assert!(w.will_wake(&c) && c.will_wake(&w));
}
"#);
        let tr_bin = dir.exe("tr");
        run_ok(forge_rustc(&plugin).args(["-Copt-level=0", "-Cdebug-assertions"]).arg(&tr).arg("-o").arg(&tr_bin), "tr");
        run_ok(&mut Command::new(&tr_bin), "tr run");

        // 4. Large `black_box` uses one stack slot across O1/O2/O3/Os.
        let bb_src = workspace_root().join("tests/rust/black_box_large.rs");
        for opt in ["1", "2", "3", "s"] {
            let bin = dir.exe(&format!("bb-{opt}"));
            run_ok(forge_rustc(&plugin).env("FORGE_NO_LLVM_FALLBACK", "1").args(["--edition=2024", &format!("-Copt-level={opt}")]).arg(&bb_src).arg("-o").arg(&bin), opt);
            assert_eq!(run_stdout(&bin, &[], &[]).trim(), "3240", "-O{opt}");
        }

        // 5. Consistent comparisons of ended-scope local addresses (rust-lang/rust#107975).
        let addr = dir.write("addr.rs", r#"
use std::{hint::black_box, ptr};
#[inline(never)] fn cmp(a: usize, b: usize) -> bool { a == b }
#[inline(always)] fn cmp_in(a: usize, b: usize) -> bool { a == b }
macro_rules! agree { ($v:ident => $addr:expr) => {{
    let a: usize = { let $v = 0u8; $addr };
    let b: usize = { let $v = 0u8; $addr };
    let eq = cmp(a, b);
    assert_eq!(a == b, eq); assert_eq!(cmp_in(a, b), eq); assert_eq!(black_box(a) == black_box(b), eq);
    assert_eq!(format!("{}", a == b), eq.to_string()); assert_eq!(format!("{a}") == format!("{b}"), eq);
    let i = b.wrapping_sub(a);
    assert_eq!(i == 0, eq); assert_eq!(format!("{i}") == "0", eq);
    assert_eq!([10u8, 20, 30, 40].get(i).copied() == Some(10), eq);
}}; }
fn main() {
    agree!(v => &v as *const u8 as usize);
    agree!(v => ptr::from_ref(&v).addr());
    agree!(v => ptr::from_ref(&v).expose_provenance());
}
"#);
        for opt in ["0", "1", "2", "3"] {
            let bin = dir.exe(&format!("addr-{opt}"));
            run_ok(forge_rustc(&plugin).arg(format!("-Copt-level={opt}")).arg(&addr).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
        }
    }

    #[cfg(all(unix, any(target_arch = "x86_64", target_arch = "aarch64")))]
    #[test]
    fn asm_label_and_symbol_operands_match_llvm_end_to_end() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("asm-goto");
        let src = workspace_root().join("tests/rust/inline_asm_goto.rs");
        let (llvm, forge0) = compile_compare_llvm(&plugin, &dir, "O0", &src, &["-Copt-level=0"], &[]);
        for line in ["jump true false", "sign -5 -1 -1 10", "every_register 6 2013", "calls [111, 222, 333]", "addresses [true, true, true, true] quoted 0x510751"] {
            assert!(llvm.lines().any(|l| l == line), "missing `{line}`");
        }
        assert_eq!(forge0, llvm);
        let (_, forge3) = compile_compare_llvm(&plugin, &dir, "O3", &src, &["-Copt-level=3"], &[]);
        assert_eq!(forge3, llvm);
    }

    #[test]
    fn thin_lto_inlines_from_unoptimized_default_bitcode_rlib() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("thin-lto-o0");
        let aux = dir.write("aux_dep.rs", "pub fn bar() -> u32 { 3 }\n");
        let main = dir.write("main.rs", "#![allow(function_casts_as_integer)]\nextern crate aux_dep as bar;\npub fn foo() -> u32 { bar::bar() }\nfn main() { assert_eq!((foo(), bar::bar()), (3, 3)); unsafe { assert_eq!(*(foo as usize as *const u8), *(bar::bar as usize as *const u8)); } }\n");
        let mk = || { let mut c = forge_rustc(&plugin); c.env_remove("CARGO_CRATE_NAME").env_remove("RUSTFLAGS"); c };
        run_ok(mk().args(["--crate-type=rlib", "--crate-name=aux_dep", "-Cprefer-dynamic=no", "--out-dir"]).arg(dir.path()).arg(&aux), "aux");
        assert!(dir.join("libaux_dep.forge-lto").is_file());
        let bin = dir.exe("main");
        run_ok(mk().args(["-Ccodegen-units=8", "-O", "-Clto=thin", "-Cprefer-dynamic=no", "-L"]).arg(dir.path()).arg(&main).arg("-o").arg(&bin), "main");
        run_ok(&mut std::process::Command::new(&bin), "run");
        for (tag, arg, lto) in [("nobc", Some("-Cembed-bitcode=no"), None), ("lto0", None, Some("0"))] {
            let sub = dir.join(tag);
            std::fs::create_dir_all(&sub).unwrap();
            let mut cmd = mk();
            cmd.args(["--crate-type=rlib", "--crate-name=aux_dep", "-Cprefer-dynamic=no", "--out-dir"]).arg(&sub).arg(&aux);
            if let Some(a) = arg { cmd.arg(a); }
            if let Some(v) = lto { cmd.env("FORGE_LTO", v); }
            run_ok(&mut cmd, tag);
            assert!(!sub.join("libaux_dep.forge-lto").exists(), "{tag}");
        }
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_ui_e0511_async_asm_and_tail_calls() {
        use std::process::Command;
        let Some(plugin) = plugin() else { return };
        if !is_nightly() { return; }
        let dir = ScratchDir::new("nightly-ui");

        // 1. Invalid SIMD & atomic intrinsics emit exact E0511 counts without ICE/verifier errors.
        let bad = dir.write("bad.rs", r#"
#![feature(repr_simd, core_intrinsics)] #![allow(warnings)] #![crate_type = "rlib"]
use std::intrinsics::{self, AtomicOrdering::SeqCst, simd::*};
#[derive(Copy, Clone)] pub struct Foo(i64);
#[repr(simd)] #[derive(Copy, Clone)] pub struct U32x4(pub [u32; 4]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct F32x4(pub [f32; 4]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct I32x4(pub [i32; 4]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct Ptr4(pub [*mut f32; 4]);
pub unsafe fn bad_all(x: Foo, u: U32x4, f: F32x4, i: I32x4, p: Ptr4, ptr: *const u8, b: &mut bool, w: &mut Foo, d: &mut &'static dyn Fn()) {
    let _ = intrinsics::cttz(x); let _ = simd_add(0i32, 1i32); let _ = simd_add(x, x);
    let _: i32 = simd_cast(0i32); let _ = simd_select(u, 0u32, 1u32); let _: U32x4 = simd_shuffle(u, u, const { [0u32; 4] });
    let _: i32 = simd_reduce_add_ordered(f, 0); let _: f32 = simd_reduce_and(f); let _: bool = simd_reduce_all(f);
    let _ = simd_saturating_add(f, f); let _ = simd_gather(f, i, i); let _ = simd_gather(f, p, f);
    simd_scatter(f, i, i); simd_masked_store::<_, _, _, { SimdAlign::Element }>(i, ptr, i);
    let _ = simd_funnel_shl(f, f, f); let _ = simd_and(f, f);
    let _ = intrinsics::atomic_load::<_, { SeqCst }, false>(b); intrinsics::atomic_store::<_, { SeqCst }, false>(w, *w);
    let _ = intrinsics::atomic_xchg::<_, { SeqCst }>(d, *d); let _ = intrinsics::atomic_cxchg::<_, { SeqCst }, { SeqCst }>(b, false, true);
}
"#);
        let out = forge_rustc(&plugin).arg(&bad).arg("-o").arg(dir.join("libbad.rlib")).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.matches("error[E0511]").count() == 20 && !err.contains("panicked at") && !err.contains("internal compiler error") && !err.contains("verifier error"), "{err}");

        // 2. Async gen drop compiles cleanly.
        let agen = dir.write("async_gen.rs", "#![feature(async_drop, gen_blocks)] #![allow(incomplete_features, unused)] #![crate_type = \"lib\"]\npub async fn html() { async gen { gen { yield }; yield }; }\n");
        run_ok(forge_rustc(&plugin).arg("--edition=2024").arg(&agen).arg("-o").arg(dir.join("libagen.rlib")), "async_gen");

        // 3. `#[rustc_align(4096)]`, `asm!(may_unwind)` + 16-CGU plain/unwind collision, const static merge, and `simd_rem`/`simd_funnel_*`.
        let (call_inst, call_reg) = if cfg!(target_arch = "aarch64") { ("bl {}", "blr {0}") } else { ("call {}", "call {0}") };
        let run_rs = dir.write("run.rs", &format!(r#"
#![feature(rustc_attrs, fn_align, asm_unwind, adt_const_params, unsized_const_params, repr_simd, core_intrinsics)]
#![allow(incomplete_features, internal_features)]
use std::{{arch::asm, intrinsics::simd::{{simd_funnel_shl, simd_funnel_shr, simd_rem}}, panic::{{AssertUnwindSafe, catch_unwind, resume_unwind}}}};
trait Aligned {{ #[rustc_align(4096)] fn foo(&self); }}
struct Guard<'a>(&'a mut bool);
impl Drop for Guard<'_> {{ fn drop(&mut self) {{ *self.0 = true; }} }}
extern "C" fn noop() {{}}
extern "C-unwind" fn panicky() {{ resume_unwind(Box::new(())); }}
static FOO: usize = 42; const BAR: &usize = &FOO;
fn check_const<const X: &'static usize>() {{ assert_eq!(cfg!(opt_mode), std::ptr::eq(X, &FOO)); }}
mod plain_cgu {{ #[inline(never)] pub fn call_plain(f: extern "C" fn()) {{ unsafe {{ core::arch::asm!("{call_reg}", in(reg) f, clobber_abi("C")); }} }} }}
mod unwind_cgu {{ #[inline(never)] pub fn call_unwind(f: extern "C-unwind" fn()) {{ unsafe {{ core::arch::asm!("{call_reg}", in(reg) f, clobber_abi("C"), options(may_unwind)); }} }} }}
#[repr(simd)] #[derive(Copy, Clone)] struct F32x4([f32; 4]);
#[repr(simd)] #[derive(Copy, Clone)] struct U32x4([u32; 4]);
fn main() {{
    assert_eq!((<dyn Aligned>::foo as fn(_) as usize & !1) % 4096, 0);
    let mut dropped = false;
    catch_unwind(AssertUnwindSafe(|| {{ let _g = Guard(&mut dropped); unsafe {{ asm!("{call_inst}", sym panicky, clobber_abi("C"), options(may_unwind)); }} }})).unwrap_err();
    assert!(dropped);
    plain_cgu::call_plain(noop);
    let mut d2 = false;
    catch_unwind(AssertUnwindSafe(|| {{ let _g = Guard(&mut d2); unwind_cgu::call_unwind(panicky); }})).unwrap_err();
    assert!(d2);
    check_const::<BAR>();
    unsafe {{
        let r: [f32; 4] = std::mem::transmute(simd_rem(F32x4([7.5, -7.5, 10.0, 5.25]), F32x4([2.0, 2.0, 3.0, 2.5])));
        assert_eq!(r, [1.5, -1.5, 1.0, 0.25]);
        let (a, b, sh) = (U32x4([0x1234_5678, 0xaaaa_0000, 1, 0xdead_beef]), U32x4([0x9abc_def0, 0x5555, 0x8000_0000, 0xcafe_babe]), U32x4([0, 16, 1, 8]));
        assert_eq!(std::mem::transmute::<_, [u32; 4]>(simd_funnel_shl(a, b, sh)), [0x1234_5678, 0, 3, 0xadbe_efca]);
        assert_eq!(std::mem::transmute::<_, [u32; 4]>(simd_funnel_shr(a, b, sh)), [0x9abc_def0, 0, 0xc000_0000, 0xefca_feba]);
    }}
}}
"#));
        for (opt, extra) in [("0", None), ("2", Some("--cfg=opt_mode"))] {
            let bin = dir.exe(&format!("run-{opt}"));
            run_ok(forge_rustc(&plugin).args([&format!("-Copt-level={opt}"), "-Ccodegen-units=16", "-Cpanic=unwind", "-Cprefer-dynamic=no"]).args(extra).arg(&run_rs).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
        }

        // 4. Explicit tail calls (`become`) run in constant stack across O0..O3.
        let tail_src = workspace_root().join("tests/rust/explicit_tail_calls.rs");
        for opt in ["0", "1", "2", "3"] {
            let bin = dir.exe(&format!("tail_{opt}"));
            run_ok(forge_rustc(&plugin).arg(format!("-Copt-level={opt}")).arg(&tail_src).arg("-o").arg(&bin), opt);
            assert_eq!(run_stdout(&bin, &[], &[]).trim(), "ok", "-O{opt}");
        }
    }

    #[cfg(all(unix, forge_rustc_1_102))]
    #[test]
    fn eii_functions_statics_and_used_compiler_strip_end_to_end() {
        use std::process::Command;
        let Some(plugin) = plugin() else { return };
        if !is_nightly() { return; }
        let dir = ScratchDir::new("eii-strip");

        let eii = dir.write("eii.rs", r#"
#![feature(extern_item_impls)]
use std::panic::Location;
#[eii(fn_def)] pub fn call_def(x: u64) -> u64 { x + 1 }
#[track_caller] #[eii(fn_ov)] pub fn call_ov(x: u64) -> u64;
#[fn_ov] fn impl_ov(x: u64) -> u64 { assert!(Location::caller().line() > 0); x + 10 }
#[eii(st_expl)] static ST_DECL: u64;
#[st_expl] static ST_IMPL: u64 = 77;
fn main() { assert_eq!((call_def(5), call_ov(5), ST_DECL), (6, 15, 77)); assert_eq!(&ST_DECL as *const u64 as usize, &ST_IMPL as *const u64 as usize); }
"#);
        for opt in ["0", "2"] {
            let bin = dir.exe(&format!("eii-{opt}"));
            run_ok(forge_rustc(&plugin).arg(format!("-Copt-level={opt}")).arg(&eii).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
        }
        let lib = dir.write("eii_lib.rs", "#![feature(extern_item_impls)]\n#[eii(on_event)] pub fn on_event(_x: &mut u64) {}\n#[inline(never)] pub fn run_event() -> u64 { let mut e = 0; on_event(&mut e); e }\n");
        let ov = dir.write("eii_ov.rs", "#![feature(extern_item_impls)]\n#[eii_lib::on_event] fn custom(x: &mut u64) { *x = 5; }\nfn main() { assert_eq!(eii_lib::run_event(), 5); }\n");
        let rlib = dir.join("libeii_lib.rlib");
        run_ok(forge_rustc(&plugin).args(["--crate-type=rlib", "--crate-name=eii_lib", "-Copt-level=2"]).arg(&lib).arg("-o").arg(&rlib), "eii_lib");
        let ov_bin = dir.exe("eii_ov");
        run_ok(forge_rustc(&plugin).args(["-Copt-level=2", "--extern", &format!("eii_lib={}", rlib.display())]).arg(&ov).arg("-o").arg(&ov_bin), "eii_ov");
        run_ok(&mut Command::new(&ov_bin), "eii_ov run");

        let strip = dir.write("strip.rs", r#"
#![feature(used_with_arg)]
unsafe extern "C" { unsafe static FORGE_SHOULD_BE_STRIPPED_UNDEF: usize; }
#[unsafe(no_mangle)] pub unsafe fn unused_no_mangle_fn() -> usize { unsafe { FORGE_SHOULD_BE_STRIPPED_UNDEF } }
#[used(compiler)] pub static UNUSED_COMPILER_USED: unsafe fn() -> usize = || unsafe { FORGE_SHOULD_BE_STRIPPED_UNDEF };
fn main() {}
"#);
        let sbin = dir.exe("strip");
        run_ok(forge_rustc(&plugin).arg("--edition=2024").arg(&strip).arg("-o").arg(&sbin), "strip");
        run_ok(&mut Command::new(&sbin), "strip run");
    }

    #[cfg(forge_rustc_1_102)]
    #[test]
    fn nightly_sub_8byte_simd_abi_gather_and_e0511() {
        use std::process::Command;
        let Some(plugin) = plugin() else { return };
        if !is_nightly() { return; }
        let dir = ScratchDir::new("simd-sub8");

        // 1. Sub-8-byte SIMD operations, gather/scatter with 4-byte mask, and E0511/f128/zero-len errors.
        let sub8 = dir.write("sub8.rs", r#"
#![feature(repr_simd, core_intrinsics)]
use std::{intrinsics::simd::*, mem::transmute};
#[repr(simd)] #[derive(Copy, Clone)] struct U8x1([u8; 1]);
#[repr(simd)] #[derive(Copy, Clone)] struct U8x2([u8; 2]);
#[repr(simd)] #[derive(Copy, Clone)] struct I8x3([i8; 3]);
#[repr(simd)] #[derive(Copy, Clone)] struct I16x3([i16; 3]);
#[repr(simd)] #[derive(Copy, Clone)] struct I8x4([i8; 4]);
#[repr(simd)] #[derive(Copy, Clone)] struct U16x2([u16; 2]);
#[repr(simd)] #[derive(Copy, Clone)] struct U32x1([u32; 1]);
#[repr(simd)] #[derive(Copy, Clone)] struct Usize4([usize; 4]);
#[repr(simd)] #[derive(Copy, Clone)] struct Ptr4([*const usize; 4]);
#[repr(simd)] #[derive(Copy, Clone)] struct MutPtr4([*mut usize; 4]);
#[repr(simd)] #[derive(Copy, Clone)] struct Idx2([u32; 2]);
#[repr(simd)] #[derive(Copy, Clone)] struct Idx4([u32; 4]);
#[inline(never)] unsafe fn r1(a: U8x1) -> U8x1 { simd_add(a, simd_splat(7u8)) }
#[inline(never)] unsafe fn r2(a: U8x2, b: U8x2) -> U8x2 { const I: Idx2 = Idx2([0, 3]); simd_shuffle(a, b, I) }
#[inline(never)] unsafe fn r4(m: I8x4, a: I8x4, b: I8x4) -> I8x4 { const I: Idx4 = Idx4([3, 2, 1, 0]); simd_shuffle(simd_select(m, a, b), b, I) }
fn main() { unsafe {
    assert_eq!(transmute::<_, [u8; 1]>(r1(U8x1([35]))), [42]);
    assert_eq!(transmute::<_, [u8; 2]>(r2(U8x2([10, 11]), U8x2([12, 13]))), [10, 13]);
    let c3: I16x3 = simd_cast(I8x3([10, -3, -9]));
    assert_eq!([simd_extract::<_, i16>(c3, 0), simd_extract(c3, 1), simd_extract(c3, 2)], [10, -3, -9]);
    let mask = I8x4([-1, 0, -1, 0]);
    let v4 = r4(mask, I8x4([1, 2, 3, 4]), I8x4([10, 20, 30, 40]));
    assert_eq!((transmute::<_, [i8; 4]>(v4), simd_reduce_min::<_, i8>(v4), simd_reduce_max::<_, i8>(v4)), ([40, 3, 20, 1], 1, 40));
    let (sp1, sp1_c): (U32x1, U32x1) = (simd_splat(123u32), const { simd_splat(123u32) });
    assert_eq!(simd_extract::<_, u32>(sp1, 0), simd_extract::<_, u32>(sp1_c, 0));
    assert_eq!(transmute::<_, [u16; 2]>(simd_bswap(U16x2([0x1234, 0xabcd]))), [0x3412, 0xcdab]);
    let src = [10usize, 11, 12, 13];
    let g: [usize; 4] = transmute(simd_gather(Usize4([90, 91, 92, 93]), Ptr4(std::array::from_fn(|i| src.as_ptr().add(i))), mask));
    assert_eq!(g, [10, 91, 12, 93]);
    let mut dst = [0usize; 4];
    simd_scatter(Usize4([100, 101, 102, 103]), MutPtr4(std::array::from_fn(|i| dst.as_mut_ptr().add(i))), mask);
    assert_eq!(dst, [100, 0, 102, 0]);
} }
"#);
        for opt in ["0", "2"] {
            let bin = dir.exe(&format!("sub8-{opt}"));
            run_ok(forge_rustc(&plugin).args([&format!("-Copt-level={opt}"), "-Cprefer-dynamic=no"]).arg(&sub8).arg("-o").arg(&bin), opt);
            run_ok(&mut Command::new(&bin), opt);
        }

        let bad_p = dir.write("bad_p.rs", r#"
#![feature(repr_simd, core_intrinsics)] #![allow(warnings)] #![crate_type = "rlib"]
use std::intrinsics::{self, AtomicOrdering::Relaxed, simd::{simd_reduce_max, simd_reduce_min}};
#[repr(simd)] #[derive(Copy, Clone)] pub struct F32x4(pub [f32; 4]);
pub unsafe fn f(u: *mut u32, i: *mut i32, p: *mut *mut u8, v: F32x4) {
    let _ = intrinsics::atomic_xadd::<u32, u8, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_xsub::<*mut u8, u32, { Relaxed }>(p, 1);
    let _ = intrinsics::atomic_and::<u32, u16, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_nand::<*mut u8, isize, { Relaxed }>(p, 1);
    let _ = intrinsics::atomic_or::<u32, i32, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_xor::<*mut u8, *mut u8, { Relaxed }>(p, core::ptr::null_mut());
    let _ = intrinsics::atomic_max::<u32, { Relaxed }>(u, 1);
    let _ = intrinsics::atomic_min::<*mut u8, { Relaxed }>(p, core::ptr::null_mut());
    let _ = intrinsics::atomic_umax::<i32, { Relaxed }>(i, 1);
    let _ = intrinsics::atomic_umin::<*mut u8, { Relaxed }>(p, core::ptr::null_mut());
    let _: f32 = simd_reduce_min(v); let _: f32 = simd_reduce_max(v);
}
"#);
        let out = forge_rustc(&plugin).arg(&bad_p).arg("-o").arg(dir.join("libbadp.rlib")).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.matches("error[E0511]").count() == 12 && !err.contains("panicked at") && !err.contains("bitcast between differently sized types"), "{err}");

        let f128_rs = dir.write("f128.rs", "#![feature(repr_simd, core_intrinsics, f128)] #![allow(warnings)] #![crate_type = \"rlib\"]\n#[repr(simd)] #[derive(Copy, Clone)] pub struct F128x2(pub [f128; 2]);\npub unsafe fn rem_f128(a: F128x2, b: F128x2) -> F128x2 { std::intrinsics::simd::simd_rem(a, b) }\n");
        let out = forge_rustc(&plugin).arg(&f128_rs).arg("-o").arg(dir.join("libf128.rlib")).output().unwrap();
        assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("simd_rem on f128 lanes is not supported"));

        let zero_rs = dir.write("zero.rs", "#![feature(repr_simd)]\n#![allow(warnings)]\n#[repr(simd)]\nstruct Simd<T, const N: usize>([T; N]);\nfn main() {\n    let _empty = Simd([1.0_f64; 0]);\n}\n");
        let out = forge_rustc(&plugin).arg("-Cprefer-dynamic=no").arg(&zero_rs).arg("-o").arg(dir.exe("zero")).output().unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert!(!out.status.success() && err.contains("has zero elements") && err.contains("zero.rs:6:9"), "{err}");

        // 2. Cross-backend (Forge <-> LLVM) ABI parity for all sub-8-byte SIMD shapes (Rust, C, stack, mixed, callbacks).
        let lib_rs = dir.write("simd_abi_lib.rs", r#"
#![crate_type = "rlib"] #![feature(repr_simd, core_intrinsics, simd_ffi, f16)] #![allow(warnings)]
use std::{intrinsics::simd::simd_add, mem::transmute};
macro_rules! def_add { ($($ty:ident($el:ty; $n:literal) => $rf:ident, $cf:ident, $sf:ident;)*) => { $(
    #[repr(simd)] #[derive(Copy, Clone)] pub struct $ty(pub [$el; $n]);
    #[inline(never)] pub fn $rf(a: $ty, b: $ty) -> $ty { unsafe { simd_add(a, b) } }
    #[inline(never)] pub extern "C" fn $cf(a: $ty, b: $ty) -> $ty { unsafe { simd_add(a, b) } }
    #[inline(never)] pub fn $sf(a0: $ty, _: $ty, _: $ty, _: $ty, _: $ty, _: $ty, _: $ty, a7: $ty, s0: $ty, s1: $ty) -> $ty {
        unsafe { simd_add(simd_add(simd_add(a0, a7), s0), s1) }
    }
)* }; }
def_add! {
    U8x1(u8; 1) => rust_u8x1, c_u8x1, stack_u8x1; U8x2(u8; 2) => rust_u8x2, c_u8x2, stack_u8x2;
    I8x3(i8; 3) => rust_i8x3, c_i8x3, stack_i8x3; I8x4(i8; 4) => rust_i8x4, c_i8x4, stack_i8x4;
    U16x1(u16; 1) => rust_u16x1, c_u16x1, stack_u16x1; U16x2(u16; 2) => rust_u16x2, c_u16x2, stack_u16x2;
    I32x1(i32; 1) => rust_i32x1, c_i32x1, stack_i32x1; F32x1(f32; 1) => rust_f32x1, c_f32x1, stack_f32x1;
}
#[repr(simd)] #[derive(Copy, Clone)] pub struct F16x1(pub [f16; 1]);
#[repr(simd)] #[derive(Copy, Clone)] pub struct F16x2(pub [f16; 2]);
#[repr(transparent)] #[derive(Copy, Clone)] pub struct WrapI8x4(pub I8x4);
#[repr(transparent)] #[derive(Copy, Clone)] pub struct WrapI8x3(pub I8x3);
#[inline(never)] pub fn rust_f16x1(a: F16x1, b: F16x1) -> F16x1 { unsafe { let (x, y): ([u16; 1], [u16; 1]) = (transmute(a), transmute(b)); transmute([x[0] ^ y[0]]) } }
#[inline(never)] pub fn rust_f16x2(a: F16x2, b: F16x2) -> F16x2 { unsafe { let (x, y): ([u16; 2], [u16; 2]) = (transmute(a), transmute(b)); transmute([x[0] ^ y[0], x[1] ^ y[1]]) } }
#[inline(never)] pub extern "C" fn c_f16x1(a: F16x1, b: F16x1) -> F16x1 { rust_f16x1(a, b) }
#[inline(never)] pub extern "C" fn c_f16x2(a: F16x2, b: F16x2) -> F16x2 { rust_f16x2(a, b) }
#[inline(never)] pub fn stack_f16x1(a0: F16x1, _: F16x1, _: F16x1, _: F16x1, _: F16x1, _: F16x1, _: F16x1, a7: F16x1, s0: F16x1, s1: F16x1) -> F16x1 { rust_f16x1(rust_f16x1(rust_f16x1(a0, a7), s0), s1) }
#[inline(never)] pub fn stack_f16x2(a0: F16x2, _: F16x2, _: F16x2, _: F16x2, _: F16x2, _: F16x2, _: F16x2, a7: F16x2, s0: F16x2, s1: F16x2) -> F16x2 { rust_f16x2(rust_f16x2(rust_f16x2(a0, a7), s0), s1) }
#[inline(never)] pub fn rust_wrap(a: WrapI8x4, b: WrapI8x3) -> (WrapI8x4, WrapI8x3) { unsafe { (WrapI8x4(simd_add(a.0, I8x4([1, 2, 3, 4]))), WrapI8x3(simd_add(b.0, I8x3([5, 6, 7])))) } }
#[inline(never)] pub fn rust_i8x3_ref(a: I8x3, r: &[u64; 2], out: &mut [i8; 3]) -> u64 { let w: [i8; 4] = unsafe { transmute(a) }; *out = [w[0]+1, w[1]+2, w[2]+3]; r[0]+r[1] }
#[inline(never)] pub extern "C" fn mixed_stack(_: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64, _: u64,
    _: F32x1, _: F32x1, _: F32x1, _: F32x1, _: F32x1, _: F32x1, _: F32x1, _: F32x1,
    t0: u8, s1: U8x1, t1: u8, h1: F16x1, t2: u8, s4: I8x4, t3: u8, s2: U8x2) -> u64 {
    let (b1, hh, b4, b2): ([u8; 1], [u16; 1], [u8; 4], [u8; 2]) = unsafe { (transmute(s1), transmute(h1), transmute(s4), transmute(s2)) };
    (t0 as u64) + ((b1[0] as u64)<<8) + ((t1 as u64)<<16) + ((hh[0] as u64)<<24) + ((t2 as u64)<<40)
        + ((b4.iter().map(|&x| x as u64).sum::<u64>())<<48) + ((t3 as u64 + b2[0] as u64 + b2[1] as u64)<<56)
}
#[inline(never)] pub fn invoke_rust_cb(f2: fn(U8x2, U8x2)->U8x2, f3: fn(I8x3, I8x3)->I8x3, f4: fn(I8x4, I8x4)->I8x4, fu: fn(U16x2, U16x2)->U16x2, ff: fn(F32x1, F32x1)->F32x1, fh1: fn(F16x1, F16x1)->F16x1, fh2: fn(F16x2, F16x2)->F16x2,
    a2: U8x2, b2: U8x2, a3: I8x3, b3: I8x3, a4: I8x4, b4: I8x4, au: U16x2, bu: U16x2, af: F32x1, bf: F32x1, ah1: F16x1, bh1: F16x1, ah2: F16x2, bh2: F16x2) -> (U8x2, I8x3, I8x4, U16x2, F32x1, F16x1, F16x2) {
    (f2(a2,b2), f3(a3,b3), f4(a4,b4), fu(au,bu), ff(af,bf), fh1(ah1,bh1), fh2(ah2,bh2))
}
#[inline(never)] pub extern "C" fn invoke_c_cb(f4: extern "C" fn(I8x4, I8x4)->I8x4, f3: extern "C" fn(I8x3, I8x3)->I8x3, a4: I8x4, b4: I8x4, a3: I8x3, b3: I8x3, o4: *mut I8x4, o3: *mut I8x3) {
    unsafe { *o4 = f4(a4, b4); *o3 = f3(a3, b3); }
}
"#);
        let bin_rs = dir.write("simd_abi_bin.rs", r#"
#![feature(repr_simd, core_intrinsics, simd_ffi, f16)] #![allow(warnings)]
extern crate simd_abi_lib;
use simd_abi_lib::*;
use std::{intrinsics::simd::simd_add, mem::transmute};
fn i3(v: I8x3) -> [i8; 3] { let w: [i8; 4] = unsafe { transmute(v) }; [w[0], w[1], w[2]] }
fn cb2(a: U8x2, b: U8x2) -> U8x2 { unsafe { simd_add(a, b) } }
fn cb3(a: I8x3, b: I8x3) -> I8x3 { unsafe { simd_add(a, b) } }
fn cb4(a: I8x4, b: I8x4) -> I8x4 { unsafe { simd_add(a, b) } }
fn cbu(a: U16x2, b: U16x2) -> U16x2 { unsafe { simd_add(a, b) } }
fn cbf(a: F32x1, b: F32x1) -> F32x1 { unsafe { simd_add(a, b) } }
fn cbh1(a: F16x1, b: F16x1) -> F16x1 { unsafe { let (x, y): ([u16; 1], [u16; 1]) = (transmute(a), transmute(b)); transmute([x[0]^y[0]]) } }
fn cbh2(a: F16x2, b: F16x2) -> F16x2 { unsafe { let (x, y): ([u16; 2], [u16; 2]) = (transmute(a), transmute(b)); transmute([x[0]^y[0], x[1]^y[1]]) } }
extern "C" fn c_cb4(a: I8x4, b: I8x4) -> I8x4 { unsafe { simd_add(a, b) } }
extern "C" fn c_cb3(a: I8x3, b: I8x3) -> I8x3 { unsafe { simd_add(a, b) } }
fn main() { unsafe {
    for (r, c) in [(rust_u8x1(U8x1([10]), U8x1([32])), c_u8x1(U8x1([10]), U8x1([32])))] { assert_eq!(transmute::<_, [u8; 1]>(r), [42]); assert_eq!(transmute::<_, [u8; 1]>(c), [42]); }
    assert_eq!((transmute::<_, [u8; 2]>(rust_u8x2(U8x2([10, 200]), U8x2([3, 50]))), transmute::<_, [u8; 2]>(c_u8x2(U8x2([10, 200]), U8x2([3, 50])))), ([13, 250], [13, 250]));
    assert_eq!((i3(rust_i8x3(I8x3([10, -20, 30]), I8x3([1, 2, 3]))), i3(c_i8x3(I8x3([10, -20, 30]), I8x3([1, 2, 3])))), ([11, -18, 33], [11, -18, 33]));
    assert_eq!((transmute::<_, [i8; 4]>(rust_i8x4(I8x4([10,20,30,40]), I8x4([1,2,3,4]))), transmute::<_, [i8; 4]>(c_i8x4(I8x4([10,20,30,40]), I8x4([1,2,3,4])))), ([11,22,33,44], [11,22,33,44]));
    assert_eq!((transmute::<_, [u16; 1]>(rust_u16x1(U16x1([0x1234]), U16x1([0x1111]))), transmute::<_, [u16; 1]>(c_u16x1(U16x1([0x1234]), U16x1([0x1111])))), ([0x2345], [0x2345]));
    assert_eq!((transmute::<_, [u16; 2]>(rust_u16x2(U16x2([0x1234, 0x5678]), U16x2([1, 2]))), transmute::<_, [u16; 2]>(c_u16x2(U16x2([0x1234, 0x5678]), U16x2([1, 2])))), ([0x1235, 0x567a], [0x1235, 0x567a]));
    assert_eq!((transmute::<_, [i32; 1]>(rust_i32x1(I32x1([0x1234_5678]), I32x1([-8]))), transmute::<_, [i32; 1]>(c_i32x1(I32x1([0x1234_5678]), I32x1([-8])))), ([0x1234_5670], [0x1234_5670]));
    assert_eq!((transmute::<_, [f32; 1]>(rust_f32x1(F32x1([1.5]), F32x1([2.25]))), transmute::<_, [f32; 1]>(c_f32x1(F32x1([1.5]), F32x1([2.25])))), ([3.75], [3.75]));
    assert_eq!((transmute::<_, [u16; 1]>(rust_f16x1(transmute([0x3c00u16]), transmute([0x0f0fu16]))), transmute::<_, [u16; 1]>(c_f16x1(transmute([0x3c00u16]), transmute([0x0f0fu16])))), ([0x330f], [0x330f]));
    assert_eq!((transmute::<_, [u16; 2]>(rust_f16x2(transmute([0x3c00u16, 0x4000]), transmute([0x0f0fu16, 0x00ff]))), transmute::<_, [u16; 2]>(c_f16x2(transmute([0x3c00u16, 0x4000]), transmute([0x0f0fu16, 0x00ff])))), ([0x330f, 0x40ff], [0x330f, 0x40ff]));
    let (w4, w3) = rust_wrap(WrapI8x4(I8x4([10,20,30,40])), WrapI8x3(I8x3([1,2,3])));
    assert_eq!((transmute::<_, [i8; 4]>(w4), i3(w3.0)), ([11,22,33,44], [6,8,10]));
    let mut o3 = [0i8; 3]; assert_eq!((rust_i8x3_ref(I8x3([5, -10, 20]), &[1000, 234], &mut o3), o3), (1234, [6, -8, 23]));
    let z1 = U8x1([0]); assert_eq!(transmute::<_, [u8; 1]>(stack_u8x1(U8x1([1]), z1, z1, z1, z1, z1, z1, U8x1([2]), U8x1([30]), U8x1([40]))), [73]);
    let z2 = U8x2([0; 2]); assert_eq!(transmute::<_, [u8; 2]>(stack_u8x2(U8x2([1,2]), z2, z2, z2, z2, z2, z2, U8x2([3,4]), U8x2([10,20]), U8x2([30,40]))), [44, 66]);
    let z3 = I8x3([0; 3]); assert_eq!(i3(stack_i8x3(I8x3([1,2,3]), z3, z3, z3, z3, z3, z3, I8x3([4,5,6]), I8x3([10,20,30]), I8x3([40,50,60]))), [55, 77, 99]);
    let z4 = I8x4([0; 4]); assert_eq!(transmute::<_, [i8; 4]>(stack_i8x4(I8x4([1,2,3,4]), z4, z4, z4, z4, z4, z4, I8x4([5,6,7,8]), I8x4([10,20,30,40]), I8x4([10;4]))), [26, 38, 50, 62]);
    let zu1 = U16x1([0]); assert_eq!(transmute::<_, [u16; 1]>(stack_u16x1(U16x1([1]), zu1, zu1, zu1, zu1, zu1, zu1, U16x1([2]), U16x1([300]), U16x1([400]))), [703]);
    let zu2 = U16x2([0; 2]); assert_eq!(transmute::<_, [u16; 2]>(stack_u16x2(U16x2([1,2]), zu2, zu2, zu2, zu2, zu2, zu2, U16x2([3,4]), U16x2([100,200]), U16x2([300,400]))), [404, 606]);
    let zi = I32x1([0]); assert_eq!(transmute::<_, [i32; 1]>(stack_i32x1(I32x1([1]), zi, zi, zi, zi, zi, zi, I32x1([2]), I32x1([1000]), I32x1([2000]))), [3003]);
    let zf = F32x1([0.0]); assert_eq!(transmute::<_, [f32; 1]>(stack_f32x1(F32x1([1.0]), zf, zf, zf, zf, zf, zf, F32x1([2.5]), F32x1([10.0]), F32x1([20.25]))), [33.75]);
    let zh1: F16x1 = transmute([0u16]); assert_eq!(transmute::<_, [u16; 1]>(stack_f16x1(transmute([1u16]), zh1, zh1, zh1, zh1, zh1, zh1, transmute([0x20u16]), transmute([0x300u16]), transmute([0x4000u16]))), [0x4321]);
    let zh2: F16x2 = transmute([0u16; 2]); assert_eq!(transmute::<_, [u16; 2]>(stack_f16x2(transmute([1u16, 2]), zh2, zh2, zh2, zh2, zh2, zh2, transmute([0x10u16, 0x20]), transmute([0x100u16, 0x200]), transmute([0x1000u16, 0x2000]))), [0x1111, 0x2222]);
    let m = mixed_stack(0,1,2,3,4,5,6,7, zf,zf,zf,zf,zf,zf,zf,zf, 0x11, U8x1([0x22]), 0x33, transmute([0x5544u16]), 0x66, I8x4([1,2,3,4]), 7, U8x2([0x10, 0x20]));
    assert_eq!(m, 0x11u64 + (0x22<<8) + (0x33<<16) + (0x5544<<24) + (0x66<<40) + (10<<48) + ((7+0x10+0x20)<<56));
    let (r2, r3, r4, ru, rf, rh1, rh2) = invoke_rust_cb(cb2, cb3, cb4, cbu, cbf, cbh1, cbh2, U8x2([5,6]), U8x2([7,8]), I8x3([1,-2,3]), I8x3([10,20,30]), I8x4([10,20,30,40]), I8x4([1,2,3,4]), U16x2([100,200]), U16x2([5,6]), F32x1([2.5]), F32x1([4.25]), transmute([0x1234u16]), transmute([0x00ffu16]), transmute([0x1234u16, 0x5678]), transmute([0x00ffu16, 0xff00]));
    assert_eq!((transmute::<_, [u8;2]>(r2), i3(r3), transmute::<_, [i8;4]>(r4), transmute::<_, [u16;2]>(ru), transmute::<_, [f32;1]>(rf), transmute::<_, [u16;1]>(rh1), transmute::<_, [u16;2]>(rh2)), ([12,14], [11,18,33], [11,22,33,44], [105,206], [6.75], [0x1234^0x00ff], [0x1234^0x00ff, 0x5678^0xff00]));
    let (mut c4, mut c3) = (I8x4([0;4]), I8x3([0;3]));
    invoke_c_cb(c_cb4, c_cb3, I8x4([1,2,3,4]), I8x4([10,20,30,40]), I8x3([5,6,7]), I8x3([1,2,3]), &mut c4, &mut c3);
    assert_eq!((transmute::<_, [i8;4]>(c4), i3(c3)), ([11,22,33,44], [6,8,10]));
} }
"#);
        for opt in ["0", "2"] {
            for forge_bin in [true, false] {
                let tag = format!("o{opt}_{forge_bin}");
                let (rlib, bin) = (dir.join(format!("libabi_{tag}.rlib")), dir.exe(&format!("abi_{tag}")));
                let mut lc = if forge_bin { clean_rustc() } else { forge_rustc(&plugin) };
                run_ok(lc.args(["--edition=2021", &format!("-Copt-level={opt}")]).arg(&lib_rs).arg("-o").arg(&rlib), &tag);
                let mut bc = if forge_bin { forge_rustc(&plugin) } else { clean_rustc() };
                run_ok(bc.args(["--edition=2021", &format!("-Copt-level={opt}"), "-Cprefer-dynamic=no", "--extern", &format!("simd_abi_lib={}", rlib.display())]).arg(&bin_rs).arg("-o").arg(&bin), &tag);
                run_ok(&mut Command::new(&bin), &tag);
            }
        }
    }

    fn x86_cfg(cpu: &str, tf: &str, host: &[&str]) -> Vec<&'static str> {
        use rustc_target::spec::{Target, TargetTuple};
        let t = Target::expect_builtin(&TargetTuple::from_tuple("x86_64-unknown-linux-gnu"));
        let rf = t.rust_target_features();
        super::x86_target_config_features(cpu, tf, host, &|f| rf.iter().find(|&&(n, ..)| n == f).map_or(&[][..], |&(_, _, i)| i))
    }

    fn aarch64_cfg(tuple: &str, cpu: Option<&str>, cli: &str, host: &[&str]) -> Vec<&'static str> {
        use rustc_target::spec::{Target, TargetTuple};
        let t = Target::expect_builtin(&TargetTuple::from_tuple(tuple));
        let rf = t.rust_target_features();
        super::aarch64_target_config_features(cpu.unwrap_or(t.cpu.as_ref()), &t.features, cli, host, &|f| rf.iter().find(|&&(n, ..)| n == f).map_or(&[][..], |&(_, _, i)| i))
    }

    #[test]
    fn x86_target_config_features_and_avx512() {
        for (cpu, tf, want) in [
            ("x86-64", "", "x87 fxsr sse sse2"),
            ("x86-64-v2", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt cmpxchg16b lahfsahf"),
            ("x86-64-v3", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v4", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 avx512bw avx512dq avx512f avx512vl fma f16c cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64", "+cmpxchg16b,+movbe,+f16c,+xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx f16c cmpxchg16b movbe xsave"),
            ("x86-64-v3", "-f16c,-movbe,-cmpxchg16b,-xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 fma lahfsahf"),
            ("x86-64-v3", "-avx", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v3", "-sse4.2", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 popcnt bmi1 bmi2 lzcnt cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v3", "-sse3", "x87 fxsr sse sse2 popcnt bmi1 bmi2 lzcnt cmpxchg16b lahfsahf movbe xsave"),
            ("x86-64-v3", "-xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe"),
            ("x86-64-v2", "+avx2", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt avx avx2 cmpxchg16b lahfsahf"),
            ("x86-64", "+f16c", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx f16c"),
            ("x86-64", "+fma", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx fma"),
            ("x86-64", "+avx512f", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512f fma f16c"),
            ("x86-64", "+avx512bw", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512bw avx512f fma f16c"),
            ("x86-64", "+avx512bf16", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512bf16 avx512bw avx512f fma f16c"),
            ("x86-64", "+avx512bf16,-avx512bf16", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2 avx512bw avx512f fma f16c"),
            ("x86-64", "+vaes", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 aes avx avx2"),
            ("x86-64", "+vpclmulqdq", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 pclmulqdq avx"),
            ("x86-64", "+xsavec", "x87 fxsr sse sse2 xsave xsavec"),
            ("x86-64", "+lahfsahf", "x87 fxsr sse sse2 lahfsahf"),
            ("x86-64", "+avx2,-avx", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2"),
            ("x86-64", "-avx,+avx2", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 avx avx2"),
            ("x86-64", "-fxsr", "x87 sse sse2"),
            ("haswell", "-fma", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq bmi1 bmi2 lzcnt avx avx2 f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("skylake", "-xsave", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe"),
            ("haswell", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("skylake", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("skylake-avx512", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 avx512bw avx512dq avx512f avx512vl fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("znver4", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes sha bmi1 bmi2 lzcnt avx avx2 avx512bw avx512dq avx512f avx512ifma avx512vl avx512vpopcntdq fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("gracemont", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes sha bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
            ("bdver2", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 lzcnt avx fma f16c cmpxchg16b lahfsahf xsave"),
            ("bdver3", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 lzcnt avx fma f16c cmpxchg16b lahfsahf xsave xsaveopt"),
            ("bdver4", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 bmi2 lzcnt avx avx2 fma f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("btver2", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes bmi1 lzcnt avx f16c cmpxchg16b lahfsahf movbe xsave xsaveopt"),
            ("sandybridge", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq avx cmpxchg16b lahfsahf xsave xsaveopt"),
            ("ivybridge", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq avx f16c cmpxchg16b lahfsahf xsave xsaveopt"),
            ("bdver1", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes lzcnt avx cmpxchg16b lahfsahf xsave"),
            ("nehalem", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt cmpxchg16b lahfsahf"),
            ("westmere", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq cmpxchg16b lahfsahf"),
            ("silvermont", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq cmpxchg16b lahfsahf movbe"),
            ("goldmont", "", "x87 fxsr sse sse2 sse3 ssse3 sse4.1 sse4.2 popcnt pclmulqdq aes sha cmpxchg16b lahfsahf movbe xsave xsaveopt xsavec xsaves"),
        ] {
            assert_eq!(x86_cfg(cpu, tf, &[]), want.split_whitespace().collect::<Vec<_>>(), "{cpu} {tf}");
        }
        // Opt-in avxvnni, unlowered features, case-sensitivity, native host, AVX-512 subset.
        let vnni = x86_cfg("x86-64", "+avxvnni", &[]);
        assert!(vnni.contains(&"avxvnni") && vnni.contains(&"avx2") && !x86_cfg("x86-64", "+avx2", &[]).contains(&"avxvnni") && !x86_cfg("x86-64", "+avxvnni,-avx2", &[]).contains(&"avxvnni"));
        let unlowered = ["avx512cd", "avx512vbmi", "avx512vbmi2", "avx512bitalg", "avx512vnni", "avx512vp2intersect", "avx512fp16", "vaes", "vpclmulqdq", "gfni", "rdrand", "adx"];
        for (c, tf) in [("x86-64-v4", ""), ("skylake-avx512", ""), ("znver4", ""), ("x86-64", "+avx512f,+avx512cd,+avx512bw,+avx512dq,+avx512vl,+vaes,+vpclmulqdq,+gfni,+rdrand,+adx")] {
            let cfg = x86_cfg(c, tf, &[]);
            assert!(unlowered.iter().all(|f| !cfg.contains(f)), "{c} {tf}");
        }
        for (c, tf, h) in [(" X86-64-V3", "", &[][..]), ("X86-64-V3", "", &[]), ("NATIVE", "", &["avx2"]), ("not-a-cpu", "avx2,+not-a-feature,-not-a-feature", &[])] {
            assert_eq!(x86_cfg(c, tf, h), ["x87", "fxsr", "sse", "sse2"]);
        }
        let host = ["avx512f", "avx512bw", "vaes", "f16c", "cmpxchg16b", "movbe", "xsave", "xsavec", "lahfsahf", "bmi2"];
        assert_eq!(x86_cfg("native", "", &host), ["x87", "fxsr", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "aes", "bmi2", "avx", "avx2", "avx512bw", "avx512f", "fma", "f16c", "cmpxchg16b", "lahfsahf", "movbe", "xsave", "xsavec"]);
        assert_eq!(x86_cfg("native", "-avx,-xsave", &host), ["x87", "fxsr", "sse", "sse2", "sse3", "ssse3", "sse4.1", "sse4.2", "aes", "bmi2", "cmpxchg16b", "lahfsahf", "movbe"]);
        assert_eq!(x86_cfg("native", "", &[]), ["x87", "fxsr", "sse", "sse2"]);
        for (cpu, tf, want) in [
            ("sapphirerapids", "", "avx512bw avx512dq avx512f avx512ifma avx512vl avx512vpopcntdq"),
            ("cannonlake", "", "avx512bw avx512dq avx512f avx512ifma avx512vl"),
            ("x86-64", "+avx512vpopcntdq", "avx512f avx512vpopcntdq"),
            ("znver4", "-avx512vpopcntdq", "avx512bw avx512dq avx512f avx512ifma avx512vl"),
            ("x86-64", "+avx512dq", "avx512dq avx512f"), ("x86-64", "+avx512vl", "avx512f avx512vl"),
            ("x86-64", "+avx512ifma", "avx512f avx512ifma"), ("x86-64", "+avx512bw,-avx512f", ""), ("x86-64", "+avx512f,-avx", ""),
        ] {
            let got: Vec<_> = x86_cfg(cpu, tf, &[]).into_iter().filter(|f| f.starts_with("avx512")).collect();
            assert_eq!(got, want.split_whitespace().collect::<Vec<_>>(), "{cpu} {tf}");
        }
    }

    #[test]
    fn aarch64_target_config_features_and_native() {
        let m1 = "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh";
        let m2 = "neon fp-armv8 aes bti crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh";
        for (t, cpu, tf, want) in [
            ("aarch64-apple-darwin", None, "", m1), ("aarch64-apple-darwin", Some("apple-m1"), "", m1),
            ("aarch64-apple-darwin", Some("apple-m2"), "", m2), ("aarch64-apple-darwin", Some("apple-m3"), "", m2),
            ("aarch64-apple-darwin", Some("apple-m4"), "", m2), ("aarch64-apple-darwin", Some("apple-m5"), "", m2),
            ("aarch64-apple-darwin", Some("generic"), "", "neon fp-armv8"),
            ("aarch64-apple-darwin", None, "-jsconv", "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh"),
            ("aarch64-apple-darwin", None, "-sha2", "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb ssbs vh"),
            ("aarch64-apple-darwin", None, "-rcpc", "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rdm sb sha2 sha3 ssbs vh"),
            ("aarch64-apple-darwin", None, "-dpb", "neon fp-armv8 aes crc dit flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh"),
            ("aarch64-apple-darwin", None, "-fp16", "neon fp-armv8 aes crc dit dpb dpb2 flagm flagm2 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb sha2 sha3 ssbs vh"),
            ("aarch64-apple-ios", None, "", "neon fp-armv8 aes pmuv3 sha2"),
            ("aarch64-apple-ios-sim", None, "", "neon fp-armv8 aes crc dpb fp16 jsconv lor lse paca pacg pan pmuv3 ras rcpc rdm sha2 vh"),
            ("aarch64-unknown-linux-gnu", None, "", "neon fp-armv8"), ("aarch64-unknown-linux-gnu", Some("generic"), "", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", Some("cortex-a53"), "", "neon fp-armv8 aes crc pmuv3 sha2"),
            ("aarch64-unknown-linux-gnu", Some("cortex-a55"), "", "neon fp-armv8 aes crc dpb fp16 lor lse pan pmuv3 ras rcpc rdm sha2 vh"),
            ("aarch64-unknown-linux-gnu", Some("neoverse-n1"), "", "neon fp-armv8 aes crc dpb fp16 lor lse pan pmuv3 ras rcpc rdm sha2 ssbs vh"),
            ("aarch64-unknown-linux-gnu", Some("neoverse-n2"), "", "neon fp-armv8 bti crc dit dpb dpb2 flagm flagm2 fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sb ssbs vh"),
            ("aarch64-unknown-linux-gnu", Some("neoverse-v1"), "", "neon fp-armv8 aes crc dit dpb dpb2 flagm fp16 jsconv lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 rdm sha2 sha3 ssbs vh"),
            ("aarch64-unknown-linux-gnu", Some("apple-m1"), "", m1),
            ("aarch64-unknown-linux-gnu", None, "+jsconv,+crc", "neon fp-armv8 crc jsconv"),
            ("aarch64-unknown-linux-gnu", None, "+sha3", "neon fp-armv8 sha2 sha3"),
            ("aarch64-unknown-linux-gnu", None, "+sha3,-sha2", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", None, "+rcpc2,-rcpc", "neon fp-armv8"),
            ("aarch64-unknown-linux-gnu", None, "+fhm", "neon fp-armv8 fp16"),
            ("aarch64-unknown-linux-gnu", None, "+sve2", "neon fp-armv8 fp16"),
            ("aarch64-unknown-linux-gnu", None, "+lse128", "neon fp-armv8 lse"),
            ("aarch64-unknown-linux-gnu", None, "+rcpc3", "neon fp-armv8 rcpc rcpc2"),
            ("aarch64-unknown-linux-gnu", None, "+v8.3a", "neon fp-armv8 crc dpb jsconv lor lse paca pacg pan ras rcpc rdm vh"),
            ("aarch64-unknown-none", None, "", "neon fp-armv8"), ("aarch64-unknown-none-softfloat", None, "", ""),
            ("aarch64-unknown-none-softfloat", Some("apple-m1"), "", "crc dit dpb dpb2 flagm flagm2 lor lse lse2 paca pacg pan pmuv3 ras rcpc rcpc2 sb ssbs vh"),
            ("aarch64-unknown-none-softfloat", None, "+aes", "neon fp-armv8 aes"),
            ("aarch64-unknown-none-softfloat", None, "+aes,-neon", ""),
        ] {
            assert_eq!(aarch64_cfg(t, cpu, tf, &[]), want.split_whitespace().collect::<Vec<_>>(), "{t} {cpu:?} {tf}");
        }
        let unlowered = ["dotprod", "fcma", "fhm", "frintts", "bf16", "i8mm", "sve", "sve2", "sme", "sme2", "sm4", "rand", "mte", "rcpc3", "v8.1a", "v8.2a", "v8.3a", "v8.4a", "outline-atomics"];
        for (t, cpu, tf) in [("aarch64-apple-darwin", Some("apple-m1"), ""), ("aarch64-apple-darwin", Some("apple-m4"), ""), ("aarch64-unknown-linux-gnu", Some("neoverse-n2"), ""), ("aarch64-unknown-linux-gnu", None, "+dotprod,+fcma,+fhm,+frintts,+bf16,+i8mm,+sve,+sve2,+sm4,+rand,+mte,+v8.4a")] {
            let cfg = aarch64_cfg(t, cpu, tf, &[]);
            assert!(unlowered.iter().all(|f| !cfg.contains(f)), "{t} {cpu:?} {tf}");
        }
        for (t, cpu, tf, h) in [("aarch64-apple-darwin", Some(" Apple-M1 "), "", &[][..]), ("aarch64-apple-darwin", Some("Apple-M1"), "", &[]), ("aarch64-apple-darwin", Some("NATIVE"), "", &["jsconv"]), ("aarch64-unknown-linux-gnu", Some("not-a-cpu"), "crc,+not-a-feature,-not-a-feature", &[])] {
            assert_eq!(aarch64_cfg(t, cpu, tf, h), ["neon", "fp-armv8"]);
        }
        let host = ["dotprod", "fcma", "frintts", "sve2", "aes", "crc", "jsconv", "lse", "lse2", "rcpc", "rcpc2", "sha3", "bti"];
        assert_eq!(aarch64_cfg("aarch64-apple-darwin", Some("native"), "", &host), ["neon", "fp-armv8", "aes", "bti", "crc", "fp16", "jsconv", "lse", "lse2", "rcpc", "rcpc2", "sha2", "sha3"]);
        assert_eq!(aarch64_cfg("aarch64-apple-darwin", Some("native"), "-jsconv,-sha2,-rcpc", &host), ["neon", "fp-armv8", "aes", "bti", "crc", "fp16", "lse", "lse2"]);
        assert_eq!(aarch64_cfg("aarch64-unknown-linux-gnu", Some("native"), "", &[]), ["neon", "fp-armv8"]);
    }
}
