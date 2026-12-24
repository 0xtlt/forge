//! Glue between `rustc_codegen_ssa`'s CGU scheduler and Forge.
//! Optimized non-incremental multi-CGU builds merge CGUs into one Forge module
//! via `run_thin_lto` so inlining and optimizations cross CGU boundaries.

use std::ffi::OsString;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::time::Instant;

use rustc_ast::expand::allocator::AllocatorMethod;
use rustc_attr_ir::Linkage as RLinkage;
use rustc_codegen_ssa::back::lto::{SerializedModule, ThinModule, ThinShared};
use rustc_codegen_ssa::back::write::{
    CodegenContext, FatLtoInput, ModuleConfig, SharedEmitter, TargetMachineFactoryFn, ThinLtoInput,
};
use rustc_codegen_ssa::traits::{ExtraBackendMethods, WriteBackendMethods};
use rustc_codegen_ssa::{CompiledModule, ModuleCodegen, ModuleKind};
use rustc_data_structures::profiling::SelfProfilerRef;
use rustc_errors::DiagCtxt;
use rustc_hash::{FxHashMap, FxHashSet};
use rustc_middle::dep_graph::WorkProduct;
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::mono::{MonoItem, Visibility};
use rustc_middle::ty::TyCtxt;
use rustc_session::config::{OptLevel, OutputType};
#[cfg(forge_rustc_1_102)]
use rustc_session::BorrowedIncrCompSession;
use rustc_session::Session;
use rustc_span::Symbol;

use crate::base::ModuleCx;

/// Optimized non-incremental multi-CGU builds merge CGUs into one module before optimizing.
pub(crate) fn crate_wide_opt(incremental: bool) -> bool { !incremental }

/// In-memory CGU buffer for `run_thin_lto` (never serialized; incremental builds bypass crate-wide LTO).
pub(crate) struct ForgeBuffer(std::sync::Mutex<Option<ForgeModule>>);

impl rustc_codegen_ssa::traits::ModuleBufferMethods for ForgeBuffer {
    fn data(&self) -> &[u8] { &[] }
}

/// A lowered CGU waiting for machine code generation.
pub(crate) struct ForgeModule {
    module: crate::backend::ir::Module,
    opts: crate::backend::CompileOptions,
    dump_ir: bool,
    crate_private: Vec<String>,
    asm: Vec<(String, String)>,
    asm_rust_target: Option<String>,
    has_global_asm: bool,
    asm_objects: Vec<PathBuf>,
    assembly_linker: Option<Box<Command>>,
    asm_syms: Vec<String>,
    lto: &'static crate::lto::Role,
    lto_private: Vec<String>,
    whole_crate: bool,
    stable_crate_id: u64,
    debuginfo: u8,
    target_cpu: String,
    target_feature: String,
    dropped_linked_symbols: Vec<String>,
}

impl ForgeModule {
    fn new(module: crate::backend::ir::Module, opts: crate::backend::CompileOptions) -> ForgeModule {
        ForgeModule {
            module, opts, dump_ir: crate::env_flag("FORGE_DUMP_MODULE"),
            crate_private: Vec::new(), asm: Vec::new(), asm_rust_target: None, has_global_asm: false,
            asm_objects: Vec::new(), asm_syms: Vec::new(), assembly_linker: None,
            lto: &crate::lto::Role::None, lto_private: Vec::new(), whole_crate: false,
            stable_crate_id: 0, debuginfo: 0, target_cpu: String::new(), target_feature: String::new(),
            dropped_linked_symbols: Vec::new(),
        }
    }

    fn for_tcx(tcx: TyCtxt<'_>, module: crate::backend::ir::Module, opts: crate::backend::CompileOptions) -> ForgeModule {
        let mut m = Self::new(module, opts);
        m.stable_crate_id = tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64();
        m.debuginfo = debuginfo_tag(tcx.sess.opts.debuginfo);
        m.target_cpu = tcx.sess.opts.cg.target_cpu.clone().unwrap_or_default();
        m.target_feature = tcx.sess.opts.cg.target_feature.clone();
        m
    }
}

fn maybe_merge_consts(module: &mut crate::backend::ir::Module, optimize: bool) {
    if !crate::env_flag("FORGE_NO_CONST_MERGE") {
        if optimize { crate::backend::ir::merge_identical_consts_with_statics(module); }
        else { crate::backend::ir::merge_identical_consts(module); }
    }
}

fn make_compiled_module(
    name: String, kind: ModuleKind, object: Option<PathBuf>, global_asm_object: Option<PathBuf>, llvm_ir: Option<PathBuf>,
) -> CompiledModule {
    CompiledModule {
        name, kind, object, global_asm_object, dwarf_object: None, bytecode: None, assembly: None, llvm_ir,
        #[cfg(not(forge_rustc_1_100))]
        links_from_incr_cache: Vec::new(),
    }
}

static LOWERED: std::sync::Mutex<Option<FxHashMap<Symbol, ForgeModule>>> = std::sync::Mutex::new(None);

/// Batched parallel CGU lowering state when [`lower_ahead`] did not pre-lower the crate (`-O0` / incremental).
struct BatchLowerState {
    initialized: bool,
    first_batch: FxHashSet<Symbol>,
    remaining: std::collections::VecDeque<(Symbol, usize)>,
    ready: FxHashMap<Symbol, (ModuleCodegen<ForgeModule>, u64)>,
}

impl BatchLowerState {
    const fn new() -> Self {
        Self {
            initialized: false,
            first_batch: FxHashSet::with_hasher(rustc_hash::FxBuildHasher),
            remaining: std::collections::VecDeque::new(),
            ready: FxHashMap::with_hasher(rustc_hash::FxBuildHasher),
        }
    }
}

static BATCH_LOWER: std::sync::Mutex<BatchLowerState> = std::sync::Mutex::new(BatchLowerState::new());

fn frontend_threads(tcx: TyCtxt<'_>) -> usize {
    #[cfg(forge_rustc_1_102)]
    {
        use rustc_session::config::JobsMode;
        match tcx.sess.opts.jobs.frontend {
            JobsMode::Parallel(threads) => threads.get(),
            _ => 1,
        }
    }
    #[cfg(not(forge_rustc_1_102))]
    {
        if !rustc_data_structures::sync::is_dyn_thread_safe() {
            return 1;
        }
        let parsed = tcx.sess.opts.unstable_opts.threads.as_deref().and_then(|s| s.parse::<usize>().ok());
        match parsed {
            Some(0) => std::thread::available_parallelism().map_or(1, std::num::NonZeroUsize::get),
            Some(n) => n,
            None => 1,
        }
    }
}

/// Orders items in the same largest/smallest interleaved order as
/// `rustc_codegen_ssa::base::codegen_crate`.
fn interleave_largest_smallest<T: Copy>(items: &[T], size: impl Fn(T) -> usize) -> Vec<T> {
    let mut sorted: Vec<T> = items.to_vec();
    sorted.sort_by_key(|&item| std::cmp::Reverse(size(item)));
    let mid = sorted.len() / 2;
    let mut first = sorted[..mid].iter();
    let mut second = sorted[mid..].iter().rev();
    let mut order = Vec::with_capacity(sorted.len());
    loop {
        match (first.next(), second.next()) {
            (Some(&a), Some(&b)) => {
                order.push(a);
                order.push(b);
            }
            (Some(&a), None) => order.push(a),
            (None, Some(&b)) => order.push(b),
            (None, None) => break,
        }
    }
    order
}

/// Orders CGUs in the same largest/smallest interleaved order as
/// `rustc_codegen_ssa::base::codegen_crate`.
fn interleaved_cgu_order<'tcx>(
    cgus: &'tcx [rustc_middle::mono::CodegenUnit<'tcx>],
) -> Vec<&'tcx rustc_middle::mono::CodegenUnit<'tcx>> {
    let refs: Vec<_> = cgus.iter().collect();
    interleave_largest_smallest(&refs, |cgu| cgu.size_estimate())
}

/// Pre-lowers all CGUs of an optimized non-incremental crate in parallel on rustc's pool.
pub(crate) fn lower_ahead(tcx: TyCtxt<'_>) {
    use rustc_data_structures::sync::{IntoDynSyncSend, par_map};
    // Reset any per-crate lowering state before entering `codegen_crate`.
    *LOWERED.lock().unwrap() = None;
    *BATCH_LOWER.lock().unwrap() = BatchLowerState::new();
    let threads = frontend_threads(tcx);
    if threads <= 1 {
        return;
    }
    if tcx.sess.opts.optimize == OptLevel::No
        || !crate_wide_opt(tcx.sess.opts.incremental.is_some())
        || tcx.dep_graph.is_fully_enabled()
        || tcx.sess.opts.unstable_opts.no_codegen
        || !tcx.sess.opts.output_types.should_codegen()
    {
        return;
    }
    let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
    // rustc lowers that many in parallel itself.
    if cgus.len() <= threads {
        return;
    }
    let t0 = Instant::now();
    // Largest first: the pool's threads take them in this order.
    let mut order: Vec<_> = cgus.iter().collect();
    order.sort_by_key(|cgu| std::cmp::Reverse(cgu.size_estimate()));
    let names: Vec<Symbol> = order.iter().map(|cgu| cgu.name()).collect();
    let lowered: Vec<(Symbol, IntoDynSyncSend<ForgeModule>)> = par_map(names, |name| (name, IntoDynSyncSend(codegen_cgu(tcx, name))));
    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("lowered {} CGUs ahead in {:?}", lowered.len(), t0.elapsed()));
    }
    *LOWERED.lock().unwrap() = Some(lowered.into_iter().map(|(name, m)| (name, m.0)).collect());
}

/// The crate's whole-program role, computed once.
pub(crate) fn lto_role(tcx: TyCtxt<'_>) -> &'static crate::lto::Role {
    static ROLE: std::sync::OnceLock<crate::lto::Role> = std::sync::OnceLock::new();
    ROLE.get_or_init(|| crate::lto::role(tcx))
}

/// Whether an item with `Hidden` visibility is internalizable across CGUs/crates.
fn crate_private<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> bool {
    use rustc_middle::ty::{InstanceKind, ShimKind};
    let def_id = match instance.def {
        InstanceKind::Item(def_id) | InstanceKind::Shim(ShimKind::DropGlue(def_id, Some(_))) => def_id,
        InstanceKind::Shim(
            ShimKind::VTable(..) | ShimKind::Reify(..) | ShimKind::FnPtr(..)
            | ShimKind::ClosureOnce { .. } | ShimKind::DropGlue(..) | ShimKind::Clone(..),
        ) => return true,
        _ => return false,
    };
    let attrs = tcx.codegen_fn_attrs(def_id);
    !(attrs.contains_extern_indicator()
        || attrs.flags.intersects(CodegenFnAttrFlags::USED_COMPILER | CodegenFnAttrFlags::USED_LINKER)
        || !attrs.foreign_item_symbol_aliases.is_empty()
        || attrs.linkage.is_some()
        || tcx.is_entrypoint(def_id))
}

fn opt_level(tcx: TyCtxt<'_>) -> crate::backend::OptLevel {
    use crate::backend::OptLevel as O;
    if let Ok(v) = std::env::var("FORGE_OPT") {
        return match v.as_str() { "0" => O::O0, "1" => O::O1, "2" => O::O2, _ => O::O3 };
    }
    match tcx.sess.opts.optimize {
        OptLevel::No => O::O0,
        OptLevel::Less => O::O1,
        OptLevel::More | OptLevel::Size | OptLevel::SizeMin => O::O2,
        OptLevel::Aggressive => O::O3,
    }
}

fn size_policy(tcx: TyCtxt<'_>) -> crate::backend::InlinePolicy {
    use crate::backend::InlinePolicy as P;
    match tcx.sess.opts.optimize {
        _ if std::env::var_os("FORGE_OPT").is_some() => P::Default,
        OptLevel::Size => P::Size,
        OptLevel::SizeMin => P::MinSize,
        _ => P::Default,
    }
}

fn opt_size_of(policy: crate::backend::InlinePolicy) -> crate::backend::ir::OptSize {
    use crate::backend::{InlinePolicy as P, ir::OptSize as S};
    match policy { P::Size => S::Size, P::MinSize => S::MinSize, P::Default | P::ShareCallees => S::None }
}

fn inline_policy_of(size: crate::backend::ir::OptSize) -> crate::backend::InlinePolicy {
    use crate::backend::{InlinePolicy as P, ir::OptSize as S};
    match size { S::None => P::Default, S::Size => P::Size, S::MinSize => P::MinSize }
}

fn opt_level_from_number(level: u8) -> crate::backend::OptLevel {
    use crate::backend::OptLevel as O;
    match level { 0 => O::O0, 1 => O::O1, 2 => O::O2, _ => O::O3 }
}

/// Promotes the merged module's opt level / inline policy when a dependency is faster
/// or less size-restricted than the root, tagging stricter bodies with `opt_cap`/`opt_size`.
fn apply_mixed_lto_profiles(
    own: &mut crate::backend::ir::Module,
    loaded: &mut [crate::lto::Loaded],
    opts: &mut crate::backend::CompileOptions,
    override_opt: bool,
) {
    let (root_level, root_size) = (level_number(opts.opt_level), opt_size_of(opts.inline_policy));
    let (merged_level, merged_size) = if root_level == 0 || override_opt {
        (root_level, root_size)
    } else {
        loaded.iter().filter(|l| l.level > 0 && l.module.bodies.iter().any(Option::is_some))
            .fold((root_level, root_size), |(ml, ms), l| (ml.max(l.level.min(3)), ms.min(l.opt_size)))
    };
    if merged_level != root_level {
        opts.opt_level = opt_level_from_number(merged_level);
        opts.fold_identical &= root_level >= 2;
    }
    if merged_size != root_size { opts.inline_policy = inline_policy_of(merged_size); }

    let tag_bodies = |m: &mut crate::backend::ir::Module, crate_level: u8, crate_size: crate::backend::ir::OptSize| {
        let (cap_level, set_size) = (crate_level > 0 && crate_level < merged_level, crate_size > merged_size);
        if cap_level || set_size {
            for b in m.bodies.iter_mut().flatten() {
                if cap_level { b.opt_cap = if b.opt_cap == 0 { crate_level } else { b.opt_cap.min(crate_level) }; }
                if set_size { b.opt_size = b.opt_size.max(crate_size); }
            }
        }
    };
    tag_bodies(own, root_level, root_size);
    for l in loaded.iter_mut() {
        let (dl, ds) = if l.level == 0 { (root_level, root_size) } else { (l.level.min(3), l.opt_size) };
        tag_bodies(&mut l.module, dl, ds);
    }
}

fn merge_functions_enabled(tcx: TyCtxt<'_>) -> bool {
    #[cfg(forge_rustc_1_100)]
    let merge = tcx.sess.merge_functions();
    #[cfg(not(forge_rustc_1_100))]
    let merge = tcx.sess.opts.unstable_opts.merge_functions.unwrap_or(tcx.sess.target.merge_functions);
    merge != rustc_target::spec::MergeFunctions::Disabled
}

fn is_proc_macro_crate(tcx: TyCtxt<'_>) -> bool {
    tcx.crate_types().contains(&crate::CrateType::ProcMacro)
        || tcx.crates(()).iter().any(|&c| tcx.crate_name(c).as_str() == "proc_macro")
}

/// True for proc-macros and Cargo build scripts (excluded from native PGO).
fn runs_during_build(types: &[crate::CrateType], name: &str, test: bool, env: impl Fn(&str) -> bool) -> bool {
    types.contains(&crate::CrateType::ProcMacro)
        || (types == [crate::CrateType::Executable] && !test && name.starts_with("build_script_")
            && env("CARGO_PKG_NAME") && !env("CARGO_BIN_NAME"))
}

fn pgo_mode(tcx: TyCtxt<'_>) -> crate::backend::PgoMode {
    let name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
    if runs_during_build(tcx.crate_types(), name.as_str(), tcx.sess.opts.test, |v| std::env::var_os(v).is_some()) {
        return crate::backend::PgoMode::Off;
    }
    crate::pgo_mode().unwrap_or_default()
}

fn fast_o0_for(opt: crate::backend::OptLevel, is_proc_macro: bool) -> bool {
    matches!(opt, crate::backend::OptLevel::O0) && !is_proc_macro
}

fn compile_options(tcx: TyCtxt<'_>) -> crate::backend::CompileOptions {
    let opt = opt_level(tcx);
    crate::backend::CompileOptions {
        triple: rustc_codegen_ssa::back::versioned_llvm_target(tcx.sess).into_owned(),
        opt_level: opt,
        verify: cfg!(debug_assertions) || crate::env_flag("FORGE_VERIFY"),
        threads: 0, // Joins `forge_ir::threads` jobserver budget.
        function_sections: tcx.sess.opts.unstable_opts.function_sections.unwrap_or(tcx.sess.target.function_sections),
        import_redirects: allocator_redirects(tcx),
        private_statics: Vec::new(),
        inline_policy: size_policy(tcx),
        system_alloc: system_alloc(tcx),
        tls: tls_options(tcx),
        frame_pointers: frame_pointers(tcx),
        static_reloc: tcx.sess.relocation_model() == rustc_target::spec::RelocModel::Static,
        no_unique_section_names: tcx.sess.opts.unstable_opts.no_unique_section_names,
        fold_identical: merge_functions_enabled(tcx),
        pgo: pgo_mode(tcx),
        fast_o0: fast_o0_for(opt, is_proc_macro_crate(tcx)),
        relocatable_jump_tables: tcx.sess.opts.cg.link_args.iter().any(|arg| {
            arg.strip_prefix("-Wl,").unwrap_or(arg).split(',').any(|s| matches!(s, "--emit-relocs" | "-q"))
        }),
    }
}

fn frame_pointers(tcx: TyCtxt<'_>) -> crate::backend::FramePointers {
    use rustc_target::spec::FramePointer;
    let mut fp = tcx.sess.target.frame_pointer;
    fp.ratchet(tcx.sess.opts.cg.force_frame_pointers);
    match fp {
        FramePointer::Always => crate::backend::FramePointers::Always,
        FramePointer::NonLeaf => crate::backend::FramePointers::NonLeaf,
        FramePointer::MayOmit => crate::backend::FramePointers::MayOmit,
    }
}

fn tls_options(tcx: TyCtxt<'_>) -> crate::backend::TlsOptions {
    use rustc_target::spec::{RelocModel, TlsModel as R};
    use crate::backend::TlsModel;
    let all_exe = tcx.crate_types().iter().all(|&t| t == crate::CrateType::Executable);
    let reloc = tcx.sess.relocation_model();
    let model = match tcx.sess.tls_model() {
        R::GeneralDynamic | R::Emulated => TlsModel::GeneralDynamic,
        R::LocalDynamic => TlsModel::LocalDynamic,
        R::InitialExec => TlsModel::InitialExec,
        R::LocalExec => TlsModel::LocalExec,
    };
    crate::backend::TlsOptions { shared: reloc == RelocModel::Pic && !all_exe, local_definitions: all_exe || reloc == RelocModel::Pie, model }
}

/// 64-bit Apple targets whose `malloc` aligns every block to 16 bytes.
pub(crate) fn system_malloc_fast_path(tcx: TyCtxt<'_>) -> bool {
    tcx.sess.target.is_like_darwin && tcx.sess.target.pointer_width == 64
}

pub(crate) fn windows_heap_shim(tcx: TyCtxt<'_>) -> bool {
    crate::is_win64(&tcx.sess.target)
        && tcx.crate_types() == [crate::CrateType::Executable]
        && rustc_codegen_ssa::base::allocator_kind_for_codegen(tcx)
            == Some(rustc_ast::expand::allocator::AllocatorKind::Default)
        && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == rustc_span::sym::std)
}

fn system_alloc(tcx: TyCtxt<'_>) -> Option<crate::backend::SystemAlloc> {
    use rustc_ast::expand::allocator::global_fn_name;
    use rustc_span::sym;
    use rustc_symbol_mangling::mangle_internal_symbol;
    let malloc_align = if system_malloc_fast_path(tcx) {
        16
    } else if matches!(
        tcx.sess.target.llvm_target.as_ref(),
        "aarch64-unknown-linux-gnu" | "x86_64-unknown-linux-gnu" | "aarch64-unknown-linux-musl" | "x86_64-unknown-linux-musl"
    ) && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == sym::std)
    {
        1
    } else {
        return None;
    };
    if allocator_redirects(tcx).is_empty() { return None; }
    Some(crate::backend::SystemAlloc {
        names: [sym::alloc, sym::dealloc, sym::realloc].map(|m| mangle_internal_symbol(tcx, &global_fn_name(m))),
        malloc_align,
    })
}

/// Redirect `__rust_*` allocator shim calls directly to std's `__rdl_*` for static executables.
fn allocator_redirects(tcx: TyCtxt<'_>) -> Vec<(String, String)> {
    use rustc_ast::expand::allocator::{ALLOCATOR_METHODS, AllocatorKind, default_fn_name, global_fn_name};
    use rustc_symbol_mangling::mangle_internal_symbol;
    if windows_heap_shim(tcx)
        || rustc_codegen_ssa::base::allocator_kind_for_codegen(tcx) != Some(AllocatorKind::Default)
        || tcx.crate_types().iter().any(|t| *t != crate::CrateType::Executable)
    {
        return Vec::new();
    }
    ALLOCATOR_METHODS.iter()
        .map(|m| (mangle_internal_symbol(tcx, &global_fn_name(m.name)), mangle_internal_symbol(tcx, &default_fn_name(m.name))))
        .collect()
}

pub(crate) fn linkage_for(linkage: RLinkage, visibility: Visibility, is_compiler_builtins: bool) -> crate::backend::ir::Linkage {
    use crate::backend::ir::Linkage;
    match (linkage, visibility) {
        (RLinkage::External, Visibility::Default) if is_compiler_builtins => Linkage::Hidden,
        (RLinkage::External, Visibility::Default | Visibility::Protected) => Linkage::Export,
        (RLinkage::External, Visibility::Hidden) => Linkage::Hidden,
        (RLinkage::Internal, _) => Linkage::Local,
        (RLinkage::WeakAny | RLinkage::WeakODR | RLinkage::LinkOnceAny | RLinkage::LinkOnceODR, Visibility::Hidden) => {
            Linkage::Hidden
        }
        (RLinkage::WeakAny | RLinkage::WeakODR | RLinkage::LinkOnceAny | RLinkage::LinkOnceODR, _) => Linkage::Weak,
        (l, v) => panic!("unsupported linkage {l:?} / visibility {v:?}"),
    }
}

fn codegen_cgu(tcx: TyCtxt<'_>, cgu_name: Symbol) -> ForgeModule {
    let cgu = tcx.codegen_unit(cgu_name);
    let mono_items = cgu.items_in_deterministic_order(tcx);
    let mut mcx = ModuleCx::new(tcx);
    mcx.reserve_mono_items(mono_items.len());
    if let Some(dbg) = mcx.module.decls.debug.as_mut() {
        dbg.name = format!("{}.{}", dbg.name, cgu_name);
    }
    let is_compiler_builtins = tcx.is_compiler_builtins(rustc_hir::def_id::LOCAL_CRATE);
    let mut private: Vec<String> = Vec::new();
    let mut lto_private: Vec<String> = Vec::new();
    let lto = lto_role(tcx);
    let mut has_global_asm = false;
    let mut is_naked: Vec<bool> = vec![false; mono_items.len()];
    let mut fn_aliases: Vec<(forge_ir::FuncId, forge_ir::FuncId)> = Vec::new();
    let aarch64 = tcx.sess.target.arch == rustc_target::spec::Arch::AArch64;

    // Declare all functions of this CGU with their final linkage first so
    // calls between them are direct and local.
    for (idx, &(item, data)) in mono_items.iter().enumerate() {
        if let MonoItem::Fn(instance) = item {
            let attrs = tcx.codegen_instance_attrs(instance.def);
            if aarch64 {
                for feature in &attrs.target_features {
                    if !mcx.cgu_target_features.contains(&feature.name) {
                        mcx.cgu_target_features.push(feature.name);
                    }
                }
            }
            // A naked function is defined by the module's assembly.
            let id = if attrs.flags.contains(CodegenFnAttrFlags::NAKED) {
                is_naked[idx] = true;
                mcx.declare_instance_with_attrs(instance, crate::backend::ir::Linkage::Import, &attrs)
            } else {
                let linkage = linkage_for(data.linkage, data.visibility, is_compiler_builtins);
                let id = mcx.declare_instance_with_attrs(instance, linkage, &attrs);
                if data.linkage == RLinkage::External && !is_compiler_builtins
                    && (data.visibility == Visibility::Hidden || !matches!(lto, crate::lto::Role::None))
                    && crate_private(tcx, instance)
                {
                    let name = &mcx.module.decls.func(id).name;
                    if data.visibility == Visibility::Hidden {
                        private.push(name.clone());
                    }
                    if !matches!(lto, crate::lto::Role::None) {
                        lto_private.push(name.clone());
                    }
                }
                id
            };
            // Declare externally implementable item (EII) function aliases.
            for &(alias_def_id, alias_linkage, alias_vis) in &attrs.foreign_item_symbol_aliases {
                let alias_instance = rustc_middle::ty::Instance::mono(tcx, alias_def_id);
                let alias_name = crate::instance_symbol_name(tcx, alias_instance);
                if alias_name == mcx.module.decls.func(id).name {
                    continue;
                }
                let alias_ir_linkage = linkage_for(alias_linkage, alias_vis, is_compiler_builtins);
                let aliasee = mcx.module.decls.func(id).clone();
                let alias_id = mcx.module.declare_func(alias_name, aliasee.sig, alias_ir_linkage);
                let alias_decl = &mut mcx.module.decls.funcs[alias_id.index()];
                alias_decl.cold = aliasee.cold;
                alias_decl.noreturn = aliasee.noreturn;
                alias_decl.nounwind = aliasee.nounwind;
                alias_decl.target_features = aliasee.target_features;
                alias_decl.align = aliasee.align;
                mcx.instances.insert(alias_instance, alias_id);
                fn_aliases.push((alias_id, id));
            }
        }
    }

    for (idx, (item, data)) in mono_items.into_iter().enumerate() {
        match item {
            MonoItem::Fn(instance) if is_naked[idx] => {
                crate::asm::codegen_naked_fn(&mut mcx, instance, data.linkage, data.visibility)
            }
            MonoItem::Fn(instance) => crate::base::codegen_fn(&mut mcx, instance),
            MonoItem::Static(def_id) => {
                crate::constant::codegen_static(&mut mcx, def_id);
                // Statics only this crate names: the whole-program step
                // makes read-only those nothing writes, and on Win64 local.
                if !matches!(lto, crate::lto::Role::None) && !is_compiler_builtins
                    && tcx.sess.opts.cg.link_dead_code != Some(true)
                    && def_id.as_local().is_some_and(|id| !tcx.effective_visibilities(()).is_exported(id))
                    && matches!(data.linkage, RLinkage::Internal | RLinkage::External)
                {
                    let instance = rustc_middle::ty::Instance::mono(tcx, def_id);
                    let attrs = tcx.codegen_fn_attrs(def_id);
                    if attrs.link_section.is_none() && !attrs.flags.contains(CodegenFnAttrFlags::THREAD_LOCAL)
                        && crate_private(tcx, instance)
                    {
                        let name = crate::instance_symbol_name(tcx, instance);
                        lto_private.push(name.to_owned());
                        let cell = format!("__imp_{name}");
                        if mcx.module.decls.data_by_name(&cell).is_some_and(|id| mcx.module.decls.data(id).linkage != crate::backend::ir::Linkage::Import) {
                            lto_private.push(cell);
                        }
                    }
                }
            }
            MonoItem::GlobalAsm(item_id) => {
                has_global_asm = !tcx.sess.target.is_like_wasm;
                crate::asm::codegen_global_asm(&mut mcx, item_id);
            }
        }
    }
    for (alias_id, aliasee_id) in fn_aliases {
        crate::shims::codegen_fn_alias(&mut mcx, alias_id, aliasee_id);
    }
    crate::shims::maybe_create_entry_wrapper(&mut mcx, cgu.is_primary());
    mcx.finalize_constants();
    // What the assembly names is referenced from another object.
    for name in &mcx.asm_syms {
        use crate::backend::ir::Linkage;
        let decls = &mut mcx.module.decls;
        if let Some(f) = decls.func_by_name(name) && decls.func(f).linkage == Linkage::Local {
            decls.funcs[f.index()].linkage = Linkage::Hidden;
        }
        if let Some(d) = decls.data_by_name(name) && decls.data(d).linkage == Linkage::Local {
            decls.datas[d.index()].linkage = Linkage::Hidden;
        }
    }
    maybe_merge_consts(&mut mcx.module, tcx.sess.opts.optimize != rustc_session::config::OptLevel::No);

    if let Some(dbg) = mcx.module.decls.debug.as_mut() {
        dbg.funcs.sort_by_key(|f| f.func);
        dbg.vars.sort_by_key(|v| v.func);
    }
    // Avoid reading `collect_and_partition_mono_items` under incremental compilation (it is `eval_always`).
    let whole_crate = tcx.sess.opts.incremental.is_none()
        && tcx.collect_and_partition_mono_items(()).codegen_units.len() == 1;
    let mut m = ForgeModule::for_tcx(tcx, mcx.module, compile_options(tcx));
    m.has_global_asm = has_global_asm;
    m.asm = std::mem::take(&mut mcx.asm);
    m.asm_syms = std::mem::take(&mut mcx.asm_syms);
    let rust_target = tcx.sess.opts.target_triple.tuple();
    if !m.asm.is_empty() && rust_target != m.opts.triple {
        m.asm_rust_target = Some(rust_target.to_owned());
    }
    if !m.asm.is_empty() && tcx.sess.opts.output_types.contains_key(&OutputType::Object) {
        use rustc_target::spec::BinaryFormat;
        let target = AssemblerTarget { rust: rust_target, llvm: &m.opts.triple };
        m.assembly_linker = match tcx.sess.target.binary_format {
            BinaryFormat::Elf => {
                let name = format!("rust-lld{}", std::env::consts::EXE_SUFFIX);
                let lld = tcx.sess.get_tools_search_paths(false).iter().map(|p| p.join(&name))
                    .find(|p| p.is_file()).unwrap_or_else(|| PathBuf::from(name));
                Some(Command::new(lld))
            }
            BinaryFormat::Coff if tcx.sess.target.llvm_target == "x86_64-pc-windows-gnu" => {
                Some(target.command())
            }
            BinaryFormat::Coff if tcx.sess.target.llvm_target == "x86_64-pc-windows-msvc" => {
                tcx.dcx().fatal("Forge cannot combine the separate assembly object for x86_64-pc-windows-msvc with --emit=obj");
            }
            BinaryFormat::MachO => Some(target.command()),
            _ => None,
        }.map(Box::new);
    }
    m.crate_private = private;
    m.lto = lto;
    m.lto_private = lto_private;
    m.whole_crate = whole_crate;
    m
}

fn debuginfo_tag(level: rustc_session::config::DebugInfo) -> u8 {
    use rustc_session::config::DebugInfo as D;
    match level { D::None => 0, D::LineDirectivesOnly => 1, D::LineTablesOnly => 2, D::Limited => 3, D::Full => 4 }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CguCacheMode { Off, On, Verify }

fn parse_cgu_cache_mode(val: Option<&str>) -> CguCacheMode {
    let Some(v) = val.map(str::trim) else { return CguCacheMode::Off };
    if v.eq_ignore_ascii_case("verify") { CguCacheMode::Verify }
    else if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("yes") || v.eq_ignore_ascii_case("on") { CguCacheMode::On }
    else { CguCacheMode::Off }
}

fn cgu_cache_mode() -> CguCacheMode { parse_cgu_cache_mode(std::env::var("FORGE_CGU_CACHE").ok().as_deref()) }

const CGU_BODY_CACHE_OPTS: forge_ir::body_cache::BodyCacheOptions =
    forge_ir::body_cache::BodyCacheOptions { allow_non_whole_program: true, allow_debug: true, min_funcs: 16, min_insts: 32 };

fn hash_cgu_field(h: &mut blake3::Hasher, data: &[u8]) {
    h.update(&(data.len() as u64).to_le_bytes());
    h.update(data);
}

/// BLAKE3 scope key covering compiler/target/crate/CGU identity and O1+ options.
fn cgu_body_cache_key(cache_id: &[u8], module: &ForgeModule, name: &str) -> String {
    use crate::backend::{FramePointers as Fp, InlinePolicy as Ip, PgoMode, TlsModel as Tm};
    let mut h = blake3::Hasher::new();
    for f in [
        &b"forge-cgu-body-cache-v2"[..], cache_id, module.opts.triple.as_bytes(),
        module.target_cpu.as_bytes(), module.target_feature.as_bytes(),
        &module.stable_crate_id.to_le_bytes(), name.as_bytes(),
    ] { hash_cgu_field(&mut h, f); }

    let (o, d) = (&module.opts, &module.module.decls);
    let inline_tag = match o.inline_policy { Ip::Default => 0, Ip::ShareCallees => 1, Ip::Size => 2, Ip::MinSize => 3 };
    let fp_tag = match o.frame_pointers { Fp::Always => 0, Fp::NonLeaf => 1, Fp::MayOmit => 2 };
    let tls_tag = match o.tls.model { Tm::GeneralDynamic => 0, Tm::LocalDynamic => 1, Tm::InitialExec => 2, Tm::LocalExec => 3 };
    hash_cgu_field(&mut h, &[
        level_number(o.opt_level), inline_tag, u8::from(module.whole_crate), module.debuginfo,
        u8::from(d.debug.is_some()), u8::from(d.unwind), u8::from(d.unreachable_traps),
        u8::from(d.no_trap_after_noreturn), u8::from(d.commute_float_nans), u8::from(d.unordered_float_zeros),
        u8::from(d.ptr_32), u8::from(d.msvc_eh), d.wasm_features.bits(),
        u8::from(o.tls.shared), u8::from(o.tls.local_definitions), tls_tag, fp_tag,
        u8::from(o.static_reloc), u8::from(o.relocatable_jump_tables), u8::from(o.function_sections),
        u8::from(o.no_unique_section_names), u8::from(o.fold_identical), u8::from(o.verify),
    ]);
    match &o.system_alloc {
        None => hash_cgu_field(&mut h, &[0]),
        Some(sa) => {
            hash_cgu_field(&mut h, &[1]);
            hash_cgu_field(&mut h, &sa.malloc_align.to_le_bytes());
            for n in &sa.names { hash_cgu_field(&mut h, n.as_bytes()); }
        }
    }
    hash_cgu_field(&mut h, &(o.import_redirects.len() as u64).to_le_bytes());
    for (from, to) in &o.import_redirects { hash_cgu_field(&mut h, from.as_bytes()); hash_cgu_field(&mut h, to.as_bytes()); }
    hash_cgu_field(&mut h, &(o.private_statics.len() as u64).to_le_bytes());
    for n in &o.private_statics { hash_cgu_field(&mut h, n.as_bytes()); }
    match &o.pgo {
        PgoMode::Off => hash_cgu_field(&mut h, &[0]),
        PgoMode::Gen { output_path, atomic } => {
            hash_cgu_field(&mut h, &[1, u8::from(*atomic)]);
            hash_cgu_field(&mut h, output_path.as_bytes());
        }
        PgoMode::Use(profile) => {
            hash_cgu_field(&mut h, &[2]);
            hash_cgu_field(&mut h, &profile.content_hash());
        }
    }
    h.finalize().to_hex().to_string()
}

fn cgu_body_cache_path(module: &ForgeModule, name: &str) -> Option<PathBuf> {
    let root = crate::lto::cache_root()?;
    let cache_id = std::env::var_os("__FORGE_LTO_CACHE_ID")?;
    Some(root.join("cgu").join(format!("{}.fcache", cgu_body_cache_key(cache_id.as_encoded_bytes(), module, name))))
}

fn purge_verified_caches(body_cache: Option<&Path>, object: Option<&Path>) -> Vec<String> {
    let mut purged = Vec::new();
    let mut remove = |p: PathBuf| { let _ = std::fs::remove_file(&p); purged.push(p.display().to_string()); };
    if let Some(path) = body_cache {
        for ext in ["early", "bodies", "codegen"] { remove(path.with_extension(ext)); }
    }
    if let Some(object) = object {
        remove(object.to_path_buf());
        remove(crate::lto::cache_linked_drop_path(object));
    }
    purged
}

fn print_body_cache_stats(name: &str, cgu: bool, s: forge_ir::body_cache::BodyCacheStats) {
    if !forge_ir::time::enabled() || !(cgu || s.any_activity()) { return; }
    forge_ir::time::print(format_args!(
        "cgu {name}: {} early {}/{} bodies {}/{} codegen {}/{}",
        if cgu { "cgu-cache" } else { "whole-program cache" },
        s.early.hits, s.early.total(), s.bodies.hits, s.bodies.total(), s.codegen.hits, s.codegen.total(),
    ));
}

fn level_number(l: crate::backend::OptLevel) -> u8 {
    use crate::backend::OptLevel as O;
    match l { O::O0 => 0, O::O1 => 1, O::O2 => 2, O::O3 => 3 }
}

fn lto_raw(module: &ForgeModule) -> bool { matches!(module.opts.opt_level, crate::backend::OptLevel::O0) }

fn whole_program_cache(module: &ForgeModule, name: &str) -> Option<(PathBuf, PathBuf)> {
    let crate::lto::Role::Link { paths, .. } = module.lto else { return None };
    if !module.whole_crate || module.dump_ir { return None; }
    crate::lto::cache_root()?;
    let t = Instant::now();
    let deps = crate::lto::deps_key(paths)?;
    let id = std::env::var_os("__FORGE_LTO_CACHE_ID")?;
    let lto = std::env::var_os("FORGE_LTO").unwrap_or_default();
    let key = whole_program_key(module, name, id.as_encoded_bytes(), lto.as_encoded_bytes())?;
    let found = crate::lto::cache_paths(&deps, &key, crate::lto::hint());
    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("{name}: whole-program key in {:?}", t.elapsed()));
    }
    found
}

fn whole_program_key(module: &ForgeModule, name: &str, cache_id: &[u8], lto: &[u8]) -> Option<String> {
    let crate::lto::Role::Link { localize_statics, exports, .. } = module.lto else { return None };
    let mut k = crate::lto::Key::new();
    for f in [&b"forge-whole-program 1"[..], cache_id, lto, name.as_bytes(), &[u8::from(*localize_statics)]] { k.field(f); }
    if let Some(exports) = exports { exports.key_into(&mut k); }
    let o = &module.opts;
    k.field(&[o.relocatable_jump_tables as u8]);
    k.field(format!("{:?}", (&o.triple, level_number(o.opt_level), o.verify, o.function_sections, &o.import_redirects, &o.system_alloc, o.inline_policy, o.tls, o.static_reloc, o.no_unique_section_names, o.fold_identical, o.fast_o0)).as_bytes());
    crate::lto::key_pgo_into(&o.pgo, &mut k);
    for list in [&module.crate_private, &module.lto_private, &module.asm_syms] {
        k.field(&(list.len() as u64).to_le_bytes());
        for n in list { k.field(n.as_bytes()); }
    }
    k.field(&(module.asm.len() as u64).to_le_bytes());
    for (sym, text) in &module.asm { k.field(sym.as_bytes()); k.field(text.as_bytes()); }
    k.field(&forge_ir::body_cache::module_digest(&module.module, "forge-whole-program-own 1")?);
    Some(k.hex())
}

struct MergedModules {
    paths: Vec<PathBuf>,
    helpers: Vec<&'static crate::lto::AssemblyHelper>,
    extra_asm: Vec<PathBuf>,
}

static MERGED: std::sync::Mutex<MergedModules> = std::sync::Mutex::new(MergedModules { paths: Vec::new(), helpers: Vec::new(), extra_asm: Vec::new() });

/// The modules (`.forge-lto` paths) of [`MERGED`].
pub(crate) fn merged() -> Vec<PathBuf> {
    MERGED.lock().unwrap().paths.clone()
}

fn remember_merged(paths: &[PathBuf], helpers: &'static [crate::lto::AssemblyHelper]) {
    let mut merged = MERGED.lock().unwrap();
    for helper in helpers {
        if paths.contains(&helper.module) && !merged.paths.contains(&helper.module) {
            merged.helpers.push(helper);
        }
    }
    merged.paths.extend_from_slice(paths);
}

pub(crate) fn lto_assembly_objects(outputs: &rustc_session::config::OutputFilenames) -> Result<Vec<CompiledModule>, String> {
    let (helpers, mut objects) = {
        let mut merged = MERGED.lock().unwrap();
        (std::mem::take(&mut merged.helpers), std::mem::take(&mut merged.extra_asm))
    };
    for helper in helpers {
        let name = format!("forge-lto-asm.{}", objects.len());
        let object = outputs.temp_path_for_cgu(OutputType::Object, &name);
        std::fs::write(&object, &helper.bytes).map_err(|e| format!("cannot write {}: {e}", object.display()))?;
        objects.push(object);
    }
    Ok(objects.into_iter().enumerate().map(|(i, object)| {
        make_compiled_module(format!("forge-lto-asm.{i}"), ModuleKind::Regular, None, Some(object), None)
    }).collect())
}

type DeferredDeps = (Vec<(String, PathBuf)>, crate::backend::CompileOptions);

/// What [`deferred_objects`] needs, found while the `TyCtxt` is there.
static DEFERRED: std::sync::Mutex<Option<DeferredDeps>> = std::sync::Mutex::new(None);

/// Notes the dependencies whose rlibs carry no native code (see
/// `crate::lto`, "libraries without native code").
pub(crate) fn note_deferred_deps(tcx: TyCtxt<'_>) {
    let deps = crate::lto::deferred_deps(tcx);
    if !deps.is_empty() {
        *DEFERRED.lock().unwrap() = Some((deps, compile_options(tcx)));
    }
}

/// The objects of the dependencies whose rlibs carry no native code and
/// that the whole-program step did not link: compiled from their modules
/// (or taken from an earlier link's), to be linked as this crate's own.
pub(crate) fn deferred_objects(outputs: &rustc_session::config::OutputFilenames) -> Result<Vec<CompiledModule>, String> {
    let Some((deps, opts)) = DEFERRED.lock().unwrap().take() else { return Ok(Vec::new()) };
    let merged = MERGED.lock().unwrap().paths.clone();
    let todo: Vec<(String, PathBuf, PathBuf)> = deps
        .into_iter()
        .filter(|(_, module)| !merged.contains(module))
        .enumerate()
        .map(|(i, (krate, module))| {
            let object = outputs.temp_path_for_cgu(OutputType::Object, &format!("forge-deferred.{krate}.{i}"));
            (krate, module, object)
        })
        .collect();
    if todo.is_empty() {
        return Ok(Vec::new());
    }
    let t0 = Instant::now();
    // A few modules at once (most are small, and a large one fans out per
    // function by itself); the ones another process is compiling (see
    // `lto::native_object`) come last, when it has likely finished.
    let next = std::sync::atomic::AtomicUsize::new(0);
    let later: std::sync::Mutex<Vec<usize>> = Default::default();
    let failed: std::sync::Mutex<Option<String>> = Default::default();
    let config = std::env::var_os("__FORGE_CONFIG_ID");
    let one = |i: usize, wait: bool| {
        let (krate, module, object) = &todo[i];
        let t = Instant::now();
        match crate::lto::native_object(module, &opts, object, wait, config.as_deref()) {
            Ok(true) => {
                if forge_ir::time::enabled() {
                    forge_ir::time::print(format_args!("native code of `{krate}` from {} in {:?}", module.display(), t.elapsed()));
                }
            }
            Ok(false) => later.lock().unwrap().push(i),
            Err(e) => {
                failed.lock().unwrap().get_or_insert(e);
            }
        }
    };
    // All of them, and the threads of the modules they compile, are within
    // what this rustc was given.
    crate::backend::ir::threads::run(4.min(todo.len()), || {
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if i >= todo.len() || failed.lock().unwrap().is_some() {
                break;
            }
            one(i, false);
        }
    });
    for i in std::mem::take(&mut *later.lock().unwrap()) {
        one(i, true);
    }
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("native code of {} dependencies in {:?}", todo.len(), t0.elapsed()));
    }
    Ok(todo
        .into_iter()
        .enumerate()
        .map(|(i, (krate, _, object))| {
            make_compiled_module(format!("forge-deferred.{krate}.{i}"), ModuleKind::Regular, Some(object), None, None)
        })
        .collect())
}

/// Whole-program LTO step for a whole-crate module.
fn whole_program(module: &mut ForgeModule, name: &str, cache: &mut Option<(PathBuf, PathBuf)>) -> Result<(), String> {
    use crate::backend::ir::Linkage;
    if !module.whole_crate { return Ok(()); }
    let t0 = Instant::now();
    match module.lto {
        crate::lto::Role::None => {}
        crate::lto::Role::Write(path) if lto_raw(module) => {
            crate::lto::write(path, &module.module, &module.lto_private, &module.asm_syms, level_number(module.opts.opt_level), opt_size_of(module.opts.inline_policy))?;
            if forge_ir::time::enabled() {
                forge_ir::time::print(format_args!("{name}: wrote LTO module {} in {:?}", path.display(), t0.elapsed()));
            }
        }
        crate::lto::Role::Write(_) => {}
        crate::lto::Role::Link { paths, helpers, localize_statics, exports, opaque_crates, is_dylib } => {
            let only: Option<Vec<String>> = std::env::var("FORGE_LTO_ONLY").ok().map(|v| v.split(',').map(str::to_string).collect());
            let paths: Vec<_> = paths.iter().filter(|p| only.as_ref().is_none_or(|o| o.iter().any(|w| p.to_string_lossy().contains(w.as_str())))).cloned().collect();
            let decls = &module.module.decls;
            let mut own = decls.funcs.iter().map(|d| d.name.as_str())
                .chain(decls.datas.iter().map(|d| d.name.as_str()))
                .chain(decls.data_aliases.iter().map(|a| a.name.as_str()))
                .chain(module.asm_syms.iter().map(String::as_str))
                .chain(exports.iter().flat_map(|e| e.names()).map(String::as_str));
            let (mut loaded, actual_key) = match crate::lto::take_or_read(&paths, &mut own) {
                Ok(loaded) => loaded,
                Err(e) if crate::lto::lenient() => {
                    if forge_ir::time::enabled() { forge_ir::time::print(format_args!("{name}: no whole-program step: {e}")); }
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            if let Some((object, _)) = cache
                && object.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) != actual_key.as_deref()
            {
                *cache = None;
            }
            let t1 = t0.elapsed();
            let mut private = FxHashSet::with_capacity_and_hasher(module.lto_private.len() + loaded.iter().map(|l| l.private.len()).sum::<usize>(), Default::default());
            private.extend(module.lto_private.drain(..));
            let mut asm_syms = FxHashSet::with_capacity_and_hasher(module.asm_syms.len() + loaded.iter().map(|l| l.asm_syms.len()).sum::<usize>(), Default::default());
            asm_syms.extend(module.asm_syms.iter().cloned());
            let mut own = std::mem::take(&mut module.module);
            apply_mixed_lto_profiles(&mut own, &mut loaded, &mut module.opts, std::env::var_os("FORGE_OPT").is_some());
            let mut parts = Vec::with_capacity(1 + loaded.len());
            parts.push(own);
            for l in loaded {
                private.extend(l.private);
                asm_syms.extend(l.asm_syms);
                parts.push(l.module);
            }
            let n = parts.len();
            let mut m = crate::backend::ir::try_merge_modules(parts)?;
            maybe_merge_consts(&mut m, module.opts.opt_level != crate::backend::OptLevel::O0);
            let (mut internalized, mut dropped_linked, exports) = (0, Vec::new(), exports.as_ref());
            for (i, d) in m.decls.funcs.iter_mut().enumerate() {
                if matches!(d.linkage, Linkage::Hidden | Linkage::Export) && crate::lto::internalizable(&d.name, &private, &asm_syms, exports) {
                    if m.bodies.get(i).is_some_and(|b| b.is_some()) {
                        d.linkage = Linkage::Local;
                        internalized += 1;
                        if *is_dylib { dropped_linked.push(d.name.clone()); }
                    } else if *is_dylib {
                        dropped_linked.push(d.name.clone());
                    }
                }
            }
            if *localize_statics && only.is_none() {
                for d in &m.decls.datas {
                    if matches!(d.linkage, Linkage::Hidden | Linkage::Export) && crate::lto::internalizable(&d.name, &private, &asm_syms, exports) {
                        module.opts.private_statics.push(d.name.clone());
                        if *is_dylib { dropped_linked.push(d.name.clone()); }
                    }
                }
            }
            if *is_dylib {
                dropped_linked.sort_unstable();
                dropped_linked.dedup();
                module.dropped_linked_symbols = dropped_linked;
            }
            let frozen = if only.is_none() { crate::lto::freeze_unwritten_statics(&mut m, &private, &asm_syms, exports) } else { 0 };
            m.decls.whole_program = true;
            remember_merged(&paths, helpers);
            module.module = m;
            module.opts.threads = 0;
            if forge_ir::time::enabled() {
                use std::fmt::Write as _;
                let mut kind = String::new();
                if let Some(n) = exports.and_then(|e| e.dylib_export_count()) { let _ = write!(kind, ", dylib exporting {n}"); }
                if *opaque_crates > 0 {
                    let pins = exports.map_or(0, |e| e.opaque_pin_count());
                    let _ = write!(kind, ", {opaque_crates} opaque {} pinning {pins} boundary symbols", if *opaque_crates == 1 { "crate" } else { "crates" });
                }
                forge_ir::time::print(format_args!(
                    "{name}: whole program of {n} crates ({} fns, {internalized} made local, {frozen} statics read-only{kind}): read {t1:?}, linked {:?}",
                    module.module.defined_funcs().count(), t0.elapsed()
                ));
            }
        }
    }
    Ok(())
}

/// MinGW binutils cannot open paths beyond MAX_PATH, even when Rust can.
/// Keep Cargo's artifact names and working directory (used by .include), but
/// hand the tools short temporary filenames when a codegen unit needs them.
fn run_object_tool(
    cmd: &mut std::process::Command,
    inputs: &[&Path],
    output: &Path,
) -> std::io::Result<std::process::Output> {
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let long_path = |p: &Path| std::path::absolute(p).is_ok_and(|abs| abs.as_os_str().encode_wide().count() >= 260);
        if long_path(output) || inputs.iter().any(|p| long_path(p)) {
            let dir = rustc_fs_util::TempDirBuilder::new().prefix("forge-asm").tempdir_in(std::env::temp_dir())?;
            let staged = dir.path().join("out.o");
            cmd.arg("-o").arg(&staged);
            for (i, input) in inputs.iter().enumerate() {
                let mut file = dir.path().join(i.to_string());
                if let Some(ext) = input.extension() {
                    file.set_extension(ext);
                }
                std::fs::copy(input, &file)?;
                cmd.arg(file);
            }
            let result = cmd.output()?;
            if result.status.success() {
                std::fs::copy(staged, output)?;
            }
            return Ok(result);
        }
    }
    cmd.arg("-o").arg(output).args(inputs).output()
}

#[derive(Clone, Copy)]
pub(crate) struct AssemblerTarget<'a> {
    pub rust: &'a str,
    pub llvm: &'a str,
}

impl AssemblerTarget<'_> {
    /// CC and CFLAGS use the Rust target first, then the legacy LLVM names.
    fn env(self, name: &str, var: impl Fn(&str) -> Option<OsString>) -> Option<OsString> {
        let get = |key: &str| var(key).filter(|v| v.to_str().is_none_or(|s| !s.trim().is_empty()));
        get(&format!("{name}_{}", self.rust))
            .or_else(|| get(&format!("{name}_{}", self.rust.replace(['-', '.'], "_"))))
            .or_else(|| {
                if self.rust == self.llvm {
                    return None;
                }
                get(&format!("{name}_{}", self.llvm))
                    .or_else(|| get(&format!("{name}_{}", self.llvm.replace('-', "_"))))
            })
            .or_else(|| if is_cross(self.llvm) { get(&format!("TARGET_{name}")) } else { None })
            .or_else(|| get(name))
    }

    fn cc(self, var: impl Fn(&str) -> Option<OsString>) -> Option<OsString> {
        self.env("CC", var)
    }

    fn cflags_target(self, var: impl Fn(&str) -> Option<OsString>) -> Option<String> {
        extract_target_flag(&self.env("CFLAGS", var)?.to_string_lossy())
    }

    fn command(self) -> Command {
        let cc = self.cc(|v| std::env::var_os(v));
        let cflags_target = self.cflags_target(|v| std::env::var_os(v));
        assembler_command_with_target(self.llvm, cc, cflags_target.as_deref())
    }
}

#[cfg(test)]
pub(crate) fn assembler_command(triple: &str, cc: Option<OsString>) -> Command {
    assembler_command_with_target(triple, cc, None)
}

fn assembler_command_with_target(
    triple: &str,
    cc: Option<OsString>,
    cflags_target: Option<&str>,
) -> Command {
    let msvc = triple == "x86_64-pc-windows-msvc";
    let target_apple = triple.contains("apple");
    // Clang must produce COFF for MSVC even when the host uses ELF.
    // Apple targets and macOS's default `cc` are also clang and take `-target`.
    // Bare `clang` drivers used for cross targets (such as NDK's `clang`
    // configured via `CC_<triple>`) also need `-target`, honouring any
    // explicit target triple (such as Android API levels) from `CFLAGS_<triple>`.
    let (mut cmd, target_flag) = match cc {
        Some(cc) => {
            let cmd = compiler_command(&cc);
            let needs_target =
                msvc || target_apple || cflags_target.is_some() || (is_cross(triple) && is_clang_driver(&cmd));
            (cmd, needs_target)
        }
        None if msvc => (Command::new("clang"), true),
        None => match (!target_apple).then(|| cross_assembler(triple)).flatten() {
            Some((program, flag)) => (Command::new(program), flag),
            None if cfg!(all(windows, target_env = "msvc")) => (Command::new("clang"), target_apple),
            None if cfg!(windows) => (Command::new("gcc"), target_apple),
            None => (Command::new("cc"), cfg!(target_vendor = "apple") || target_apple),
        },
    };
    if target_flag {
        cmd.arg("-target").arg(cflags_target.unwrap_or(triple));
    }
    cmd
}

// Even on Linux, `cc` can be clang. Share the probe across codegen units
// and reassembly after aliasing local symbols.
pub(crate) fn uses_gnu_as(target: AssemblerTarget<'_>) -> bool {
    use std::sync::{Mutex, OnceLock};

    type Cache = Mutex<FxHashMap<(String, Option<OsString>, Option<String>), bool>>;
    static CACHE: OnceLock<Cache> = OnceLock::new();
    let triple = target.llvm;
    let cc = target.cc(|v| std::env::var_os(v));
    let cflags_target = target.cflags_target(|v| std::env::var_os(v));
    let mut cache = CACHE.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    *cache.entry((triple.to_owned(), cc, cflags_target)).or_insert_with_key(|(_, cc, cflags_target)| {
        assembler_command_with_target(triple, cc.clone(), cflags_target.as_deref())
            .env("LC_ALL", "C")
            .args(["-c", "-x", "assembler", "-Wa,--version", "-", "-o", if cfg!(windows) { "NUL" } else { "/dev/null" }])
            .output()
            .is_ok_and(|out| out.stdout.starts_with(b"GNU assembler"))
    })
}

/// Both in-place x86 templates and whole assembly files go through here.
/// Probe the assembler only for sources that would change.
pub(crate) fn write_assembly(target: AssemblerTarget<'_>, source: &Path, text: &str) -> std::io::Result<()> {
    let triple = target.llvm;
    if triple.starts_with("x86_64-") && triple.contains("-linux-")
        && let Some(adapted) = crate::asm::gnu::adapt(text)
        && uses_gnu_as(target)
    {
        return std::fs::write(source, adapted);
    }
    std::fs::write(source, text)
}

/// Assembles `source` (AT&T syntax at the start, like `as`) into `object` with
/// the assembler for `target`.
pub(crate) fn run_assembler(
    target: AssemblerTarget<'_>,
    source: &Path,
    object: &Path,
) -> std::io::Result<std::process::Output> {
    let triple = target.llvm;
    if triple == "x86_64-pc-windows-msvc"
        && target.cc(|v| std::env::var_os(v)).is_none()
        && let Some(mut cmd) = rustc_assembler(triple, false, on_path("clang"), source)?
    {
        let out = cmd.arg("-o").arg(object).output();
        let _ = std::fs::remove_file(source.with_extension("rs"));
        return out;
    }
    run_object_tool(target.command().arg("-c"), &[source], object)
}

/// rustup's MSVC toolchain needs no C compiler. Without one set or `clang` on
/// `PATH`, the rustc this backend runs in assembles the file: LLVM's
/// integrated assembler, behind a `global_asm!` that includes it.
fn rustc_assembler(triple: &str, cc_set: bool, clang: bool, source: &Path) -> std::io::Result<Option<Command>> {
    if triple != "x86_64-pc-windows-msvc" || cc_set || clang {
        return Ok(None);
    }
    let Ok(rustc) = std::env::current_exe() else { return Ok(None) };
    rustc_assembler_with(triple, cc_set, clang, &rustc, source)
}

fn rustc_assembler_with(
    triple: &str,
    cc_set: bool,
    clang: bool,
    rustc: &Path,
    source: &Path,
) -> std::io::Result<Option<Command>> {
    if triple != "x86_64-pc-windows-msvc" || cc_set || clang {
        return Ok(None);
    }
    if !rustc.file_stem().is_some_and(|s| s.eq_ignore_ascii_case("rustc")) {
        return Ok(None);
    }
    let stub = source.with_extension("rs");
    std::fs::write(&stub, rustc_assembly_stub(source))?;
    let mut cmd = Command::new(rustc);
    cmd.args(["--crate-type=lib", "--emit=obj", "--crate-name=forge_asm", "-Cpanic=abort", "--cap-lints=allow"]);
    cmd.arg("--target").arg(triple).arg(&stub);
    Ok(Some(cmd))
}

fn rustc_assembly_stub(source: &Path) -> String {
    // The stub sits next to `source`, and include_str! resolves from the stub's directory.
    let name = source.file_name().map_or_else(|| source.to_string_lossy(), |n| n.to_string_lossy());
    format!("#![no_std]\ncore::arch::global_asm!(include_str!({:?}), options(att_syntax, raw));\n", name)
}

/// Whether `triple` names another architecture or OS than the host's, so the
/// host's own C compiler would assemble for the wrong machine.
fn is_cross(triple: &str) -> bool {
    let arch = match triple.split('-').next().unwrap_or("") {
        "arm64" => "aarch64",
        a => a,
    };
    let os = [
        "android", "ios", "tvos", "watchos", "visionos", "windows", "linux", "macos", "freebsd", "netbsd", "openbsd",
        "wasi", "wasm",
    ]
    .into_iter()
    .find(|os| triple.contains(os))
    .or(triple.contains("darwin").then_some("macos"));
    arch != std::env::consts::ARCH || os.is_some_and(|os| os != std::env::consts::OS)
}

/// A literal executable path may contain spaces. Otherwise CC can name a
/// wrapper and compiler or include flags before the assembler arguments.
fn compiler_command(cc: &std::ffi::OsStr) -> Command {
    if !Path::new(cc).is_file()
        && let Some(raw) = cc.to_str()
        && let Some((program, args)) = split_cflags(raw).split_first()
    {
        let mut cmd = Command::new(program);
        cmd.args(args);
        return cmd;
    }
    Command::new(cc)
}

/// Whether the compiler behind any wrappers is a bare `clang` driver (such as `clang`,
/// `/path/to/clang`, `clang-18`, or `clang++`) rather than a
/// target-prefixed driver (`aarch64-linux-android24-clang`) or GCC.
fn is_clang_driver(cmd: &Command) -> bool {
    let words = std::iter::once(cmd.get_program()).chain(cmd.get_args());
    let Some(lower) = words
        .map_while(|word| Some(Path::new(word).file_stem()?.to_str()?.to_ascii_lowercase()))
        .find(|stem| !matches!(stem.as_str(), "ccache" | "sccache" | "distcc"))
    else {
        return false;
    };
    let base = lower.strip_prefix("clang++").or_else(|| lower.strip_prefix("clang"));
    match base {
        Some("") => true,
        Some(rest) => rest.strip_prefix('-').is_some_and(|v| {
            !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit() || b == b'.')
        }),
        None => false,
    }
}

/// Splits a `CC` or `CFLAGS` string into shell-like words.
fn split_cflags(raw: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let mut in_word = false;
    let mut quote: Option<char> = None;
    let mut chars = raw.chars();
    while let Some(c) = chars.next() {
        match quote {
            Some('\'') => {
                if c == '\'' {
                    quote = None;
                } else {
                    cur.push(c);
                }
            }
            Some('"') => {
                if c == '"' {
                    quote = None;
                } else if c == '\\' {
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                } else {
                    cur.push(c);
                }
            }
            None => match c {
                '\'' | '"' => {
                    quote = Some(c);
                    in_word = true;
                }
                '\\' if !cfg!(windows) => {
                    in_word = true;
                    if let Some(next) = chars.next() {
                        cur.push(next);
                    }
                }
                c if c.is_ascii_whitespace() => {
                    if in_word {
                        words.push(std::mem::take(&mut cur));
                        in_word = false;
                    }
                }
                _ => {
                    cur.push(c);
                    in_word = true;
                }
            },
            Some(_) => unreachable!(),
        }
    }
    if in_word {
        words.push(cur);
    }
    words
}

/// Extracts the last `--target`/`-target` value from a `CFLAGS` string, if any.
fn extract_target_flag(cflags: &str) -> Option<String> {
    let words = split_cflags(cflags);
    let mut target = None;
    let mut iter = words.iter();
    while let Some(word) = iter.next() {
        if let Some(val) = word.strip_prefix("--target=").or_else(|| word.strip_prefix("-target=")) {
            if !val.is_empty() {
                target = Some(val.to_string());
            }
        } else if (word == "--target" || word == "-target")
            && let Some(val) = iter.next()
            && !val.is_empty()
        {
            target = Some(val.clone());
        }
    }
    target
}

fn on_path(program: &str) -> bool {
    let exe = format!("{program}{}", std::env::consts::EXE_SUFFIX);
    std::env::var_os("PATH").is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(&exe).is_file()))
}

/// When cross compiling: a GCC for the target on `PATH` (as distributions
/// name them), else clang, which needs `-target`.
fn cross_assembler(triple: &str) -> Option<(OsString, bool)> {
    if !is_cross(triple) {
        return None;
    }
    let arch = triple.split('-').next()?;
    let mut names = vec![format!("{triple}-gcc")];
    if triple.contains("windows") {
        names.push(format!("{arch}-w64-mingw32-gcc"));
    } else if triple.contains("linux") {
        names.extend([format!("{arch}-linux-gnu-gcc"), format!("{arch}-linux-musl-gcc")]);
    }
    if let Some(gcc) = names.into_iter().find(|name| on_path(name)) {
        return Some((gcc.into(), false));
    }
    on_path("clang").then(|| ("clang".into(), true))
}

/// The CGUs of the crate linked into one module (rustc's local ThinLTO,
/// `-C lto`), named after the first CGU in name order.
fn link_cgus(
    dcx: rustc_errors::DiagCtxtHandle<'_>,
    outputs: &rustc_session::config::OutputFilenames,
    modules: Vec<(String, ForgeModule)>,
) -> (String, ForgeModule) {
    let t0 = Instant::now();
    let mut parts = Vec::new();
    let mut opts = None;
    let mut dump_ir = false;
    let mut private = FxHashSet::default();
    let mut asm_syms: Vec<String> = Vec::new();
    let mut lto = &crate::lto::Role::None;
    let mut lto_private: Vec<String> = Vec::new();
    let mut asm_rust_target = None;
    let mut assembly_linker = None;
    let mut asm_objects = Vec::new();
    let mut stable_crate_id = 0u64;
    let mut debuginfo = 0u8;
    let mut target_cpu = String::new();
    let mut target_feature = String::new();
    for (name, mut m) in modules {
        // After the IR merge, imports of the same name are indistinguishable.
        // Keep each global assembly namespace separate, even at -O (#1316).
        if m.has_global_asm {
            let object = assemble_text(outputs, &format!("{name}.global"), &mut m).unwrap_or_else(|e| dcx.fatal(e));
            asm_objects.extend(object);
            m.asm.clear();
        }
        if stable_crate_id == 0 {
            stable_crate_id = m.stable_crate_id;
        }
        debuginfo = debuginfo.max(m.debuginfo);
        if target_cpu.is_empty() && !m.target_cpu.is_empty() {
            target_cpu = m.target_cpu;
        }
        if target_feature.is_empty() && !m.target_feature.is_empty() {
            target_feature = m.target_feature;
        }
        opts.get_or_insert(m.opts);
        asm_rust_target = asm_rust_target.or(m.asm_rust_target);
        assembly_linker = assembly_linker.or(m.assembly_linker);
        dump_ir |= m.dump_ir;
        private.extend(m.crate_private);
        asm_syms.extend(m.asm_syms);
        if !matches!(m.lto, crate::lto::Role::None) {
            lto = m.lto;
        }
        lto_private.extend(m.lto_private);
        parts.push((name, m.module, m.asm));
    }
    // The CGUs arrive in the order their codegen finished: merge them
    // in name order, so that the module (function numbering, hence
    // every tie the optimizer breaks by index) does not depend on
    // thread timing. Nor do the lists of names written next to the
    // module in the whole-program mode.
    parts.sort_by(|a, b| a.0.cmp(&b.0));
    lto_private.sort();
    asm_syms.sort();
    let asm: Vec<(String, String)> = parts.iter_mut().flat_map(|p| std::mem::take(&mut p.2)).collect();
    let (mut names, parts): (Vec<_>, Vec<_>) = parts.into_iter().map(|p| (p.0, p.1)).unzip();
    let mut module = crate::backend::ir::try_merge_modules(parts).unwrap_or_else(|err| dcx.fatal(err));
    // Each CGU brought its own copy of the constants it mentions.
    let mut opts = opts.expect("no modules");
    maybe_merge_consts(&mut module, opts.opt_level != crate::backend::OptLevel::O0);
    // Every CGU of the crate is in the module: what only they could
    // reference is local now (dead once inlined everywhere, and free to
    // change its calling convention).
    for (i, d) in module.decls.funcs.iter_mut().enumerate() {
        if d.linkage == crate::backend::ir::Linkage::Hidden
            && module.bodies.get(i).is_some_and(|b| b.is_some())
            && private.contains(&d.name)
            && asm_syms.binary_search(&d.name).is_err()
        {
            d.linkage = crate::backend::ir::Linkage::Local;
        }
    }
    opts.threads = 0;
    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("linked {} CGUs into one module in {:?}", names.len(), t0.elapsed()));
    }
    let mut fm = ForgeModule::new(module, opts);
    fm.dump_ir = dump_ir;
    asm_objects.sort();
    fm.asm_objects = asm_objects;
    fm.asm = asm;
    fm.asm_rust_target = asm_rust_target;
    fm.asm_syms = asm_syms;
    fm.assembly_linker = assembly_linker;
    fm.lto = lto;
    fm.lto_private = lto_private;
    fm.whole_crate = true;
    fm.stable_crate_id = stable_crate_id;
    fm.debuginfo = debuginfo;
    fm.target_cpu = target_cpu;
    fm.target_feature = target_feature;
    (names.swap_remove(0), fm)
}

/// Assembles the module's assembly text (`global_asm!` and the wrappers of
/// out-of-line `asm!` blocks, each wrapper once) with the system assembler
/// into an object next to the module's own. wasm32 assembly that only
/// defines tags is assembled here.
fn assemble_text(
    output_filenames: &rustc_session::config::OutputFilenames,
    name: &str,
    module: &mut ForgeModule,
) -> Result<Option<PathBuf>, String> {
    let asm = &module.asm;
    if asm.is_empty() {
        return Ok(None);
    }
    let mut text = String::new();
    let mut seen = FxHashSet::default();
    for (sym, t) in asm {
        if sym.is_empty() || seen.insert(sym) {
            text.push_str(t);
            text.push('\n');
        }
    }
    let triple = &module.opts.triple;
    // Role::Write excludes incremental builds, which restore the name `asm.o`.
    let generated = matches!(module.lto, crate::lto::Role::Write(_))
        && module.whole_crate && module.assembly_linker.is_none()
        && triple.starts_with("x86_64-") && triple.contains("-linux-")
        && module.asm_syms.is_empty() && asm.iter().all(|(sym, _)| sym.starts_with("__forge_asm_x86_"));
    let extension = if generated { crate::lto::GENERATED_ASM_EXT } else { "asm.o" };
    let object = output_filenames.temp_path_ext_for_cgu(extension, name);
    // Assembly that only defines tags (std's `__cpp_exception`) needs no
    // assembler, and the host's may not know wasm32 (Apple's clang, MSVC's).
    if triple.starts_with("wasm32-")
        && let Some(bytes) = crate::backend::assemble_wasm_tags(&text)
    {
        std::fs::write(&object, bytes).map_err(|e| format!("error writing assembly object file: {e}"))?;
        return Ok(Some(object));
    }
    let source = output_filenames.temp_path_ext_for_cgu("asm.s", name);
    let target = AssemblerTarget { rust: module.asm_rust_target.as_deref().unwrap_or(triple), llvm: triple };
    let assemble = |text: &str| -> Result<(), String> {
        write_assembly(target, &source, text).map_err(|e| format!("error writing assembly file: {e}"))?;
        // Both errors start like a failure of Forge's own code generation, so
        // `forge` gives the crate to LLVM, whose integrated assembler takes
        // what the system one may not (#258).
        let out = run_assembler(target, &source, &object)
            .map_err(|e| format!("forge failed to compile {name}: cannot run the system assembler: {e}"))?;
        if !out.status.success() {
            return Err(format!(
                "forge failed to compile {name}: the system assembler failed on its assembly ({}):\n{}",
                source.display(),
                String::from_utf8_lossy(&out.stderr)
            ));
        }
        Ok(())
    };
    assemble(&text)?;
    if module.has_global_asm {
        let bytes = std::fs::read(&object).map_err(|e| format!("cannot read {}: {e}", object.display()))?;
        let aliases = crate::asm::bind_local_labels(&mut module.module.decls, name, &bytes)
            .map_err(|e| format!("cannot read assembly symbols for {name}: {e}"))?;
        if !aliases.is_empty() {
            text.push_str(&aliases);
            assemble(&text)?;
        }
    }
    let _ = std::fs::remove_file(&source);
    Ok(Some(object))
}

/// rustc publishes the regular object for --emit=obj. Put the assembly in
/// that object before it is copied to its final name. The whole-program
/// cache holds just the ordinary object, for both link and object builds.
fn finish_assembly(
    output: &rustc_session::config::OutputFilenames,
    name: &str,
    object: &std::path::Path,
    mut assembly: Vec<PathBuf>,
    linker: Option<&mut Command>,
    triple: &str,
    save_temps: bool,
) -> Result<Option<PathBuf>, String> {
    if assembly.is_empty() {
        return Ok(None);
    }
    let Some(cmd) = linker else {
        // CompiledModule has room for one assembly file. Publish the rest
        // alongside the other assembly-only modules in join_codegen.
        let first = assembly.pop();
        if !assembly.is_empty() {
            MERGED.lock().unwrap().extra_asm.extend(assembly);
        }
        return Ok(first);
    };
    let joined = output.temp_path_ext_for_cgu("joined.o", name);
    if triple.contains("-apple-") {
        // A private external may be referenced by a different CGU or by
        // the eventual C linker. ld -r localizes it unless asked to keep it.
        cmd.args(["-nostdlib", "-Wl,-r,-keep_private_externs"]);
    } else if triple == "x86_64-pc-windows-gnu" {
        cmd.args(["-nostdlib", "-r"]);
    } else {
        cmd.args(["-flavor", "gnu", "-r"]);
    }
    let inputs: Vec<_> = std::iter::once(object).chain(assembly.iter().map(PathBuf::as_path)).collect();
    let out = run_object_tool(cmd, &inputs, &joined)
        .map_err(|e| format!("cannot run {} to combine the objects for {name}: {e}", cmd.get_program().to_string_lossy()))?;
    if !out.status.success() {
        return Err(format!("cannot combine the objects for {name}: {}", String::from_utf8_lossy(&out.stderr)));
    }
    // `ld -r` / `rust-lld -flavor gnu -r` keeps SHT_LLVM_ADDRSIG sections with
    // `sh_link = 0` and stale symbol indices, triggering noisy `lld --icf=safe`
    // warnings on final link. Neutralize them in the joined ELF object.
    if !triple.contains("-apple-") && !triple.contains("-windows-")
        && let Ok(mut joined_bytes) = std::fs::read(&joined)
    {
        forge::neutralize_unlinked_elf_addrsig(&mut joined_bytes);
        let _ = std::fs::write(&joined, &joined_bytes);
    }
    std::fs::rename(&joined, object).map_err(|e| format!("cannot publish the combined object for {name}: {e}"))?;
    if !save_temps {
        for asm in assembly {
            let _ = std::fs::remove_file(asm);
        }
    }
    Ok(None)
}

/// The CGUs of an optimized crate that stay separate (`lto = "off"`) each
/// copy the bodies they share, which makes a large unwinding program much
/// larger for hardly any speed. Only where this is measured: AArch64 macOS.
fn inline_policy(module: &ForgeModule) -> crate::backend::InlinePolicy {
    if matches!(module.opts.inline_policy, crate::backend::InlinePolicy::Size | crate::backend::InlinePolicy::MinSize) {
        return module.opts.inline_policy;
    }
    let decls = &module.module.decls;
    let triple = &module.opts.triple;
    let measured = (triple.starts_with("arm64") || triple.starts_with("aarch64")) && triple.contains("-apple-macosx");
    if measured
        && !module.whole_crate
        && !decls.whole_program
        && decls.unwind
        && matches!(module.opts.opt_level, crate::backend::OptLevel::O3)
    {
        crate::backend::InlinePolicy::ShareCallees
    } else {
        crate::backend::InlinePolicy::Default
    }
}

/// `--emit=llvm-ir`: Forge has no LLVM IR, so the file rustc expects for a
/// regular codegen unit holds the unit's Forge IR as lowered from MIR. rustc
/// copies the file of a single unit to the crate's `.ll` output and fails
/// when it is missing.
fn emit_ir_text(
    output_filenames: &rustc_session::config::OutputFilenames,
    module: &ForgeModule,
    kind: ModuleKind,
    name: &str,
) -> Result<Option<PathBuf>, String> {
    if kind != ModuleKind::Regular || !output_filenames.outputs.contains_key(&OutputType::LlvmAssembly) {
        return Ok(None);
    }
    let path = output_filenames.temp_path_for_cgu(OutputType::LlvmAssembly, name);
    let text = ir_text(name, &module.module);
    std::fs::write(&path, text).map_err(|e| format!("error writing {}: {e}", path.display()))?;
    Ok(Some(path))
}

/// The text of an `--emit=llvm-ir` file.
fn ir_text(name: &str, module: &crate::backend::ir::Module) -> String {
    format!("; Forge IR of codegen unit {name} (rustc_codegen_forge emits no LLVM IR)\n{module}")
}

#[cfg(feature = "backend")]
fn compile_module_hooked_to<W: std::io::Write>(
    module: crate::backend::ir::Module,
    opts: &crate::backend::CompileOptions,
    after_inline: Option<&mut dyn FnMut(&crate::backend::ir::Module)>,
    writer: &mut W,
) -> Result<forge::CompileStats, forge::Error> {
    forge::compile_module_hooked_to(module, opts, after_inline, writer)
}

#[cfg(not(feature = "backend"))]
fn compile_module_hooked_to<W: std::io::Write>(
    _module: crate::backend::ir::Module,
    _opts: &crate::backend::CompileOptions,
    _after_inline: Option<&mut dyn FnMut(&crate::backend::ir::Module)>,
    _writer: &mut W,
) -> Result<(), String> {
    Ok(())
}

/// Streams object bytes directly into rustc's `.o` and optionally tees into a cache file + BLAKE3.
struct ObjectStreamWriter<'a> {
    primary_path: &'a std::path::Path,
    primary: Option<std::fs::File>,
    primary_created: bool,
    primary_err: Option<std::io::Error>,
    bytes_written: usize,
    cache_target: Option<(&'a std::path::Path, &'a std::path::Path)>,
    cache_stream: Option<WholeProgramCacheStream>,
    cache_failed: bool,
}

struct WholeProgramCacheStream {
    tmp: PathBuf,
    writer: Option<std::fs::File>,
    hasher: blake3::Hasher,
    committed: bool,
}

impl Drop for WholeProgramCacheStream {
    fn drop(&mut self) {
        self.writer.take();
        if !self.committed { let _ = std::fs::remove_file(&self.tmp); }
    }
}

impl<'a> ObjectStreamWriter<'a> {
    fn new(primary_path: &'a std::path::Path, cache_target: Option<(&'a std::path::Path, &'a std::path::Path)>) -> Self {
        Self { primary_path, primary: None, primary_created: false, primary_err: None, bytes_written: 0, cache_target, cache_stream: None, cache_failed: false }
    }

    fn ensure_open(&mut self) -> bool {
        if self.primary.is_none() {
            match std::fs::File::create(self.primary_path) {
                Ok(file) => { self.primary_created = true; self.primary = Some(file); }
                Err(e) => { self.primary_err = Some(e); return false; }
            }
        }
        if self.cache_stream.is_none() && !self.cache_failed && let Some((object, _)) = self.cache_target {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let tmp = object.with_extension(format!("stmp{}-{}", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
            let opened = object.parent().map(std::fs::create_dir_all).transpose().ok().flatten()
                .and_then(|()| std::fs::File::create_new(&tmp).ok());
            if let Some(file) = opened {
                self.cache_stream = Some(WholeProgramCacheStream { tmp, writer: Some(file), hasher: blake3::Hasher::new(), committed: false });
            } else {
                self.cache_failed = true;
            }
        }
        true
    }

    fn abort(mut self) -> Option<std::io::Error> {
        self.primary.take();
        if self.primary_created { let _ = std::fs::remove_file(self.primary_path); }
        self.cache_stream.take();
        self.primary_err.take()
    }

    fn finish(mut self, drop_payload: Option<&[u8]>) -> Result<usize, std::io::Error> {
        use std::io::Write as _;
        if let Some(e) = self.primary_err.take() { self.abort(); return Err(e); }
        if !self.ensure_open() { return Err(self.abort().expect("ensure_open records primary_err")); }
        if let Some(mut primary) = self.primary.take() && let Err(e) = primary.flush() {
            drop(primary);
            let _ = std::fs::remove_file(self.primary_path);
            self.cache_stream.take();
            return Err(e);
        }
        if !self.cache_failed && let (Some((object, hint)), Some(mut stream)) = (self.cache_target, self.cache_stream.take()) {
            let drop_ok = drop_payload.is_none_or(|p| crate::lto::cache_put_linked_drop(&crate::lto::cache_linked_drop_path(object), p));
            if drop_ok
                && let Some(mut writer) = stream.writer.take()
                && writer.write_all(stream.hasher.finalize().as_bytes()).is_ok()
                && writer.flush().is_ok()
            {
                drop(writer);
                if std::fs::rename(&stream.tmp, object).is_ok() {
                    stream.committed = true;
                    crate::lto::cache_note(object, hint);
                }
            }
        }
        Ok(self.bytes_written)
    }
}

impl std::io::Write for ObjectStreamWriter<'_> {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> { self.write_all(buf)?; Ok(buf.len()) }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        if self.primary_err.is_some() || !self.ensure_open() {
            return Err(std::io::Error::other("primary object write failed"));
        }
        if let Err(e) = self.primary.as_mut().unwrap().write_all(buf) {
            self.primary_err = Some(e);
            return Err(std::io::Error::other("primary object write failed"));
        }
        self.bytes_written += buf.len();
        if !self.cache_failed && let Some(stream) = &mut self.cache_stream {
            stream.hasher.update(buf);
            if stream.writer.as_mut().is_none_or(|w| w.write_all(buf).is_err()) {
                self.cache_failed = true;
                self.cache_stream = None;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(primary) = &mut self.primary && let Err(e) = primary.flush() {
            if self.primary_err.is_none() { self.primary_err = Some(e); }
            return Err(std::io::Error::other("primary object flush failed"));
        }
        Ok(())
    }
}

fn emit_module(
    output_filenames: &rustc_session::config::OutputFilenames,
    save_temps: bool,
    prof: &SelfProfilerRef,
    module: ForgeModule,
    kind: ModuleKind,
    name: String,
) -> Result<CompiledModule, String> {
    let mut module = module;
    let ir_file = emit_ir_text(output_filenames, &module, kind, &name)?;
    let is_dylib = matches!(module.lto, crate::lto::Role::Link { is_dylib: true, .. });
    let mut asm_objects = std::mem::take(&mut module.asm_objects);
    asm_objects.extend(assemble_text(output_filenames, &name, &mut module)?);
    let mut cache = whole_program_cache(&module, &name);
    // `FORGE_CGU_CACHE=verify` never takes a stored whole-program object as
    // the output: it compiles the module, with the function cache and
    // without any, and compares both with what was stored.
    let verify = cgu_cache_mode() == CguCacheMode::Verify;
    if !verify && let Some((object, hint)) = &cache {
        let tmp_file = output_filenames.temp_path_for_cgu(OutputType::Object, &name);
        let drop_path = is_dylib.then(|| crate::lto::linked_drop_path(&tmp_file));
        let cache_drop = is_dylib.then(|| crate::lto::cache_linked_drop_path(object));
        let cached_drop = match &cache_drop {
            Some(path) => crate::lto::cache_get_linked_drop(path),
            None => Some(Vec::new()),
        };
        if let Some(drop_payload) = cached_drop
            && let Some(len) = crate::lto::cache_get(object, &tmp_file)
        {
            // Its age is what `forge store gc` goes by.
            let now = std::time::SystemTime::now();
            let _ = std::fs::File::options().write(true).open(object).and_then(|f| f.set_modified(now));
            if let Some(path) = &cache_drop {
                let _ = std::fs::File::options().write(true).open(path).and_then(|f| f.set_modified(now));
            }
            crate::lto::cache_note(object, hint);
            if let Some(path) = &drop_path {
                crate::lto::write_linked_drop_bytes(path, &drop_payload)?;
            }
            if let crate::lto::Role::Link { paths, helpers, .. } = module.lto {
                remember_merged(paths, helpers);
            }
            let asm_object = finish_assembly(output_filenames, &name, &tmp_file, asm_objects, module.assembly_linker.as_deref_mut(), &module.opts.triple, save_temps)?;
            if forge_ir::time::enabled() {
                forge_ir::time::print(format_args!("cgu {name}: whole program from the store, {len} bytes"));
            }
            return Ok(make_compiled_module(name, kind, Some(tmp_file), asm_object, ir_file));
        }
        // A failed copy can leave a partial or read-only output behind.
        let _ = std::fs::remove_file(&tmp_file);
        if let Some(path) = &drop_path {
            let _ = std::fs::remove_file(path);
        }
    }
    whole_program(&mut module, &name, &mut cache)?;
    module.opts.inline_policy = inline_policy(&module);
    let t0 = Instant::now();
    if module.dump_ir {
        eprintln!("; ===== module {name} =====\n{}", module.module);
    }
    let n_funcs = module.module.defined_funcs().count();
    let is_whole_program = module.module.decls.whole_program;
    let dropped_linked = std::mem::take(&mut module.dropped_linked_symbols);
    let drop_payload = (is_whole_program && is_dylib).then(|| crate::lto::encode_linked_drop(&dropped_linked));
    // A library's module for the whole-program mode: what the optimizer
    // made of it before the late pipeline.
    let stub = crate::lto::stub().filter(|_| module.whole_crate && !module.dump_ir && module.assembly_linker.is_none());
    let hooked = module.whole_crate && matches!(module.lto, crate::lto::Role::Write(_)) && !lto_raw(&module);
    let mut library = match module.lto {
        crate::lto::Role::Write(path) if hooked && !module.dump_ir => {
            crate::lto::library::Entry::for_module(
                &module.module, &module.opts, &name, stub.as_deref(), &module.lto_private, &module.asm_syms,
            ).map(|entry| (entry, path))
        }
        _ => None,
    };
    // A non-LTO wasm link has no whole-program cache entry. Reuse its
    // regular object when lowering and all codegen options match. The
    // assembler and linker still see the current build's other inputs.
    let mut wasm_object = if module.whole_crate && !module.dump_ir
        && matches!(module.lto, crate::lto::Role::None)
        && module.opts.triple.starts_with("wasm32-")
        && !matches!(module.opts.opt_level, crate::backend::OptLevel::O0)
    {
        crate::lto::library::Entry::for_module(
            &module.module, &module.opts, &name, None, &module.lto_private, &module.asm_syms,
        ).map(crate::lto::library::Entry::into_object)
    } else {
        None
    };
    let want_digest = library.is_some();
    let written_digest: std::cell::Cell<Option<[u8; 32]>> = std::cell::Cell::new(None);
    let write_lto = |m: &crate::backend::ir::Module| {
        let crate::lto::Role::Write(path) = module.lto else { return Err("missing library module path".into()) };
        let t = Instant::now();
        let target = stub.as_ref().map(|_| module.opts.triple.as_str());
        let (id, digest) = crate::lto::write_as_with_digest(
            path,
            m,
            &module.lto_private,
            &module.asm_syms,
            level_number(module.opts.opt_level),
            opt_size_of(module.opts.inline_policy),
            target,
            want_digest,
        )?;
        written_digest.set(digest);
        if forge_ir::time::enabled() {
            forge_ir::time::print(format_args!("{name}: wrote LTO module {} in {:?}", path.display(), t.elapsed()));
        }
        Ok::<_, String>(id)
    };
    let tmp_file = output_filenames.temp_path_for_cgu(OutputType::Object, &name);
    let mut obj_written = false;
    let (bytes, bytes_len) = if let Some((bytes, reuse)) = library.as_ref().and_then(|(entry, path)| entry.restore(path)) {
        library = None;
        if forge_ir::time::enabled() {
            forge_ir::time::print(format_args!("{name}: reused optimized library IR ({} record)", reuse.name()));
        }
        crate::unit_report::library_reused(&name, reuse.name());
        let len = bytes.len();
        (Some(bytes), len)
    } else if let Some(bytes) = wasm_object.as_ref().and_then(|entry| entry.read()).filter(|b| crate::lto::complete_object(b)) {
        wasm_object = None;
        if forge_ir::time::enabled() {
            forge_ir::time::print(format_args!("{name}: reused wasm object"));
        }
        let len = bytes.len();
        (Some(bytes), len)
    } else if let (true, Some(marker)) = (hooked, stub.as_deref()) {
        let mut write_stub = |m: &crate::backend::ir::Module| write_lto(m).map(|id| format!("{marker}_{id}"));
        let bytes = prof.generic_activity_with_arg("forge compile module", &*name)
            .run(|| crate::backend::compile_module_deferred_with_marker(module.module, &module.opts, &mut write_stub))
            .map_err(|e| format!("forge failed to compile {name}: {e}"))?;
        let len = bytes.len();
        (Some(bytes), len)
    } else {
        let mut written = Ok(());
        let mut hook = |m: &crate::backend::ir::Module| written = write_lto(m).map(drop);
        let hook: Option<&mut dyn FnMut(&crate::backend::ir::Module)> = if hooked { Some(&mut hook) } else { None };
        let whole_program_body_cache = cache.as_ref().filter(|_| is_whole_program).and_then(|(object, _)| {
            let mut key = crate::lto::Key::new();
            key.field(std::env::var_os("__FORGE_LTO_CACHE_ID")?.as_encoded_bytes());
            key.field(module.opts.triple.as_bytes());
            key.field(name.as_bytes());
            Some(object.with_file_name(format!("{}.bodies", key.hex())))
        });
        let cgu_body_cache = (cgu_cache_mode() != CguCacheMode::Off
            && !is_whole_program
            && kind == ModuleKind::Regular
            && !module.dump_ir
            && !matches!(module.opts.opt_level, crate::backend::OptLevel::O0)
            && matches!(module.opts.pgo, crate::backend::PgoMode::Off))
            .then(|| cgu_body_cache_path(&module, &name))
            .flatten();
        let cgu_cache_active = cgu_body_cache.is_some();
        let (body_cache, body_cache_opts) = if let Some(path) = whole_program_body_cache {
            (Some(path), forge_ir::body_cache::BodyCacheOptions::default())
        } else if let Some(path) = cgu_body_cache {
            (Some(path), CGU_BODY_CACHE_OPTS)
        } else {
            (None, forge_ir::body_cache::BodyCacheOptions::default())
        };
        // What `verify` checks, and purges when the fresh compile differs:
        // the function snapshots and the stored whole-program object.
        let verify_cache_path = verify.then(|| body_cache.clone()).flatten();
        let verify_object = cache.as_ref().filter(|_| verify && is_whole_program).map(|(object, _)| object.clone());
        // (Read once the merge has settled the generation being compiled.)
        let stored = verify_object.as_deref().and_then(|object| {
            let linked_drop = is_dylib.then(|| crate::lto::cache_get_linked_drop(&crate::lto::cache_linked_drop_path(object))).flatten();
            Some((crate::lto::cache_read(object)?, linked_drop))
        });
        let verify_module = (verify_cache_path.is_some() || verify_object.is_some()).then(|| module.module.clone());
        let need_bytes_in_memory = verify_module.is_some() || library.is_some() || wasm_object.is_some();
        if !need_bytes_in_memory {
            let cache_target = if is_whole_program {
                cache.as_ref().map(|(object, hint)| (object.as_path(), hint.as_path()))
            } else {
                None
            };
            let mut stream = ObjectStreamWriter::new(&tmp_file, cache_target);
            let (compile_res, cache_stats) = prof.generic_activity_with_arg("forge compile module", &*name)
                .run(|| forge_ir::body_cache::with_body_cache_opts(body_cache, body_cache_opts, || {
                    use std::io::Write as _;
                    // Buffer at the outer boundary so primary file writes,
                    // whole-program cache writes, and BLAKE3 hashing all run
                    // on 256 KiB chunks instead of tiny relocation writes.
                    let mut buffered = std::io::BufWriter::with_capacity(256 * 1024, &mut stream);
                    let res = compile_module_hooked_to(module.module, &module.opts, hook, &mut buffered);
                    if res.is_ok() {
                        let _ = buffered.flush();
                    }
                    res
                }));
            if let Err(err) = compile_res {
                if let Some(io_err) = stream.abort() {
                    return Err(format!("error writing object file: {io_err}"));
                }
                return Err(format!("forge failed to compile {name}: {err}"));
            }
            let len = stream
                .finish(drop_payload.as_deref())
                .map_err(|e| format!("error writing object file: {e}"))?;
            obj_written = true;
            print_body_cache_stats(&name, cgu_cache_active, cache_stats);
            written?;
            (None, len)
        } else {
            let mut write_err: Option<std::io::Error> = None;
            let overlap_write = verify_module.is_none();
            let store_object = |bytes: &[u8]| {
                if let (Some((object, hint)), true) = (&cache, is_whole_program) {
                    if let Some(payload) = drop_payload.as_deref() {
                        let cache_drop = crate::lto::cache_linked_drop_path(object);
                        if crate::lto::cache_put_linked_drop(&cache_drop, payload) {
                            crate::lto::cache_put(object, hint, bytes);
                        }
                    } else {
                        crate::lto::cache_put(object, hint, bytes);
                    }
                }
            };
            let (compile_res, cache_stats) = prof.generic_activity_with_arg("forge compile module", &*name)
                .run(|| forge_ir::body_cache::with_body_cache_opts(body_cache, body_cache_opts, || {
                    let res = crate::backend::compile_module_hooked(module.module, &module.opts, hook);
                    if let Ok((bytes, _)) = &res {
                        // Under `verify`, the object is stored once it
                        // matches a fresh compile, below.
                        if verify_module.is_none() {
                            store_object(bytes);
                        }
                        // Overlap writing the object file to disk with any
                        // background FunctionCache publish threads.
                        if overlap_write {
                            match std::fs::write(&tmp_file, bytes) {
                                Ok(()) => obj_written = true,
                                Err(e) => write_err = Some(e),
                            }
                        }
                    }
                    res
                }));
            let (bytes, _) = compile_res.map_err(|e| format!("forge failed to compile {name}: {e}"))?;
            if let Some(fresh_module) = verify_module {
                let (fresh_bytes, _) = forge_ir::body_cache::with_body_cache(None, || {
                    crate::backend::compile_module_hooked(fresh_module, &module.opts, None)
                })
                .map_err(|e| format!("forge failed to compile {name} (verify fresh): {e}"))?;
                let stored_differs = stored.as_ref().is_some_and(|(object, linked_drop)| {
                    *object != fresh_bytes || linked_drop.as_ref().is_some_and(|d| Some(d) != drop_payload.as_ref())
                });
                if bytes != fresh_bytes || stored_differs {
                    let purged = purge_verified_caches(verify_cache_path.as_deref(), verify_object.as_deref());
                    let stored = stored.as_ref().map_or(String::new(), |(object, _)| format!(", stored {} bytes", object.len()));
                    return Err(format!(
                        "FORGE_CGU_CACHE=verify mismatch for {name}: cached {} bytes vs fresh {} bytes{stored} (purged cache files: {})",
                        bytes.len(),
                        fresh_bytes.len(),
                        purged.join(", "),
                    ));
                }
                store_object(&bytes);
            }
            print_body_cache_stats(&name, cgu_cache_active, cache_stats);
            if let Some(e) = write_err {
                return Err(format!("error writing object file: {e}"));
            }
            written?;
            let len = bytes.len();
            (Some(bytes), len)
        }
    };
    if let Some((entry, path)) = library {
        let bytes = bytes.as_deref().expect("library publish keeps object bytes");
        // A unit the store will not keep never puts its sidecar in the
        // store's blobs: keep both outputs in one local record instead.
        if crate::lto::library::local_records() {
            entry.publish_local(path, bytes);
        } else if let Some(digest) = written_digest.get() {
            entry.publish_with_digest(&digest, bytes);
        } else {
            entry.publish(path, bytes);
        }
    }
    if let Some(entry) = wasm_object {
        let bytes = bytes.as_deref().expect("wasm cache publish keeps object bytes");
        entry.write(&[], bytes);
    }
    if !obj_written {
        let bytes = bytes.as_deref().expect("unwritten object keeps bytes");
        std::fs::write(&tmp_file, bytes).map_err(|e| format!("error writing object file: {e}"))?;
    }
    let drop_path = crate::lto::linked_drop_path(&tmp_file);
    if let Some(payload) = drop_payload.as_deref() {
        crate::lto::write_linked_drop_bytes(&drop_path, payload)?;
    } else {
        let _ = std::fs::remove_file(&drop_path);
    }
    let asm_object = finish_assembly(output_filenames, &name, &tmp_file, asm_objects, module.assembly_linker.as_deref_mut(), &module.opts.triple, save_temps)?;
    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("cgu {name}: {n_funcs} fns, {bytes_len} bytes, backend {:?}", t0.elapsed()));
    }
    Ok(make_compiled_module(name, kind, Some(tmp_file), asm_object, ir_file))
}

#[derive(Copy, Clone)]
pub(crate) struct ForgeDriver;

impl ExtraBackendMethods for ForgeDriver {
    type Module = ForgeModule;

    fn codegen_allocator<'tcx>(&self, tcx: TyCtxt<'tcx>, _module_name: &str, methods: &[AllocatorMethod]) -> ForgeModule {
        let mut mcx = ModuleCx::new(tcx);
        crate::shims::codegen_allocator(&mut mcx, methods);
        ForgeModule::for_tcx(tcx, mcx.module, compile_options(tcx))
    }

    #[cfg(forge_rustc_1_100)]
    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
        _bitcode_needed: bool,
    ) -> (ModuleCodegen<ForgeModule>, u64) {
        compile_codegen_unit_impl(tcx, cgu_name)
    }

    #[cfg(not(forge_rustc_1_100))]
    fn compile_codegen_unit(
        &self,
        tcx: TyCtxt<'_>,
        cgu_name: Symbol,
    ) -> (ModuleCodegen<ForgeModule>, u64) {
        compile_codegen_unit_impl(tcx, cgu_name)
    }
}

fn lower_cgu_with_task(tcx: TyCtxt<'_>, cgu_name: Symbol) -> (ModuleCodegen<ForgeModule>, u64) {
    let start_time = Instant::now();
    let dep_node = tcx.codegen_unit(cgu_name).codegen_dep_node(tcx);
    let (module, _) = tcx.dep_graph.with_task(
        dep_node,
        tcx,
        || {
            let ahead = LOWERED.lock().unwrap().as_mut().and_then(|l| l.remove(&cgu_name));
            let m = ahead.unwrap_or_else(|| codegen_cgu(tcx, cgu_name));
            ModuleCodegen::new_regular(cgu_name.as_str().to_owned(), m)
        },
        Some(rustc_middle::dep_graph::hash_result),
    );
    let elapsed = start_time.elapsed();
    if forge_ir::time::enabled() {
        forge_ir::time::print(format_args!("cgu {cgu_name}: MIR->IR {elapsed:?}"));
    }
    (module, elapsed.as_nanos() as u64)
}

fn batch_size_for(threads: usize) -> usize { threads.saturating_mul(2) }

fn compile_codegen_unit_impl(tcx: TyCtxt<'_>, cgu_name: Symbol) -> (ModuleCodegen<ForgeModule>, u64) {
    use rustc_data_structures::sync::{IntoDynSyncSend, par_map};
    // If `lower_ahead` already lowered all CGUs upfront, just wrap in `with_task` as usual.
    if LOWERED.lock().unwrap().is_some() {
        return lower_cgu_with_task(tcx, cgu_name);
    }
    let threads = frontend_threads(tcx);
    if threads <= 1 {
        return lower_cgu_with_task(tcx, cgu_name);
    }
    let batch = {
        let mut state = BATCH_LOWER.lock().unwrap();
        if let Some(ready) = state.ready.remove(&cgu_name) {
            return ready;
        }
        if !state.initialized {
            state.initialized = true;
            let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
            if cgus.len() > threads {
                let ordered = interleaved_cgu_order(cgus);
                let mut non_green = ordered.into_iter().filter(|cgu| {
                    !tcx.dep_graph.is_fully_enabled()
                        || !tcx.dep_graph.is_green(&cgu.codegen_dep_node(tcx))
                });
                for cgu in non_green.by_ref().take(threads) {
                    state.first_batch.insert(cgu.name());
                }
                for cgu in non_green {
                    state.remaining.push_back((cgu.name(), cgu.size_estimate()));
                }
            }
        }
        if state.first_batch.remove(&cgu_name) || !state.first_batch.is_empty() {
            // Either part of rustc's own `compile_first_CGU_batch`, or a
            // fallback if rustc's request order ever differed.
            if let Some(pos) = state.remaining.iter().position(|&(n, _)| n == cgu_name) {
                state.remaining.remove(pos);
            }
            None
        } else {
            let target = batch_size_for(threads);
            let mut batch: Vec<(Symbol, usize)> = Vec::new();
            if let Some(pos) = state.remaining.iter().position(|&(n, _)| n == cgu_name) {
                batch.push(state.remaining.remove(pos).unwrap());
            } else {
                batch.push((cgu_name, 0));
            }
            while batch.len() < target {
                let Some(next) = state.remaining.pop_front() else {
                    break;
                };
                batch.push(next);
            }
            (batch.len() > 1).then_some(batch)
        }
    };

    let Some(mut batch) = batch else {
        return lower_cgu_with_task(tcx, cgu_name);
    };

    let t0 = Instant::now();
    // Largest first inside the batch for balanced parallel lowering.
    batch.sort_by_key(|&(_, size)| std::cmp::Reverse(size));
    let names: Vec<Symbol> = batch.into_iter().map(|(name, _)| name).collect();
    let count = names.len();
    type LoweredCgu = (ModuleCodegen<ForgeModule>, u64);
    let lowered: Vec<(Symbol, IntoDynSyncSend<LoweredCgu>)> =
        par_map(names, |name| (name, IntoDynSyncSend(lower_cgu_with_task(tcx, name))));
    if crate::env_flag("FORGE_TIME") {
        eprintln!("[forge] lowered batch of {count} CGUs in {:?}", t0.elapsed());
    }
    let mut requested = None;
    let mut state = BATCH_LOWER.lock().unwrap();
    for (name, res) in lowered {
        if name == cgu_name {
            requested = Some(res.0);
        } else {
            state.ready.insert(name, res.0);
        }
    }
    requested.expect("requested CGU missing from lowered batch")
}

fn run_thin_lto_impl(
    cgcx: &CodegenContext,
    prof: &SelfProfilerRef,
    dcx: rustc_errors::DiagCtxtHandle<'_>,
    modules: Vec<ThinLtoInput<ForgeDriver>>,
) -> (Vec<ThinModule<ForgeDriver>>, Vec<WorkProduct>) {
    let _timer = prof.generic_activity("forge_link_cgus");
    let inputs = modules.into_iter().map(|input| {
        let ThinLtoInput::Red { name, buffer: SerializedModule::Local(buf) } = input else {
            dcx.fatal("rustc_codegen_forge: cached LTO modules are not supported");
        };
        (name, buf.0.into_inner().unwrap().expect("module taken twice"))
    }).collect();
    let (name, fm) = link_cgus(dcx, &cgcx.output_filenames, inputs);
    let merged = ForgeBuffer(std::sync::Mutex::new(Some(fm)));
    let name = std::ffi::CString::new(name).unwrap();
    let shared = Arc::new(ThinShared { data: (), modules: vec![SerializedModule::Local(merged)], module_names: vec![name] });
    (vec![ThinModule { shared, idx: 0 }], vec![])
}

impl WriteBackendMethods for ForgeDriver {
    type Module = ForgeModule;
    type ModuleBuffer = ForgeBuffer;
    type TargetMachine = ();
    type ThinData = ();

    #[cfg(forge_rustc_1_102)]
    fn target_machine_factory(&self, _sess: &Session) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    #[cfg(all(forge_rustc_1_100, not(forge_rustc_1_102)))]
    fn target_machine_factory(&self, _sess: &Session, _opt_level: OptLevel) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    #[cfg(not(forge_rustc_1_100))]
    fn target_machine_factory(&self, _sess: &Session, _opt_level: OptLevel, _target_features: &[String]) -> TargetMachineFactoryFn<Self> {
        Arc::new(|_, _| ())
    }

    /// `-C lto=fat` (cargo's `lto = true`): every CGU of the crate, and its
    /// allocator shim, in one module, which the whole-program step (see
    /// `crate::lto`) links with its dependencies' Forge IR. What has none
    /// is linked from its rlib (`crate::lto::relink_upstream_objects`).
    fn optimize_and_codegen_fat_lto(
        sess: &Session,
        cgcx: &CodegenContext,
        shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<FatLtoInput<Self>>,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        let dcx = dcx.handle();
        let _timer = sess.prof.generic_activity("forge_link_cgus");
        let inputs = modules.into_iter().map(|input| match input {
            FatLtoInput::InMemory(m) => (m.name, m.module_llvm),
            FatLtoInput::Serialized { .. } => dcx.fatal("rustc_codegen_forge: cached LTO modules are not supported"),
        }).collect();
        let (name, module) = link_cgus(dcx, &cgcx.output_filenames, inputs);
        emit_module(&cgcx.output_filenames, cgcx.save_temps, &sess.prof, module, ModuleKind::Regular, name)
            .unwrap_or_else(|err| dcx.fatal(err))
    }

    #[cfg(forge_rustc_1_102)]
    fn run_thin_lto(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        _incr_comp_session: Option<&BorrowedIncrCompSession>,
        dcx: rustc_errors::DiagCtxtHandle<'_>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        run_thin_lto_impl(cgcx, prof, dcx, modules)
    }

    #[cfg(not(forge_rustc_1_102))]
    fn run_thin_lto(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        dcx: rustc_errors::DiagCtxtHandle<'_>,
        _exported_symbols_for_lto: &[String],
        _each_linked_rlib_for_lto: &[PathBuf],
        modules: Vec<ThinLtoInput<Self>>,
    ) -> (Vec<ThinModule<Self>>, Vec<WorkProduct>) {
        run_thin_lto_impl(cgcx, prof, dcx, modules)
    }

    fn optimize(
        _cgcx: &CodegenContext,
        _prof: &SelfProfilerRef,
        _shared_emitter: &SharedEmitter,
        _module: &mut ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) {
    }

    fn optimize_and_codegen_thin(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        _tm_factory: TargetMachineFactoryFn<Self>,
        thin: ThinModule<Self>,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        let SerializedModule::Local(buf) = &thin.shared.modules[thin.idx] else { unreachable!() };
        let module = buf.0.lock().unwrap().take().expect("module taken twice");
        emit_module(&cgcx.output_filenames, cgcx.save_temps, prof, module, ModuleKind::Regular, thin.name().to_owned())
            .unwrap_or_else(|err| dcx.handle().fatal(err))
    }

    fn codegen(
        cgcx: &CodegenContext,
        prof: &SelfProfilerRef,
        shared_emitter: &SharedEmitter,
        module: ModuleCodegen<Self::Module>,
        _config: &ModuleConfig,
    ) -> CompiledModule {
        let dcx = DiagCtxt::new(Box::new(shared_emitter.clone()));
        emit_module(&cgcx.output_filenames, cgcx.save_temps, prof, module.module_llvm, module.kind, module.name)
            .unwrap_or_else(|err| dcx.handle().fatal(err))
    }

    fn serialize_module(module: Self::Module, _is_thin: bool) -> Self::ModuleBuffer {
        ForgeBuffer(std::sync::Mutex::new(Some(module)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{ScratchDir, forge_rustc, plugin, run_ok, run_stdout, rustc};

    fn env_lookup<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
        move |name: &str| set.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v))
    }

    #[test]
    fn build_script_cache_mode_interleave_and_fast_o0() {
        use crate::CrateType::{Executable, ProcMacro, Rlib};
        use crate::backend::OptLevel;
        let cargo = |v: &str| v == "CARGO_PKG_NAME";
        let cargo_bin = |v: &str| matches!(v, "CARGO_PKG_NAME" | "CARGO_BIN_NAME");
        let none = |_: &str| false;
        assert!(runs_during_build(&[ProcMacro], "mac", false, cargo) && runs_during_build(&[ProcMacro], "mac", false, none));
        assert!(runs_during_build(&[Executable], "build_script_build", false, cargo));
        for (ts, name, test, env) in [
            (&[Executable][..], "app", false, cargo_bin as fn(&str) -> bool),
            (&[Executable], "build_script_build", false, cargo_bin),
            (&[Executable], "build_script_build", true, cargo),
            (&[Executable], "build_script_build", false, none),
            (&[Rlib], "build_script_utils", false, cargo),
        ] {
            assert!(!runs_during_build(ts, name, test, env));
        }

        for (v, mode) in [
            (None, CguCacheMode::Off), (Some(""), CguCacheMode::Off), (Some("0"), CguCacheMode::Off),
            (Some("off"), CguCacheMode::Off), (Some("false"), CguCacheMode::Off), (Some("unknown"), CguCacheMode::Off),
            (Some("1"), CguCacheMode::On), (Some("true"), CguCacheMode::On), (Some("True"), CguCacheMode::On),
            (Some("yes"), CguCacheMode::On), (Some("YES"), CguCacheMode::On), (Some("on"), CguCacheMode::On), (Some("On"), CguCacheMode::On),
            (Some("verify"), CguCacheMode::Verify), (Some("VERIFY"), CguCacheMode::Verify),
        ] {
            assert_eq!(parse_cgu_cache_mode(v), mode, "{v:?}");
        }

        assert_eq!(interleave_largest_smallest::<(u32, usize)>(&[], |x| x.1), vec![]);
        assert_eq!(interleave_largest_smallest(&[(1, 10)], |x| x.1), vec![(1, 10)]);
        assert_eq!(interleave_largest_smallest(&[(1, 20), (2, 40), (3, 10), (4, 30)], |x| x.1).into_iter().map(|x| x.0).collect::<Vec<_>>(), [2, 3, 4, 1]);
        assert_eq!(interleave_largest_smallest(&[(1, 10), (2, 50), (3, 30), (4, 40), (5, 20)], |x| x.1).into_iter().map(|x| x.0).collect::<Vec<_>>(), [2, 1, 4, 5, 3]);
        assert_eq!(interleave_largest_smallest(&[(1, 10), (2, 10), (3, 10), (4, 10)], |x| x.1).into_iter().map(|x| x.0).collect::<Vec<_>>(), [1, 4, 2, 3]);
        assert_eq!((batch_size_for(2), batch_size_for(4)), (4, 8));

        assert!(fast_o0_for(OptLevel::O0, false) && !fast_o0_for(OptLevel::O0, true));
        for opt in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
            assert!(!fast_o0_for(opt, false) && !fast_o0_for(opt, true));
        }
    }

    #[test]
    fn cache_purge_and_cgu_body_cache_key() {
        use crate::backend::{CompileOptions, FramePointers, InlinePolicy, OptLevel, TlsModel};
        let dir = ScratchDir::new("verify-purge");
        let (snaps, obj) = (dir.join("0123.bodies"), dir.join("4567.o"));
        let keep = [dir.join("0123.o"), dir.join("89ab.bodies"), dir.join("89ab.early")];
        let drop = [snaps.with_extension("early"), snaps.with_extension("bodies"), snaps.with_extension("codegen"), obj.clone(), crate::lto::cache_linked_drop_path(&obj)];
        for p in drop.iter().chain(&keep) { std::fs::write(p, b"x").unwrap(); }
        let purged = purge_verified_caches(Some(&snaps), Some(&obj));
        assert_eq!(purged, drop.iter().map(|p| p.display().to_string()).collect::<Vec<_>>());
        assert!(drop.iter().all(|p| !p.exists()) && keep.iter().all(|p| p.exists()));
        assert_eq!((purge_verified_caches(Some(&snaps), None).len(), purge_verified_caches(None, None).len()), (3, 0));

        let make_base = || {
            let mut opts = CompileOptions { triple: "aarch64-apple-darwin".into(), opt_level: OptLevel::O1, ..Default::default() };
            opts.tls.model = TlsModel::GeneralDynamic;
            let mut fm = ForgeModule::new(crate::backend::ir::Module::new(), opts);
            fm.stable_crate_id = 0x0123_4567_89ab_cdef;
            fm
        };
        let base_fm = make_base();
        let base = cgu_body_cache_key(b"id-1", &base_fm, "cgu.0");
        assert!(base.len() == 64 && base == cgu_body_cache_key(b"id-1", &base_fm, "cgu.0"));
        assert!(base != cgu_body_cache_key(b"id-2", &base_fm, "cgu.0") && base != cgu_body_cache_key(b"id-1", &base_fm, "cgu.1"));
        let mutations: &[(&str, fn(&mut ForgeModule))] = &[
            ("triple", |m| m.opts.triple = "x86_64-unknown-linux-gnu".into()),
            ("stable_crate_id", |m| m.stable_crate_id ^= 1),
            ("opt_level", |m| m.opts.opt_level = OptLevel::O2),
            ("inline_policy", |m| m.opts.inline_policy = InlinePolicy::Size),
            ("whole_crate", |m| m.whole_crate = true),
            ("debuginfo", |m| m.debuginfo = 4),
            ("target_cpu", |m| m.target_cpu = "native".into()),
            ("target_feature", |m| m.target_feature = "+crc".into()),
            ("decls.debug", |m| m.module.decls.debug = Some(Default::default())),
            ("decls.unwind", |m| m.module.decls.unwind = true),
            ("tls.shared", |m| m.opts.tls.shared = !m.opts.tls.shared),
            ("tls.local_definitions", |m| m.opts.tls.local_definitions = !m.opts.tls.local_definitions),
            ("tls.model", |m| m.opts.tls.model = TlsModel::InitialExec),
            ("frame_pointers", |m| m.opts.frame_pointers = FramePointers::Always),
            ("static_reloc", |m| m.opts.static_reloc = true),
            ("relocatable_jump_tables", |m| m.opts.relocatable_jump_tables = true),
            ("function_sections", |m| m.opts.function_sections = false),
            ("no_unique_section_names", |m| m.opts.no_unique_section_names = true),
            ("fold_identical", |m| m.opts.fold_identical = false),
            ("verify", |m| m.opts.verify = true),
        ];
        for (lbl, mutate) in mutations {
            let mut fm = make_base();
            mutate(&mut fm);
            assert_ne!(base, cgu_body_cache_key(b"id-1", &fm, "cgu.0"), "{lbl}");
        }
    }

    #[test]
    fn assembler_target_selection_wrappers_and_msvc_fallback() {
        let msvc = "x86_64-pc-windows-msvc";
        for (cc, prog) in [(None, "clang"), (Some("custom-clang".into()), "custom-clang")] {
            let cmd = assembler_command(msvc, cc);
            assert_eq!(cmd.get_program(), prog);
            assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", msvc]);
        }
        let expected_stub = "#![no_std]\ncore::arch::global_asm!(include_str!(\"m.asm.s\"), options(att_syntax, raw));\n";
        let (rel, abs) = (Path::new("dir").join("m.asm.s"), std::env::temp_dir().join("dir/m.asm.s"));
        assert!(rustc_assembler(msvc, true, false, &rel).unwrap().is_none());
        assert!(rustc_assembler(msvc, false, true, &rel).unwrap().is_none());
        assert!(rustc_assembler("x86_64-pc-windows-gnu", false, false, &rel).unwrap().is_none());
        assert_eq!((rustc_assembly_stub(&rel), rustc_assembly_stub(&abs)), (expected_stub.into(), expected_stub.into()));
        let dir = ScratchDir::new("msvc-asm");
        let (src, stub) = (dir.join("m.asm.s"), dir.join("m.asm.rs"));
        assert!(rustc_assembler_with(msvc, false, false, Path::new("/usr/bin/cargo"), &src).unwrap().is_none() && !stub.exists());
        let cmd = rustc_assembler_with(msvc, false, false, Path::new("/toolchain/bin/rustc"), &src).unwrap().unwrap();
        assert_eq!(cmd.get_program(), "/toolchain/bin/rustc");
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), [
            "--crate-type=lib", "--emit=obj", "--crate-name=forge_asm", "-Cpanic=abort", "--cap-lints=allow", "--target", msvc, stub.to_str().unwrap(),
        ]);
        assert_eq!(std::fs::read_to_string(&stub).unwrap(), expected_stub);

        // Darwin & precedence of Rust CC/CFLAGS -> LLVM CC/CFLAGS -> TARGET_CC -> CC.
        let darwin = AssemblerTarget { rust: "aarch64-apple-darwin", llvm: "arm64-apple-macosx13.0.0" };
        let cc_env = [
            ("CC_aarch64-apple-darwin", "rust-cc"), ("CC_aarch64_apple_darwin", "rust-us-cc"),
            ("CC_arm64-apple-macosx13.0.0", "llvm-cc"), ("CC_arm64_apple_macosx13.0.0", "llvm-us-cc"),
            ("TARGET_CC", "cross-cc"), ("CC", "generic-cc"),
        ];
        for (i, &(k, want)) in cc_env.iter().enumerate() {
            if k != "TARGET_CC" || is_cross(darwin.llvm) {
                assert_eq!(darwin.cc(env_lookup(&cc_env[i..])), Some(want.into()), "{k}");
            }
        }
        assert_eq!(darwin.cc(env_lookup(&[])), None);
        let blank = [("CC_aarch64-apple-darwin", " \t"), ("CC_aarch64_apple_darwin", ""), ("TARGET_CC", " "), ("CC", "clang -v")];
        let cmd = assembler_command(darwin.llvm, darwin.cc(env_lookup(&blank)));
        assert_eq!(cmd.get_program(), "clang");
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-v", "-target", darwin.llvm]);
        let spaced = dir.write("forge test cc", "");
        let scmd = assembler_command("aarch64-apple-darwin", Some(spaced.clone().into_os_string()));
        assert_eq!(scmd.get_program(), spaced.as_os_str());
        assert_eq!(scmd.get_args().collect::<Vec<_>>(), ["-target", "aarch64-apple-darwin"]);

        let cf_env = [
            ("CFLAGS_aarch64-apple-darwin", "--target=arm64-apple-macosx14.0"),
            ("CFLAGS_aarch64_apple_darwin", "-target arm64-apple-macosx13.0"),
            ("CFLAGS_arm64-apple-macosx13.0.0", "--target=arm64-apple-macosx12.0"),
            ("CFLAGS_arm64_apple_macosx13.0.0", "-target arm64-apple-macosx11.0"),
        ];
        for (i, v) in [14, 13, 12, 11].into_iter().enumerate() {
            assert_eq!(darwin.cflags_target(env_lookup(&cf_env[i..])).as_deref(), Some(format!("arm64-apple-macosx{v}.0").as_str()));
        }

        // Cross compilers, wrappers, and Android NDK clang.
        let android = "aarch64-linux-android";
        for w in ["ccache", "/usr/bin/sccache", "distcc.exe"] {
            let cmd = assembler_command(android, Some(format!("{w} clang -v").into()));
            assert!(is_clang_driver(&cmd) && cmd.get_program() == w && cmd.get_args().collect::<Vec<_>>() == ["clang", "-v", "-target", android]);
        }
        for cc in ["ccache gcc", "ccache aarch64-linux-android24-clang", "gcc -o clang"] {
            let cmd = assembler_command(android, Some(cc.into()));
            assert!(!is_clang_driver(&cmd) && !cmd.get_args().any(|a| a == "-target"));
        }
        let host = format!("{}-unknown-{}-gnu", std::env::consts::ARCH, std::env::consts::OS);
        let cross = if std::env::consts::ARCH == "aarch64" { "x86_64-unknown-linux-musl" } else { "aarch64-unknown-linux-musl" };
        assert!(!is_cross(&host) && is_cross(cross) && is_cross(android));
        assert_eq!(AssemblerTarget { rust: &host, llvm: &host }.cc(env_lookup(&[("TARGET_CC", "t"), ("CC", "h")])), Some("h".into()));
        assert_eq!(AssemblerTarget { rust: cross, llvm: cross }.cc(env_lookup(&[("TARGET_CC", "t"), ("CC", "h")])), Some("t".into()));
        assert_eq!(assembler_command(cross, Some("x86_64-linux-musl-gcc".into())).get_args().count(), 0);

        let ndk = "/opt/ndk/bin/clang";
        let at = AssemblerTarget { rust: android, llvm: android };
        let aenv = [("CC_aarch64-linux-android", ndk), ("CFLAGS_aarch64-linux-android", "--target=aarch64-linux-android24 -D__ANDROID_API__=24")];
        let cmd = assembler_command_with_target(android, at.cc(env_lookup(&aenv)), at.cflags_target(env_lookup(&aenv)).as_deref());
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", "aarch64-linux-android24"]);
        let uenv = [("CC_aarch64_linux_android", ndk), ("CFLAGS_aarch64_linux_android", "-DMSG=\"hi there\" -target aarch64-linux-android28")];
        assert_eq!(at.cflags_target(env_lookup(&uenv)).as_deref(), Some("aarch64-linux-android28"));
        for c in [ndk, "clang", "clang-18", "clang++", "/usr/bin/clang-19.1", "clang.exe"] {
            assert!(is_clang_driver(&assembler_command(android, Some(c.into()))));
        }
        for o in ["gcc", "aarch64-linux-gnu-gcc", "cc", "clang-cl", "my-cc"] {
            assert!(!is_clang_driver(&Command::new(o)));
        }
    }

    #[test]
    fn whole_program_keys_and_mixed_lto_profiles() {
        use crate::backend::{CompileOptions, InlinePolicy, OptLevel, PgoMode, ir};
        use crate::lto::{DylibExportFilter, Exports, Loaded, Role};
        let m = ir::parse::parse_module("func @f() -> i64 export {\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}\n").unwrap();
        let role = |exports: Option<Exports>, opaque_crates: usize| -> &'static Role {
            let is_dylib = exports.as_ref().is_some_and(|e| e.dylib_export_count().is_some());
            Box::leak(Box::new(Role::Link { paths: Vec::new(), helpers: Vec::new(), localize_statics: false, exports, opaque_crates, is_dylib }))
        };
        let key = |lto: &'static Role, pgo: PgoMode| {
            let mut fm = ForgeModule::new(m.clone(), CompileOptions { pgo, ..Default::default() });
            fm.lto = lto;
            whole_program_key(&fm, "cgu", b"compiler", b"1")
        };
        let (exe, dylib) = (key(role(None, 0), PgoMode::Off).unwrap(), key(role(Some(Exports::new(["f".into()])), 0), PgoMode::Off).unwrap());
        assert!(exe != dylib && key(role(Some(Exports::new(["f".into(), "f".into()])), 0), PgoMode::Off).unwrap() == dylib);
        assert_eq!(key(role(Some(Exports::new(["g".into(), "f".into()])), 0), PgoMode::Off), key(role(Some(Exports::new(["f".into(), "g".into()])), 0), PgoMode::Off));
        assert_ne!(key(role(Some(Exports::new(std::iter::empty())), 0), PgoMode::Off).unwrap(), exe);
        let fa = key(role(Some(Exports::new(["f".into(), "g".into()]).filter_with(DylibExportFilter::parse("f").unwrap().unwrap())), 0), PgoMode::Off).unwrap();
        let fb = key(role(Some(Exports::new(["f".into(), "g".into()]).filter_with(DylibExportFilter::parse("f*").unwrap().unwrap())), 0), PgoMode::Off).unwrap();
        assert!(fa != dylib && fa != fb);
        let op = key(role(Some(Exports::opaque_boundary(["f".into()])), 1), PgoMode::Off).unwrap();
        assert!(op != exe && op == key(role(Some(Exports::opaque_boundary(["f".into(), "f".into()])), 1), PgoMode::Off).unwrap());
        assert!(key(&Role::None, PgoMode::Off).is_none());
        let pgo_p = |c| std::sync::Arc::new(ir::pgo::PgoProfile::from_entries(vec![ir::pgo::FuncProfile { name: "f".into(), cfg_hash: 1, num_blocks: 1, num_counters: 1, counters: vec![c] }]));
        let keys = [
            key(role(None, 0), PgoMode::Off).unwrap(),
            key(role(None, 0), PgoMode::Gen { output_path: "/tmp/pgo".into(), atomic: false }).unwrap(),
            key(role(None, 0), PgoMode::Gen { output_path: "/tmp/pgo".into(), atomic: true }).unwrap(),
            key(role(None, 0), PgoMode::Use(pgo_p(10))).unwrap(),
            key(role(None, 0), PgoMode::Use(pgo_p(20))).unwrap(),
        ];
        for i in 0..keys.len() { for j in (i + 1)..keys.len() { assert_ne!(keys[i], keys[j]); } }

        // Mixed LTO profiles.
        let mk_mod = |n: &str, cap: u8, os: ir::OptSize| {
            let mut m = ir::Module::new();
            let id = m.declare_func(n, ir::Signature::default(), ir::Linkage::Export);
            let mut f = ir::Function::new(n, ir::Signature::default());
            f.opt_cap = cap; f.opt_size = os;
            m.define_func(id, f);
            m
        };
        let mk_dep = |n: &str, level: u8, opt_size: ir::OptSize| Loaded { module: mk_mod(n, 0, ir::OptSize::None), private: Vec::new(), asm_syms: Vec::new(), level, opt_size };
        let meta = |m: &ir::Module| { let f = m.bodies.iter().flatten().next().unwrap(); (f.opt_cap, f.opt_size) };
        let mk_opts = |opt_level, inline_policy| CompileOptions { triple: "aarch64-apple-darwin".into(), opt_level, inline_policy, ..Default::default() };

        let (mut own, mut deps, mut opts) = (mk_mod("r", 0, ir::OptSize::None), vec![mk_dep("oz", 2, ir::OptSize::MinSize), mk_dep("bc", 0, ir::OptSize::None)], mk_opts(OptLevel::O2, InlinePolicy::MinSize));
        apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
        assert_eq!((opts.opt_level, opts.inline_policy, meta(&own), meta(&deps[0].module)), (OptLevel::O2, InlinePolicy::MinSize, (0, ir::OptSize::None), (0, ir::OptSize::None)));

        let (mut own, mut deps, mut opts) = (
            mk_mod("r", 0, ir::OptSize::None),
            vec![mk_dep("o3", 3, ir::OptSize::None), mk_dep("o2", 2, ir::OptSize::None), mk_dep("o1", 1, ir::OptSize::None), mk_dep("os", 2, ir::OptSize::Size), mk_dep("oz", 2, ir::OptSize::MinSize), mk_dep("bc", 0, ir::OptSize::None)],
            mk_opts(OptLevel::O2, InlinePolicy::MinSize),
        );
        apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
        assert_eq!((opts.opt_level, opts.inline_policy, meta(&own)), (OptLevel::O3, InlinePolicy::Default, (2, ir::OptSize::MinSize)));
        assert_eq!(
            deps.iter().map(|d| meta(&d.module)).collect::<Vec<_>>(),
            [(0, ir::OptSize::None), (2, ir::OptSize::None), (1, ir::OptSize::None), (2, ir::OptSize::Size), (2, ir::OptSize::MinSize), (2, ir::OptSize::MinSize)]
        );

        let (mut own, mut deps, mut opts) = (mk_mod("r", 0, ir::OptSize::None), vec![mk_dep("os", 2, ir::OptSize::Size)], mk_opts(OptLevel::O2, InlinePolicy::MinSize));
        apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
        assert_eq!((opts.opt_level, opts.inline_policy, meta(&own)), (OptLevel::O2, InlinePolicy::Size, (0, ir::OptSize::MinSize)));

        let (mut own, mut deps, mut opts) = (mk_mod("r", 0, ir::OptSize::None), vec![Loaded { module: ir::Module::new(), private: Vec::new(), asm_syms: Vec::new(), level: 3, opt_size: ir::OptSize::None }], mk_opts(OptLevel::O2, InlinePolicy::MinSize));
        apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
        assert_eq!((opts.opt_level, opts.inline_policy), (OptLevel::O2, InlinePolicy::MinSize));

        for (rl, ov, exp_lvl, exp_fold) in [(OptLevel::O0, false, OptLevel::O0, true), (OptLevel::O2, true, OptLevel::O2, true), (OptLevel::O1, false, OptLevel::O3, false), (OptLevel::O2, false, OptLevel::O3, true)] {
            let (mut own, mut deps, mut opts) = (mk_mod("r", 0, ir::OptSize::None), vec![mk_dep("o3", 3, ir::OptSize::None)], mk_opts(rl, InlinePolicy::Default));
            apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, ov);
            assert_eq!((opts.opt_level, opts.fold_identical), (exp_lvl, exp_fold));
        }
        let (mut own, mut deps, mut opts) = (mk_mod("r", 1, ir::OptSize::MinSize), vec![mk_dep("o3", 3, ir::OptSize::None)], mk_opts(OptLevel::O2, InlinePolicy::Size));
        apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
        assert_eq!(meta(&own), (1, ir::OptSize::MinSize));
    }

    #[test]
    fn object_stream_writer_streams_primary_and_whole_program_cache() {
        use object::{Architecture, BinaryFormat, Endianness, write};
        use std::io::Write as _;
        let dir = ScratchDir::new("obj-stream-writer");
        let mut obj = write::Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
        let text = obj.section_id(write::StandardSection::Text);
        obj.append_section_data(text, &[0xc3; 32], 16);
        obj.add_symbol(write::Symbol { name: b"entry".to_vec(), value: 0, size: 32, kind: object::SymbolKind::Text, scope: object::SymbolScope::Dynamic, weak: false, section: write::SymbolSection::Section(text), flags: object::SymbolFlags::None });
        let expected = obj.write().unwrap();

        let (primary, cobj, chint) = (dir.join("out.o"), dir.join("store/cached.o"), dir.join("store/cached.hint"));
        let mut w = ObjectStreamWriter::new(&primary, Some((&cobj, &chint)));
        {
            let mut buf = std::io::BufWriter::with_capacity(256 * 1024, &mut w);
            for chunk in expected.chunks(17) { buf.write_all(chunk).unwrap(); }
            buf.flush().unwrap();
        }
        assert_eq!(w.finish(None).unwrap(), expected.len());
        assert_eq!(std::fs::read(&primary).unwrap(), expected);
        let restored = dir.join("restored.o");
        assert_eq!(crate::lto::cache_get(&cobj, &restored), Some(expected.len() as u64));
        assert_eq!(std::fs::read(&restored).unwrap(), expected);

        let (bp, ac, ah) = (dir.join("ab.o"), dir.join("store/ab.o"), dir.join("store/ab.hint"));
        let mut ab = ObjectStreamWriter::new(&bp, Some((&ac, &ah)));
        ab.write_all(b"partial").unwrap();
        assert!(ab.abort().is_none() && !bp.exists() && !ac.exists());

        let bad_p = dir.join("no-dir/out.o");
        let mut fail = ObjectStreamWriter::new(&bad_p, None);
        assert!(fail.write_all(b"x").is_err() && fail.abort().is_some());
    }

    #[test]
    fn prefer_dynamic_function_sections_and_merge_functions_end_to_end() {
        use object::{Object as _, ObjectSection as _, ObjectSymbol as _};
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("driver-flags");

        // 1. `-Cprefer-dynamic` keeps `__rust_*` allocator shim (no `__rdl_*`).
        let libdir = PathBuf::from(String::from_utf8_lossy(&run_ok(rustc().args(["--print", "target-libdir"]), "libdir").stdout).trim());
        let has_dyn_std = std::fs::read_dir(&libdir).ok().is_some_and(|es| es.flatten().any(|e| {
            e.file_name().to_str().is_some_and(|n| if cfg!(windows) { n.starts_with("std-") && n.ends_with(".dll") } else if cfg!(target_os = "macos") { n.starts_with("libstd-") && n.ends_with(".dylib") } else { n.starts_with("libstd-") && n.ends_with(".so") })
        }));
        if has_dyn_std {
            let rs = dir.write("alloc_dyn.rs", r#"
use std::hint::black_box;
fn main() {
    let mut v: Vec<u64> = Vec::with_capacity(black_box(4));
    for i in 1..=black_box(16u64) { v.push(i); }
    let boxed = Box::new((format!("sum={}", v.iter().sum::<u64>()), vec![0u8; black_box(64)].len()));
    println!("{}:{}", boxed.0, boxed.1);
}
"#);
            for opt in ["0", "2"] {
                let out_d = dir.join(format!("dyn_o{opt}"));
                std::fs::create_dir_all(&out_d).unwrap();
                run_ok(forge_rustc(&plugin).args(["--edition=2024", "--crate-name=alloc_dyn", "-Cprefer-dynamic", "-Ccodegen-units=1", "--emit=obj,link", &format!("-Copt-level={opt}"), "--out-dir"]).arg(&out_d).arg(&rs), opt);
                let obj_p = if out_d.join("alloc_dyn.o").is_file() { out_d.join("alloc_dyn.o") } else { out_d.join("alloc_dyn.obj") };
                let bytes = std::fs::read(&obj_p).unwrap();
                for s in object::File::parse(bytes.as_slice()).unwrap().symbols() {
                    if let Ok(n) = s.name() {
                        assert!(!["__rdl_alloc", "__rdl_alloc_zeroed", "__rdl_dealloc", "__rdl_realloc"].iter().any(|b| n.contains(b)), "{n}");
                    }
                }
                let mut cmd = Command::new(out_d.join(if cfg!(windows) { "alloc_dyn.exe" } else { "alloc_dyn" }));
                if cfg!(windows) {
                    let mut ps = vec![libdir.clone()];
                    if let Some(ex) = std::env::var_os("PATH") { ps.extend(std::env::split_paths(&ex)); }
                    cmd.env("PATH", std::env::join_paths(ps).unwrap());
                } else {
                    cmd.env(if cfg!(target_os = "macos") { "DYLD_LIBRARY_PATH" } else { "LD_LIBRARY_PATH" }, &libdir);
                }
                assert_eq!(String::from_utf8_lossy(&run_ok(&mut cmd, opt).stdout).trim(), "sum=136:64");
            }
        }

        // 2. `-Zfunction-sections=no` shares one `.text` section on ELF/COFF.
        if !cfg!(target_os = "macos") {
            let fs = dir.write("fs.rs", r#"
#[inline(never)] #[unsafe(no_mangle)] pub fn alpha(x: u64) -> u64 { x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17) ^ 0xdead_beef }
#[inline(never)] #[unsafe(no_mangle)] pub fn beta(x: u64) -> u64 { x.wrapping_mul(0x94d049bb133111eb).rotate_left(31) + 7 }
fn main() { println!("{} {}", alpha(2), beta(3)); }
"#);
            let hot_text = |flag: Option<&str>, name: &str| {
                let p = dir.join(name);
                run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Ccodegen-units=1", "--emit=obj"]).args(flag).arg(&fs).arg("-o").arg(&p), name);
                let b = std::fs::read(&p).unwrap();
                object::File::parse(&*b).unwrap().sections().filter_map(|s| s.name().ok()).filter(|n| n.starts_with(".text") && !n.starts_with(".text.unlikely")).count()
            };
            assert!(hot_text(None, "split.o") > 1 && hot_text(Some("-Zfunction-sections=no"), "shared.o") == 1);
            let exe = dir.exe("fs_shared");
            run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Ccodegen-units=1", "-Zfunction-sections=no"]).arg(&fs).arg("-o").arg(&exe), "fs link");
            assert_eq!(run_stdout(&exe, &[], &[]).trim(), "16637982751713773106 11297731430843969183");
        }

        // 3. `-Zmerge-functions=disabled` keeps identical function addresses distinct.
        let mf = dir.write("mf.rs", r#"
use std::hint::black_box;
#[inline(never)] #[unsafe(no_mangle)] pub fn fold_a(x: u64) -> u64 { x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17) ^ 0xdead_beef }
#[inline(never)] #[unsafe(no_mangle)] pub fn fold_b(x: u64) -> u64 { x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17) ^ 0xdead_beef }
fn main() { println!("{}", black_box(fold_a as usize) == black_box(fold_b as usize)); }
"#);
        for (flag, folded) in [(None, true), (Some("-Zmerge-functions=disabled"), false)] {
            let exe = dir.exe(if folded { "folded" } else { "distinct" });
            run_ok(forge_rustc(&plugin).args(["--edition=2024", "-Copt-level=2", "-Ccodegen-units=1"]).args(flag).arg(&mf).arg("-o").arg(&exe), "mf");
            assert_eq!(run_stdout(&exe, &[], &[]).trim(), folded.to_string());
        }
    }

    #[test]
    fn debug_parallel_batched_lowering_non_incremental_and_incremental() {
        let Some(plugin) = plugin() else { return };
        let dir = ScratchDir::new("debug-par-ir");
        let write_crate = |ver: u64, bias: u64| {
            let mut s = format!("const SHARED_BIAS: u64 = {bias};\n");
            for i in 0..16u64 {
                s.push_str(&format!("mod m{i} {{ #[inline(never)] pub fn compute(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add(super::SHARED_BIAS + {i}) }} }}\n", i * 2 + 3));
            }
            s.push_str(&format!("fn main() {{ let mut acc = {ver}u64;\n"));
            for i in 0..16u64 { s.push_str(&format!("  acc = acc.wrapping_add(m{i}::compute(std::hint::black_box({i})));\n")); }
            s.push_str("  println!(\"{acc}\"); }\n");
            dir.write("par_debug.rs", &s)
        };
        let expected = |ver: u64, bias: u64| (0..16u64).fold(ver, |a, i| a.wrapping_add(i.wrapping_mul(i * 2 + 3).wrapping_add(bias + i))).to_string();

        let rs = write_crate(10, 1);
        let non_incr = dir.exe("non_incr");
        let out = run_ok(forge_rustc(&plugin).args(["-Zthreads=2", "--edition=2024", "--crate-name=par_debug", "-Copt-level=0", "-Ccodegen-units=8"]).arg(&rs).arg("-o").arg(&non_incr).env("FORGE_TIME", "1"), "non-incr");
        assert!(String::from_utf8_lossy(&out.stderr).contains("[forge] lowered batch of "));
        assert_eq!(run_stdout(&non_incr, &[], &[]).trim(), expected(10, 1));

        let incr = dir.join("incr");
        std::fs::create_dir_all(&incr).unwrap();
        let exe = dir.exe("incr_bin");
        for (ver, bias, expect_batch) in [(10, 1, true), (20, 1, false), (20, 5, true), (30, 5, false)] {
            write_crate(ver, bias);
            let out = run_ok(forge_rustc(&plugin).args(["-Zthreads=2", "--edition=2024", "--crate-name=par_debug", "-Copt-level=0", "-Ccodegen-units=16", &format!("-Cincremental={}", incr.display())]).arg(&rs).arg("-o").arg(&exe).env("FORGE_TIME", "1"), "incr");
            assert!(!expect_batch || String::from_utf8_lossy(&out.stderr).contains("[forge] lowered batch of "));
            assert_eq!(run_stdout(&exe, &[], &[]).trim(), expected(ver, bias));
        }
    }
}
