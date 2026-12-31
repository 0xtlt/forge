//! Glue between `rustc_codegen_ssa`'s CGU scheduler and Forge.
//!
//! `compile_codegen_unit` runs on rustc's main thread: it lowers every mono
//! item of the CGU from MIR to Forge IR (needs `TyCtxt`). `codegen` then runs
//! on a worker thread: Forge optimizes and compiles the IR module to an object
//! file. CGUs are pipelined, so lowering of CGU N+1 overlaps with machine code
//! generation of CGU N.
//!
//! Optimized builds with several CGUs go through rustc's "local ThinLTO"
//! hooks instead (see `crate_wide_opt`): each lowered CGU is handed back
//! unoptimized, `run_thin_lto` links them into one Forge module, and that
//! module is optimized and compiled with Forge's own per-function
//! parallelism. Inlining then crosses CGU boundaries like LLVM's ThinLTO.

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
#[cfg(forge_rustc_1_101)]
use rustc_session::BorrowedIncrCompSession;
use rustc_session::Session;
use rustc_span::Symbol;

use crate::base::ModuleCx;

/// Whether optimized multi-CGU builds link their CGUs into one module before
/// optimizing (`FORGE_NO_CRATE_OPT=1` keeps CGUs separate). Incremental
/// builds keep CGUs separate: rustc would need serialized modules.
pub(crate) fn crate_wide_opt(incremental: bool) -> bool {
    !incremental && !crate::env_flag("FORGE_NO_CRATE_OPT")
}

/// A lowered CGU handed to `run_thin_lto` (never serialized: rustc only
/// writes these buffers to disk for incremental builds, where the crate-wide
/// mode is off).
pub(crate) struct ForgeBuffer(std::sync::Mutex<Option<ForgeModule>>);

impl rustc_codegen_ssa::traits::ModuleBufferMethods for ForgeBuffer {
    fn data(&self) -> &[u8] {
        &[]
    }
}

/// A lowered CGU waiting for machine code generation.
pub(crate) struct ForgeModule {
    module: crate::backend::ir::Module,
    /// The bodies of `module` while they wait for the other CGUs of a large
    /// crate (see [`crate::memory`]).
    packed: Option<forge_ir::packed::PackedBodies>,
    /// Deferred constant-merge mode (`Some(with_statics)`) when bodies were
    /// packed incrementally during MIR->IR lowering and must be const-merged
    /// immediately after unpacking once rustc drops its frontend tables.
    pending_const_merge: Option<bool>,
    /// Deferred collapsed-CGU modules lowered ahead while `tcx` was live;
    /// unpacked and linked in `emit_module` after `memory::wait_for_frontend()`.
    pending_link: Option<Vec<(String, ForgeModule)>>,
    opts: crate::backend::CompileOptions,
    dump_ir: bool,
    /// Functions defined here that only this crate's CGUs can reference
    /// (see [`crate_private`]): once the CGUs are linked into one module
    /// they are local to it.
    crate_private: Vec<String>,
    /// Assembly text (`ModuleCx::asm`).
    asm: Vec<(String, String)>,
    /// Rust's name for the assembly target when it differs from `opts.triple` (LLVM).
    asm_rust_target: Option<String>,
    /// Whether this CGU contains native `global_asm!` items.
    has_global_asm: bool,
    /// Original CGUs' assembly objects when their Rust IR has been merged.
    asm_objects: Vec<PathBuf>,
    /// Partial linker when rustc will publish the CGU as a standalone object.
    assembly_linker: Option<Box<Command>>,
    /// Symbols the assembly names (`ModuleCx::asm_syms`).
    asm_syms: Vec<String>,
    /// The whole-program mode's role (see `crate::lto`).
    lto: &'static crate::lto::Role,
    /// Functions defined here that only Rust code can reference (a
    /// superset of `crate_private`): local once every crate is linked.
    lto_private: Vec<String>,
    /// The module holds the whole crate (its CGUs are linked, or it has
    /// only one).
    whole_crate: bool,
    /// Stable crate identity (`tcx.stable_crate_id(LOCAL_CRATE).as_u64()`),
    /// used to scope per-CGU body cache files without cross-crate collisions.
    stable_crate_id: u64,
    /// Encoded `-Cdebuginfo` level (`debuginfo_tag`), hashed into per-CGU
    /// cache scope keys so compiles with different debuginfo never collide.
    debuginfo: u8,
    /// `-Ctarget-cpu` value (if set), hashed into per-CGU cache scope keys so
    /// compiles targeting different CPUs never collide.
    target_cpu: String,
    /// `-Ctarget-feature` value (if set), hashed into per-CGU cache scope keys
    /// so compiles with different CLI target features never collide.
    target_feature: String,
    /// Canonical names of symbols from merged crates that whole-program dylib
    /// LTO internalized or pruned, to drop from `CrateInfo::linked_symbols`.
    dropped_linked_symbols: Vec<String>,
}

impl ForgeModule {
    fn new(module: crate::backend::ir::Module, opts: crate::backend::CompileOptions) -> ForgeModule {
        ForgeModule {
            module,
            packed: None,
            pending_const_merge: None,
            pending_link: None,
            opts,
            dump_ir: crate::env_flag("FORGE_DUMP_MODULE"),
            crate_private: Vec::new(),
            asm: Vec::new(),
            asm_rust_target: None,
            has_global_asm: false,
            asm_objects: Vec::new(),
            asm_syms: Vec::new(),
            assembly_linker: None,
            lto: &crate::lto::Role::None,
            lto_private: Vec::new(),
            whole_crate: false,
            stable_crate_id: 0,
            debuginfo: 0,
            target_cpu: String::new(),
            target_feature: String::new(),
            dropped_linked_symbols: Vec::new(),
        }
    }
}

/// Puts back the bodies of the modules that were packed, in memory rustc no
/// longer needs. When `finish_const_merge` is true, also runs any deferred
/// per-module constant merge that was skipped while bodies were packed.
fn unpack_with<'a>(modules: impl Iterator<Item = &'a mut ForgeModule>, finish_const_merge: bool) {
    let mut mods: Vec<&'a mut ForgeModule> = modules.collect();
    let packed: Vec<_> = mods.iter_mut().filter_map(|m| Some((&mut m.module, m.packed.take()?))).collect();
    if !packed.is_empty() {
        crate::memory::wait_for_frontend();
        forge_ir::packed::unpack_modules(packed);
    }
    for m in mods {
        if let Some(with_statics) = m.pending_const_merge.take()
            && finish_const_merge
        {
            if with_statics {
                crate::backend::ir::merge_identical_consts_with_statics(&mut m.module);
            } else {
                crate::backend::ir::merge_identical_consts(&mut m.module);
            }
        }
    }
}

fn unpack<'a>(modules: impl Iterator<Item = &'a mut ForgeModule>) {
    unpack_with(modules, false);
}

/// The CGUs lowered by [`lower_ahead`], until rustc asks for them.
static LOWERED: std::sync::Mutex<Option<FxHashMap<Symbol, ForgeModule>>> = std::sync::Mutex::new(None);

/// State for batched parallel CGU lowering during `rustc_codegen_ssa`'s
/// codegen loop (when [`lower_ahead`] did not pre-lower the whole crate,
/// such as `-O0` or incremental builds).
struct BatchLowerState {
    initialized: bool,
    /// The first `threads` non-green CGUs that `rustc_codegen_ssa` compiles
    /// itself via `compile_first_CGU_batch`.
    first_batch: FxHashSet<Symbol>,
    /// Remaining non-green CGUs in `rustc_codegen_ssa`'s request order, paired
    /// with their size estimate for largest-first scheduling within a batch.
    remaining: std::collections::VecDeque<(Symbol, usize)>,
    /// CGUs already lowered (including their `dep_graph.with_task` execution)
    /// waiting for `rustc_codegen_ssa`'s main loop to collect them.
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

pub(crate) fn frontend_threads(tcx: TyCtxt<'_>) -> usize {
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

/// Lowers every CGU of an optimized crate on rustc's thread pool, before
/// rustc's own scheduler starts.
///
/// That scheduler lowers one CGU per thread of the parallel front-end at
/// once (4 under `forge`) and the others one after the other on the main
/// thread, to feed LLVM's workers as they become free. Forge's workers
/// have nothing to do until the last CGU is lowered: the CGUs of an
/// optimized crate are linked into one module first (`crate_wide_opt`).
/// So the 12 CGUs lowered one by one, of 16, were only waited for. The
/// modules do not depend on the order they are lowered in (the first
/// ones were lowered in parallel already), and they are linked in name
/// order.
///
/// Incremental and unoptimized builds compile each CGU as soon as it is
/// lowered rather than merging them first, so they skip this upfront pass
/// and use pipelined parallel batches in [`compile_codegen_unit_impl`]
/// instead; `FORGE_NO_LOWER_AHEAD=1` turns both off.
pub(crate) fn lower_ahead(tcx: TyCtxt<'_>) {
    use rustc_data_structures::sync::{IntoDynSyncSend, par_map};
    // Reset any per-crate lowering state before entering `codegen_crate`.
    *LOWERED.lock().unwrap() = None;
    *BATCH_LOWER.lock().unwrap() = BatchLowerState::new();
    let threads = frontend_threads(tcx);
    if threads <= 1 {
        return;
    }
    if crate::env_flag("FORGE_NO_LOWER_AHEAD")
        || tcx.dep_graph.is_fully_enabled()
        || tcx.sess.opts.unstable_opts.no_codegen
        || !tcx.sess.opts.output_types.should_codegen()
    {
        return;
    }
    let want_opt_ahead = tcx.sess.opts.optimize != OptLevel::No
        && crate_wide_opt(tcx.sess.opts.incremental.is_some());
    let is_write_lto = matches!(lto_role(tcx), crate::lto::Role::Write(_));
    if !want_opt_ahead && !is_write_lto {
        return;
    }
    let cgus = tcx.collect_and_partition_mono_items(()).codegen_units;
    // Collapsed `Role::Write` library (`-C linker-plugin-lto` or `Lto::No`):
    // rustc sees 1 CGU, so lower the preserved original CGU slices in parallel
    // and merge the lowered Forge IR modules in memory.
    if cgus.len() == 1
        && let Some(collapsed) = crate::take_collapsed_partition(cgus[0].name())
        && collapsed.cgus.len() > 1
    {
        let merged_name = cgus[0].name();
        let mut by_key: FxHashMap<crate::MonoItemKey, MonoItem<'_>> =
            FxHashMap::with_capacity_and_hasher(cgus[0].items().len(), Default::default());
        for &item in cgus[0].items().keys() {
            by_key.insert(crate::mono_item_key(tcx, item), item);
        }
        let mut slices = Vec::with_capacity(collapsed.cgus.len());
        let mut total_size = 0usize;
        let mut complete = true;
        for cgu in collapsed.cgus {
            total_size = total_size.saturating_add(cgu.size_estimate);
            let mut items = Vec::with_capacity(cgu.items.len());
            for (key, data) in cgu.items {
                let Some(&item) = by_key.get(&key) else {
                    complete = false;
                    break;
                };
                items.push((item, data));
            }
            if !complete {
                break;
            }
            slices.push((cgu.name, cgu.is_primary, cgu.size_estimate, items));
        }
        if complete {
            let t0 = Instant::now();
            // Largest first: the pool's threads take them in this order.
            slices.sort_by_key(|s| std::cmp::Reverse(s.2));
            let count = slices.len();
            let staged = crate::memory::is_staged() || crate::memory::start(total_size);
            let lowered: Vec<(String, IntoDynSyncSend<ForgeModule>)> = par_map(slices, |(name, is_primary, _, items)| {
                let m = codegen_mono_items(tcx, name, is_primary, false, items);
                (name.as_str().to_owned(), IntoDynSyncSend(m))
            });
            if forge_ir::time::enabled() {
                forge_ir::time::print(format_args!("lowered {count} CGUs ahead in {:?}", t0.elapsed()));
            }
            let modules: Vec<(String, ForgeModule)> = lowered.into_iter().map(|(n, m)| (n, m.0)).collect();
            let merged = if staged {
                // Keep slices packed and defer linking until `emit_module`
                // runs after `memory::wait_for_frontend()` so `tcx` and the
                // merged unpacked IR never coexist in memory.
                let mut shell = ForgeModule::new(crate::backend::ir::Module::new(), compile_options(tcx));
                shell.pending_link = Some(modules);
                shell
            } else {
                link_cgus(tcx.dcx(), tcx.output_filenames(()), modules).1
            };
            let mut map = FxHashMap::with_capacity_and_hasher(1, Default::default());
            map.insert(merged_name, merged);
            *LOWERED.lock().unwrap() = Some(map);
        }
        return;
    }
    // rustc lowers that many in parallel itself.
    if !want_opt_ahead || cgus.len() <= threads {
        return;
    }
    let t0 = Instant::now();
    // Largest first: the pool's threads take them in this order.
    let mut order: Vec<_> = cgus.iter().collect();
    order.sort_by_key(|cgu| std::cmp::Reverse(cgu.size_estimate()));
    let names: Vec<Symbol> = order.iter().map(|cgu| cgu.name()).collect();
    let pack = crate::memory::is_staged() || crate::memory::start(cgus.iter().map(|cgu| cgu.size_estimate()).sum());
    let lowered: Vec<(Symbol, IntoDynSyncSend<ForgeModule>)> = par_map(names, |name| {
        let mut m = codegen_cgu(tcx, name);
        if pack && m.packed.is_none() {
            m.packed = Some(m.module.pack_bodies());
        }
        (name, IntoDynSyncSend(m))
    });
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

/// Whether an item rustc gave `Hidden` visibility can only be referenced
/// from this crate: rustc's own `can_be_internalized` (it makes such a
/// function internal itself when one CGU holds all its users). Not the
/// symbols the linker resolves across crates: `#[no_mangle]` and
/// `#[export_name]` items, std-internal symbols (allocator, panic handler),
/// externally implementable items, the entry point (called by the `main`
/// wrapper).
fn crate_private<'tcx>(tcx: TyCtxt<'tcx>, instance: rustc_middle::ty::Instance<'tcx>) -> bool {
    use rustc_middle::ty::{InstanceKind, ShimKind};
    let def_id = match instance.def {
        InstanceKind::Item(def_id) | InstanceKind::Shim(ShimKind::DropGlue(def_id, Some(_))) => def_id,
        // Compiler glue, never exported.
        InstanceKind::Shim(
            ShimKind::VTable(..)
            | ShimKind::Reify(..)
            | ShimKind::FnPtr(..)
            | ShimKind::ClosureOnce { .. }
            | ShimKind::DropGlue(..)
            | ShimKind::Clone(..),
        ) => return true,
        _ => return false,
    };
    let attrs = tcx.codegen_fn_attrs(def_id);
    // `#[no_mangle]` is a flag in rustc 1.100 and a symbol name in newer
    // ones: `contains_extern_indicator` sees it, and `#[export_name]`, in both.
    !(attrs.contains_extern_indicator()
        || attrs.flags.intersects(CodegenFnAttrFlags::USED_COMPILER | CodegenFnAttrFlags::USED_LINKER)
        || !attrs.foreign_item_symbol_aliases.is_empty()
        || attrs.linkage.is_some()
        || tcx.is_entrypoint(def_id))
}

fn opt_level(tcx: TyCtxt<'_>) -> crate::backend::OptLevel {
    if let Ok(v) = std::env::var("FORGE_OPT") {
        return match v.as_str() {
            "0" => crate::backend::OptLevel::O0,
            "1" => crate::backend::OptLevel::O1,
            "2" => crate::backend::OptLevel::O2,
            _ => crate::backend::OptLevel::O3,
        };
    }
    match tcx.sess.opts.optimize {
        OptLevel::No => crate::backend::OptLevel::O0,
        OptLevel::Less => crate::backend::OptLevel::O1,
        OptLevel::More | OptLevel::Size | OptLevel::SizeMin => crate::backend::OptLevel::O2,
        OptLevel::Aggressive => crate::backend::OptLevel::O3,
    }
}

/// `-Copt-level=s` and `z` run the O2 pipeline with the inlining limits
/// of [`crate::backend::InlinePolicy::Size`] and `MinSize`
/// (`FORGE_OPT` set: the level it names, for speed).
fn size_policy(tcx: TyCtxt<'_>) -> crate::backend::InlinePolicy {
    match tcx.sess.opts.optimize {
        _ if std::env::var_os("FORGE_OPT").is_some() => crate::backend::InlinePolicy::Default,
        OptLevel::Size => crate::backend::InlinePolicy::Size,
        OptLevel::SizeMin => crate::backend::InlinePolicy::MinSize,
        _ => crate::backend::InlinePolicy::Default,
    }
}

fn opt_size_of(policy: crate::backend::InlinePolicy) -> crate::backend::ir::OptSize {
    match policy {
        crate::backend::InlinePolicy::Size => crate::backend::ir::OptSize::Size,
        crate::backend::InlinePolicy::MinSize => crate::backend::ir::OptSize::MinSize,
        crate::backend::InlinePolicy::Default
        | crate::backend::InlinePolicy::ShareCallees
        | crate::backend::InlinePolicy::WholeProgramSpeed
        | crate::backend::InlinePolicy::SmallCallees
        | crate::backend::InlinePolicy::FewCopies => crate::backend::ir::OptSize::None,
    }
}

fn inline_policy_of(size: crate::backend::ir::OptSize) -> crate::backend::InlinePolicy {
    match size {
        crate::backend::ir::OptSize::None => crate::backend::InlinePolicy::Default,
        crate::backend::ir::OptSize::Size => crate::backend::InlinePolicy::Size,
        crate::backend::ir::OptSize::MinSize => crate::backend::InlinePolicy::MinSize,
    }
}

fn opt_level_from_number(level: u8) -> crate::backend::OptLevel {
    match level {
        0 => crate::backend::OptLevel::O0,
        1 => crate::backend::OptLevel::O1,
        2 => crate::backend::OptLevel::O2,
        _ => crate::backend::OptLevel::O3,
    }
}

/// Applies per-crate optimization levels and size policies across the root
/// module and its loaded LTO dependencies before merging them into one module.
///
/// When the root crate is size-optimized (`-Os`/`-Oz`) or compiled at a lower
/// optimization level than a dependency crate with surviving bodies (e.g. a
/// workspace using `opt-level = "z"` with a per-package `opt-level = 3`
/// override), promotes the merged module's `opt_level` and loosens its
/// `inline_policy` to cover the fastest dependency while tagging the root and
/// stricter dependencies with explicit per-function `opt_cap` / `opt_size`.
/// Unoptimized bitcode rlibs (`l.level == 0`) inherit the root crate's level
/// and size policy. When no dependency is faster or less size-restricted than
/// the root, the root's options and bodies stay untouched.
fn apply_mixed_lto_profiles(
    own: &mut crate::backend::ir::Module,
    loaded: &mut [crate::lto::Loaded],
    opts: &mut crate::backend::CompileOptions,
    override_opt: bool,
) {
    let root_level = level_number(opts.opt_level);
    let root_size = opt_size_of(opts.inline_policy);

    let (merged_level, merged_size) = if root_level == 0 || override_opt {
        (root_level, root_size)
    } else {
        let mut max_level = root_level;
        let mut min_size = root_size;
        for l in loaded.iter() {
            if l.level > 0 && l.module.bodies.iter().any(Option::is_some) {
                max_level = max_level.max(l.level.min(3));
                min_size = min_size.min(l.opt_size);
            }
        }
        (max_level, min_size)
    };

    if merged_level != root_level {
        opts.opt_level = opt_level_from_number(merged_level);
        // As with LLVM, the root's level decides whether the linked module
        // folds identical functions: not at `opt-level=1`.
        opts.fold_identical &= root_level >= 2;
    }
    if merged_size != root_size {
        opts.inline_policy = inline_policy_of(merged_size);
    }

    let tag_bodies = |m: &mut crate::backend::ir::Module, crate_level: u8, crate_size: crate::backend::ir::OptSize| {
        let cap_level = crate_level > 0 && crate_level < merged_level;
        let set_size = crate_size > merged_size;
        if cap_level || set_size {
            for b in m.bodies.iter_mut().flatten() {
                if cap_level {
                    b.opt_cap = if b.opt_cap == 0 { crate_level } else { b.opt_cap.min(crate_level) };
                }
                if set_size {
                    b.inherit_opt_size(crate_size);
                }
            }
        }
    };

    tag_bodies(own, root_level, root_size);
    for l in loaded.iter_mut() {
        let (dep_level, dep_size) = if l.level == 0 {
            (root_level, root_size)
        } else {
            (l.level.min(3), l.opt_size)
        };
        tag_bodies(&mut l.module, dep_level, dep_size);
    }
}

/// Whether identical function bodies may share code: `-Z merge-functions`
/// (the target's setting when not given), off only when it is `disabled`.
/// Functions still keep their own bodies below `opt-level=2` (see
/// [`crate::backend::CompileOptions::fold_identical`]).
fn merge_functions_enabled(tcx: TyCtxt<'_>) -> bool {
    #[cfg(forge_rustc_1_100)]
    let merge = tcx.sess.merge_functions();
    #[cfg(not(forge_rustc_1_100))]
    let merge = tcx.sess.opts.unstable_opts.merge_functions.unwrap_or(tcx.sess.target.merge_functions);
    merge != rustc_target::spec::MergeFunctions::Disabled
}

/// Does the build run this crate, rather than make it: a proc-macro, which
/// rustc loads, or a build script? Native PGO leaves those alone: they are
/// not the program being profiled, and counters there would write `.fprof`
/// files during the build. `env`: is this variable set? Cargo names a build
/// script `build_script_<file>`, and sets `CARGO_BIN_NAME` for every other
/// executable.
fn runs_during_build(types: &[crate::CrateType], name: &str, test: bool, env: impl Fn(&str) -> bool) -> bool {
    types.contains(&crate::CrateType::ProcMacro)
        || (types == [crate::CrateType::Executable]
            && !test
            && name.starts_with("build_script_")
            && env("CARGO_PKG_NAME")
            && !env("CARGO_BIN_NAME"))
}

/// The native PGO mode of this crate (see [`runs_during_build`]).
fn pgo_mode(tcx: TyCtxt<'_>) -> crate::backend::PgoMode {
    let name = tcx.crate_name(rustc_hir::def_id::LOCAL_CRATE);
    if runs_during_build(tcx.crate_types(), name.as_str(), tcx.sess.opts.test, |var| std::env::var_os(var).is_some()) {
        return crate::backend::PgoMode::Off;
    }
    crate::pgo_mode().unwrap_or_default()
}

/// Fast `-O0` codegen applies to all `-O0` crates (including proc-macros and
/// their support crates): ABI lowering, unwind tables, frame layout, and
/// large-frame spill-slot coloring are preserved, and `FORGE_NO_FAST_O0=1`
/// remains available to disable it.
fn fast_o0_for(opt: crate::backend::OptLevel) -> bool {
    matches!(opt, crate::backend::OptLevel::O0)
}

fn compile_options(tcx: TyCtxt<'_>) -> crate::backend::CompileOptions {
    let opt = opt_level(tcx);
    crate::backend::CompileOptions {
        triple: rustc_codegen_ssa::back::versioned_llvm_target(tcx.sess).into_owned(),
        opt_level: opt,
        verify: cfg!(debug_assertions) || crate::env_flag("FORGE_VERIFY"),
        // 0 joins `forge_ir::threads`'s jobserver budget: rustc's worker for
        // this CGU holds one token, and function-level threads take extra free
        // tokens when straggler CGUs remain at the tail, while small modules
        // stay on one thread via `compile_functions_with_layout`'s
        // `1 + insts / 2000` threshold.
        threads: 0,
        function_sections: tcx.sess.opts.unstable_opts.function_sections.unwrap_or(tcx.sess.target.function_sections),
        section_groups: false,
        import_redirects: allocator_redirects(tcx),
        private_statics: Vec::new(),
        inline_policy: size_policy(tcx),
        system_alloc: system_alloc(tcx),
        forge_alloc: forge_alloc(tcx),
        tls: tls_options(tcx),
        eager_binding: false,
        frame_pointers: frame_pointers(tcx),
        disable_redzone: tcx.sess.opts.cg.no_redzone.unwrap_or(tcx.sess.target.disable_redzone),
        static_reloc: tcx.sess.relocation_model() == rustc_target::spec::RelocModel::Static,
        no_unique_section_names: tcx.sess.opts.unstable_opts.no_unique_section_names,
        fold_identical: merge_functions_enabled(tcx),
        share_bodies: false,
        pgo: pgo_mode(tcx),
        fast_o0: fast_o0_for(opt) && !crate::env_flag("FORGE_NO_FAST_O0"),
        // Post-link optimizers need relocations for both the dispatch and
        // the table. Otherwise keep compact function-local tables.
        relocatable_jump_tables: tcx.sess.opts.cg.link_args.iter().any(|arg| {
            arg.strip_prefix("-Wl,").unwrap_or(arg).split(',').any(|s| matches!(s, "--emit-relocs" | "-q"))
        }),
        unwind_info: tcx.sess.must_emit_unwind_tables(),
        ir_payload: None,
    }
}

/// Which functions keep a frame record: the target's default ratcheted by
/// `-Cforce-frame-pointers`, as `codegen_llvm` computes its `frame-pointer`
/// attribute (attributes.rs; Forge has no `-Zinstrument-mcount`).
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

/// Thread-local models of this output, from rustc's PIE level and `dso_local` rules (`codegen_llvm` context.rs, mono_item.rs).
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

/// Requested allocator policy from `__FORGE_ALLOC_MODE` (set by `forge-tool`)
/// or `FORGE_ALLOCATOR` (for standalone `rustc -Zcodegen-backend=...` runs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AllocatorRequest {
    System,
    Forge,
    ForgeHardened,
    Auto,
}

/// Session-wide allocator decision shared across every CGU, the allocator shim,
/// and whole-program LTO.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResolvedAllocator {
    Existing,
    Forge {
        layout_id: u64,
        allow_redirect: bool,
        allow_fast_path: bool,
    },
}

static SESSION_ALLOCATOR: std::sync::Mutex<Option<ResolvedAllocator>> = std::sync::Mutex::new(None);

fn parse_allocator_request(raw: Option<&str>) -> Result<AllocatorRequest, String> {
    let Some(val) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(AllocatorRequest::System);
    };
    match val {
        "system" => Ok(AllocatorRequest::System),
        "forge" => Ok(AllocatorRequest::Forge),
        "forge-hardened" => Ok(AllocatorRequest::ForgeHardened),
        "auto" => Ok(AllocatorRequest::Auto),
        other => Err(format!(
            "invalid allocator mode `{other}` (expected system, forge, forge-hardened, or auto)"
        )),
    }
}

fn is_eligible_allocator_target(sess: &Session) -> bool {
    use rustc_target::spec::{Arch, Env, Os};
    let t = &sess.target;
    if t.pointer_width != 64 {
        return false;
    }
    matches!(
        (&t.arch, &t.os, &t.env),
        (Arch::X86_64 | Arch::AArch64, Os::Linux, Env::Musl | Env::Gnu)
            | (Arch::X86_64 | Arch::AArch64, Os::MacOs, _)
            | (Arch::X86_64, Os::Windows, Env::Gnu | Env::Msvc)
    )
}

fn resolve_allocator_for_session(tcx: TyCtxt<'_>) -> ResolvedAllocator {
    use rustc_ast::expand::allocator::{ALLOCATOR_METHODS, AllocatorKind, SpecialAllocatorMethod};
    use rustc_middle::middle::dependency_format::Linkage as DepLinkage;
    use rustc_span::sym;

    let from_wrapper = std::env::var("__FORGE_ALLOC_MODE")
        .ok()
        .filter(|v| !v.is_empty());
    let has_alloc_lint_guard = tcx
        .sess
        .opts
        .lint_opts
        .iter()
        .any(|(name, _)| name.starts_with("clippy::forge_alloc_"));
    let is_standalone = from_wrapper.is_none() || !has_alloc_lint_guard;
    let raw = from_wrapper.or_else(|| std::env::var("FORGE_ALLOCATOR").ok());
    let req = match parse_allocator_request(raw.as_deref()) {
        Ok(req) => req,
        Err(msg) => tcx.dcx().fatal(format!("forge allocator: {msg}")),
    };
    if matches!(req, AllocatorRequest::System | AllocatorRequest::Auto) {
        return ResolvedAllocator::Existing;
    }
    let is_hardened = req == AllocatorRequest::ForgeHardened;
    let mode_label = if is_hardened { "forge-hardened" } else { "forge" };
    let expected_layout_id = if is_hardened {
        forge_allocator_core::LAYOUT_ID_HARDENED
    } else {
        forge_allocator_core::LAYOUT_ID_FAST
    };
    let fail_or_keep = |reason: &str| -> ResolvedAllocator {
        if matches!(req, AllocatorRequest::Forge | AllocatorRequest::ForgeHardened) {
            tcx.dcx().fatal(format!("forge allocator: {reason}"));
        }
        ResolvedAllocator::Existing
    };

    if is_standalone && tcx.sess.opts.incremental.is_some() {
        return fail_or_keep(&format!(
            "standalone FORGE_ALLOCATOR={mode_label} cannot be used with -C incremental (use `forge build --allocator={mode_label}` or disable incremental compilation)"
        ));
    }

    let crate_types = tcx.crate_types();
    if !crate_types.contains(&crate::CrateType::Executable) {
        return ResolvedAllocator::Existing;
    }
    if crate_types != [crate::CrateType::Executable] {
        return fail_or_keep(&format!(
            "mixed crate types are not supported with --allocator={mode_label}"
        ));
    }

    // `tcx.allocator_kind(())` inspects the full crate graph after macro expansion
    // and `cfg_attr` evaluation, including transitive dependencies.
    if tcx.allocator_kind(()) == Some(AllocatorKind::Global) {
        return fail_or_keep(&format!(
            "cannot use --allocator={mode_label} because this crate graph defines a custom #[global_allocator]"
        ));
    }

    if rustc_codegen_ssa::base::allocator_kind_for_codegen(tcx) != Some(AllocatorKind::Default) {
        return fail_or_keep(
            "executable does not generate the default Rust allocator shim (dynamic std or no_std)",
        );
    }

    if tcx.sess.opts.cg.prefer_dynamic {
        return fail_or_keep(&format!(
            "dynamic Rust std (-C prefer-dynamic) is not supported with --allocator={mode_label}"
        ));
    }
    if !tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == sym::std) {
        return fail_or_keep(&format!(
            "executable does not link std; --allocator={mode_label} requires static std"
        ));
    }
    let formats = tcx.dependency_formats(());
    if let Some(list) = formats.get(&crate::CrateType::Executable)
        && tcx.crates(()).iter().any(|&cnum| {
            matches!(list.get(cnum), Some(DepLinkage::Dynamic | DepLinkage::IncludedFromDylib))
        })
    {
        return fail_or_keep(&format!(
            "executable links a dynamic Rust dependency (dynamic std is not supported with --allocator={mode_label})"
        ));
    }

    if !is_eligible_allocator_target(tcx.sess) {
        let triple = tcx.sess.opts.target_triple.tuple();
        return fail_or_keep(&format!(
            "target `{triple}` is not supported by --allocator={mode_label}"
        ));
    }

    if let Ok(expected_hex) = std::env::var("__FORGE_ALLOC_LAYOUT_ID")
        && !expected_hex.is_empty()
    {
        let parsed = u64::from_str_radix(expected_hex.trim_start_matches("0x"), 16).ok();
        if parsed != Some(expected_layout_id) {
            return fail_or_keep(&format!(
                "allocator archive layout_id mismatch (expected {expected_layout_id:016x}, got `{expected_hex}`)"
            ));
        }
    }

    let mut mask = 0u8;
    for m in ALLOCATOR_METHODS {
        match m.special {
            Some(SpecialAllocatorMethod::Alloc) => mask |= 1,
            Some(SpecialAllocatorMethod::AllocZeroed) => mask |= 2,
            Some(SpecialAllocatorMethod::Dealloc) => mask |= 4,
            Some(SpecialAllocatorMethod::Realloc) => mask |= 8,
            None => {}
        }
    }
    if mask != 0b1111 {
        return fail_or_keep("unsupported rustc allocator method schema");
    }

    let allow_redirect = !crate::env_flag("FORGE_NO_ALLOC_REDIRECT");
    // Hardened mode disables static class fast-paths and same-class realloc elision so every
    // allocation, resize, and free goes through full hardened validation.
    let allow_fast_path =
        !is_hardened && allow_redirect && !crate::env_flag("FORGE_NO_ALLOC_FAST_PATH");
    ResolvedAllocator::Forge {
        layout_id: expected_layout_id,
        allow_redirect,
        allow_fast_path,
    }
}

/// Resolves the allocator domain once for the current `codegen_crate` session.
pub(crate) fn init_session_allocator(tcx: TyCtxt<'_>) -> ResolvedAllocator {
    let resolved = resolve_allocator_for_session(tcx);
    *SESSION_ALLOCATOR.lock().unwrap() = Some(resolved);
    resolved
}

/// Returns the session-wide resolved allocator domain.
pub(crate) fn resolved_allocator(tcx: TyCtxt<'_>) -> ResolvedAllocator {
    if let Some(resolved) = *SESSION_ALLOCATOR.lock().unwrap() {
        return resolved;
    }
    init_session_allocator(tcx)
}

fn forge_alloc(tcx: TyCtxt<'_>) -> Option<crate::backend::ForgeAlloc> {
    use rustc_ast::expand::allocator::global_fn_name;
    use rustc_span::sym;
    use rustc_symbol_mangling::mangle_internal_symbol;

    let ResolvedAllocator::Forge { layout_id, allow_redirect, allow_fast_path } = resolved_allocator(tcx) else {
        return None;
    };
    let names = [sym::alloc, sym::alloc_zeroed, sym::dealloc, sym::realloc]
        .map(|m| mangle_internal_symbol(tcx, &global_fn_name(m)));
    Some(crate::backend::ForgeAlloc { names, layout_id, allow_redirect, allow_fast_path })
}

/// Does std's `System` allocator end in `malloc`/`free`/`realloc` for
/// alignments up to 16 on this target (`library/std/src/sys/alloc/unix.rs`)?
/// Only enabled where it is tested: 64-bit Apple targets, whose `malloc`
/// aligns every block to 16 bytes (`malloc(3)`), whatever its size.
pub(crate) fn system_malloc_fast_path(tcx: TyCtxt<'_>) -> bool {
    if matches!(resolved_allocator(tcx), ResolvedAllocator::Forge { .. }) {
        return false;
    }
    let t = &tcx.sess.target;
    t.is_like_darwin && t.pointer_width == 64 && !crate::env_flag("FORGE_NO_ALLOC_FAST_PATH")
}

/// Use the process heap only for the ordinary allocator supplied by std
/// when this crate generates the allocator shim itself.
pub(crate) fn windows_heap_shim(tcx: TyCtxt<'_>) -> bool {
    if matches!(resolved_allocator(tcx), ResolvedAllocator::Forge { .. }) {
        return false;
    }
    crate::is_win64(&tcx.sess.target)
        && tcx.crate_types() == [crate::CrateType::Executable]
        && rustc_codegen_ssa::base::allocator_kind_for_codegen(tcx)
            == Some(rustc_ast::expand::allocator::AllocatorKind::Default)
        && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == rustc_span::sym::std)
        && !crate::env_flag("FORGE_NO_ALLOC_FAST_PATH")
}

/// The names of `__rust_alloc`, `__rust_dealloc` and `__rust_realloc` when
/// they end in std's `System` allocator (see `allocator_redirects`) and
/// that has a `malloc` fast path: it is then called directly, as LTO
/// inlines `__rdl_alloc` into its callers.
fn system_alloc(tcx: TyCtxt<'_>) -> Option<crate::backend::SystemAlloc> {
    use rustc_ast::expand::allocator::global_fn_name;
    use rustc_span::sym;
    use rustc_symbol_mangling::mangle_internal_symbol;
    if matches!(resolved_allocator(tcx), ResolvedAllocator::Forge { .. }) {
        return None;
    }
    // On glibc/musl targets preserve std's size >= alignment test, including
    // when a different malloc is interposed. An alignment of one always
    // passes because the allocation contract requires nonzero size.
    let malloc_align = if system_malloc_fast_path(tcx) {
        16
    } else if matches!(
        tcx.sess.target.llvm_target.as_ref(),
        "aarch64-unknown-linux-gnu"
            | "x86_64-unknown-linux-gnu"
            | "aarch64-unknown-linux-musl"
            | "x86_64-unknown-linux-musl"
    )
        && !crate::env_flag("FORGE_NO_ALLOC_FAST_PATH")
        && tcx.crates(()).iter().any(|&c| tcx.crate_name(c) == sym::std)
    {
        1
    } else {
        return None;
    };
    if allocator_redirects(tcx).is_empty() {
        return None;
    }
    Some(crate::backend::SystemAlloc {
        names: [sym::alloc, sym::dealloc, sym::realloc].map(|m| mangle_internal_symbol(tcx, &global_fn_name(m))),
        malloc_align,
    })
}

/// With the default allocator, the shim this crate is linked with defines
/// `__rust_alloc` and friends as jumps to std's `__rdl_alloc`...: the
/// crate's own calls go there directly (what LTO makes of the shim), one
/// taken branch less per allocation and per free. Only known where this
/// crate actually generates the shim (a statically linked executable);
/// libraries and executables linking a dynamic crate such as `libstd.so`
/// keep calling `__rust_alloc` and friends exported by the dylib.
fn allocator_redirects(tcx: TyCtxt<'_>) -> Vec<(String, String)> {
    use rustc_ast::expand::allocator::{ALLOCATOR_METHODS, AllocatorKind, default_fn_name, global_fn_name};
    use rustc_symbol_mangling::mangle_internal_symbol;
    if matches!(resolved_allocator(tcx), ResolvedAllocator::Forge { .. })
        || crate::env_flag("FORGE_NO_ALLOC_REDIRECT")
        || windows_heap_shim(tcx)
        || rustc_codegen_ssa::base::allocator_kind_for_codegen(tcx) != Some(AllocatorKind::Default)
        || tcx.crate_types().iter().any(|t| *t != crate::CrateType::Executable)
    {
        return Vec::new();
    }
    ALLOCATOR_METHODS
        .iter()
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
    // Under incremental compilation, avoid reading `collect_and_partition_mono_items`
    // inside a CGU dep-graph task: rustc marks that query `eval_always` with a
    // crate-wide partition hash, so reading it here would invalidate every CGU
    // whenever any item is added or removed. Whole-program LTO is already off
    // for incremental builds.
    let whole_crate = tcx.sess.opts.incremental.is_none()
        && tcx.collect_and_partition_mono_items(()).codegen_units.len() == 1;
    codegen_mono_items(tcx, cgu_name, cgu.is_primary(), whole_crate, mono_items)
}

fn codegen_mono_items<'tcx>(
    tcx: TyCtxt<'tcx>,
    cgu_name: Symbol,
    is_primary: bool,
    whole_crate: bool,
    mono_items: Vec<(MonoItem<'tcx>, rustc_middle::mono::MonoItemData)>,
) -> ForgeModule {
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
    // Keep the optimization attribute from the declaration query until
    // lowering. Naked functions have assembly instead of a Forge body.
    let mut body_attrs = vec![None; mono_items.len()];
    let mut fn_aliases: Vec<(forge_ir::FuncId, forge_ir::FuncId)> = Vec::new();
    let aarch64 = tcx.sess.target.arch == rustc_target::spec::Arch::AArch64;
    let opts = compile_options(tcx);
    let links_units = !matches!(lto, crate::lto::Role::None)
        || !matches!(tcx.sess.lto(), rustc_session::config::Lto::No);
    // The fast AArch64 selector skips cold-call sinking. Querying the
    // optimized MIR of each import for that hint also adds incremental
    // dependencies. Explicit #[cold] attributes still come from rustc.
    if aarch64 && opts.fast_o0 && !links_units
        && matches!(opts.pgo, crate::backend::PgoMode::Off)
        && !crate::env_flag("FORGE_NO_FAST_O0")
        && mcx.dump_ir.is_none() && !crate::env_flag("FORGE_DUMP_MODULE")
        && !tcx.sess.opts.output_types.contains_key(&OutputType::LlvmAssembly)
    {
        mcx.infer_import_cold = false;
    }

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
                mcx.declare_instance_with_attrs(instance, crate::backend::ir::Linkage::Import, &attrs)
            } else {
                body_attrs[idx] = Some(attrs.optimize);
                let linkage = linkage_for(data.linkage, data.visibility, is_compiler_builtins);
                let id = mcx.declare_instance_with_attrs(instance, linkage, &attrs);
                if links_units && data.linkage == RLinkage::External && !is_compiler_builtins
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

    let mut packer = (crate::memory::is_staged()
        && mcx.dump_ir.is_none()
        && !crate::env_flag("FORGE_DUMP_MODULE")
        && !tcx.sess.opts.output_types.contains_key(&OutputType::LlvmAssembly))
        .then(forge_ir::packed::BodyPacker::new);

    for (idx, (item, data)) in mono_items.into_iter().enumerate() {
        match item {
            MonoItem::Fn(instance) => match body_attrs[idx] {
                Some(optimize) => {
                    crate::base::codegen_fn(&mut mcx, instance, optimize);
                    if let Some(p) = packer.as_mut()
                        && let Some(&id) = mcx.instances.get(&instance)
                    {
                        p.pack_slot(&mut mcx.module, id);
                    }
                }
                None => crate::asm::codegen_naked_fn(&mut mcx, instance, data.linkage, data.visibility),
            },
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
    crate::shims::maybe_create_entry_wrapper(&mut mcx, is_primary);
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
    let pending_const_merge = if packer.is_some() {
        (!crate::env_flag("FORGE_NO_CONST_MERGE"))
            .then_some(tcx.sess.opts.optimize != rustc_session::config::OptLevel::No)
    } else {
        if !crate::env_flag("FORGE_NO_CONST_MERGE") {
            if tcx.sess.opts.optimize != rustc_session::config::OptLevel::No {
                crate::backend::ir::merge_identical_consts_with_statics(&mut mcx.module);
            } else {
                crate::backend::ir::merge_identical_consts(&mut mcx.module);
            }
        }
        None
    };

    if let Some(dbg) = mcx.module.decls.debug.as_mut() {
        dbg.funcs.sort_by_key(|f| f.func);
        dbg.vars.sort_by_key(|v| v.func);
    }
    let packed = packer.and_then(|p| p.finish(&mut mcx.module));
    let mut m = ForgeModule::new(mcx.module, opts);
    m.packed = packed;
    m.pending_const_merge = pending_const_merge;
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
    m.stable_crate_id = tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64();
    m.debuginfo = debuginfo_tag(tcx.sess.opts.debuginfo);
    m.target_cpu = tcx.sess.opts.cg.target_cpu.clone().unwrap_or_default();
    m.target_feature = tcx.sess.opts.cg.target_feature.clone();
    m
}

fn debuginfo_tag(level: rustc_session::config::DebugInfo) -> u8 {
    use rustc_session::config::DebugInfo;
    match level {
        DebugInfo::None => 0,
        DebugInfo::LineDirectivesOnly => 1,
        DebugInfo::LineTablesOnly => 2,
        DebugInfo::Limited => 3,
        DebugInfo::Full => 4,
    }
}

/// Opt-in per-CGU function opt/codegen cache mode (`FORGE_CGU_CACHE`).
/// `verify` also checks the whole-program step's function cache.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum CguCacheMode {
    Off,
    On,
    Verify,
}

fn parse_cgu_cache_mode(val: Option<&str>) -> CguCacheMode {
    let Some(v) = val else {
        return CguCacheMode::Off;
    };
    let v = v.trim();
    if v.eq_ignore_ascii_case("verify") {
        CguCacheMode::Verify
    } else if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("yes")
        || v.eq_ignore_ascii_case("on")
    {
        CguCacheMode::On
    } else {
        CguCacheMode::Off
    }
}

fn cgu_cache_mode() -> CguCacheMode {
    parse_cgu_cache_mode(std::env::var("FORGE_CGU_CACHE").ok().as_deref())
}

const CGU_BODY_CACHE_OPTS: forge_ir::body_cache::BodyCacheOptions =
    forge_ir::body_cache::BodyCacheOptions {
        allow_non_whole_program: true,
        allow_debug: true,
        min_funcs: 16,
        min_insts: 32,
        verify: false,
    };

fn hash_cgu_field(h: &mut blake3::Hasher, data: &[u8]) {
    h.update(&(data.len() as u64).to_le_bytes());
    h.update(data);
}

/// Collision-free BLAKE3 scope key for a per-CGU function cache file.
/// Covers compiler/plugin identity, target triple, crate identity, CGU name,
/// and every compilation option (including `-O0` and `fast_o0`) that can
/// change per-CGU output.
fn cgu_body_cache_key(cache_id: &[u8], module: &ForgeModule, name: &str) -> String {
    use crate::backend::{FramePointers, InlinePolicy, PgoMode, TlsModel};
    let mut h = blake3::Hasher::new();
    hash_cgu_field(&mut h, b"forge-cgu-body-cache-v3");
    hash_cgu_field(&mut h, cache_id);
    hash_cgu_field(&mut h, module.opts.triple.as_bytes());
    hash_cgu_field(&mut h, module.target_cpu.as_bytes());
    hash_cgu_field(&mut h, module.target_feature.as_bytes());
    hash_cgu_field(&mut h, &module.stable_crate_id.to_le_bytes());
    hash_cgu_field(&mut h, name.as_bytes());

    let o = &module.opts;
    let d = &module.module.decls;
    let inline_tag: u8 = match o.inline_policy {
        InlinePolicy::Default => 0,
        InlinePolicy::ShareCallees => 1,
        InlinePolicy::Size => 2,
        InlinePolicy::MinSize => 3,
        InlinePolicy::SmallCallees => 4,
        InlinePolicy::FewCopies => 5,
        InlinePolicy::WholeProgramSpeed => 6,
    };
    let fp_tag: u8 = match o.frame_pointers {
        FramePointers::Always => 0,
        FramePointers::NonLeaf => 1,
        FramePointers::MayOmit => 2,
    };
    let tls_model_tag: u8 = match o.tls.model {
        TlsModel::GeneralDynamic => 0,
        TlsModel::LocalDynamic => 1,
        TlsModel::InitialExec => 2,
        TlsModel::LocalExec => 3,
    };
    hash_cgu_field(
        &mut h,
        &[
            level_number(o.opt_level),
            inline_tag,
            u8::from(module.whole_crate),
            module.debuginfo,
            u8::from(d.debug.is_some()),
            u8::from(d.unwind),
            u8::from(d.unreachable_traps),
            u8::from(d.no_builtins),
            u8::from(d.no_trap_after_noreturn),
            u8::from(d.commute_float_nans),
            u8::from(d.unordered_float_zeros),
            u8::from(d.join_loads),
            u8::from(d.ptr_32),
            u8::from(d.msvc_eh),
            d.wasm_features.bits(),
            u8::from(o.eager_binding),
            u8::from(o.tls.shared),
            u8::from(o.tls.local_definitions),
            tls_model_tag,
            fp_tag,
            u8::from(o.disable_redzone),
            u8::from(o.static_reloc),
            u8::from(o.relocatable_jump_tables),
            u8::from(o.function_sections),
            u8::from(o.section_groups),
            u8::from(o.no_unique_section_names),
            u8::from(o.fold_identical),
            u8::from(o.share_bodies),
            u8::from(o.verify),
            u8::from(o.unwind_info),
            u8::from(o.fast_o0),
        ],
    );
    match &o.system_alloc {
        None => hash_cgu_field(&mut h, &[0]),
        Some(sa) => {
            hash_cgu_field(&mut h, &[1]);
            hash_cgu_field(&mut h, &sa.malloc_align.to_le_bytes());
            for n in &sa.names {
                hash_cgu_field(&mut h, n.as_bytes());
            }
        }
    }
    if let Some(fa) = &o.forge_alloc {
        hash_cgu_field(&mut h, b"forge-alloc-v1");
        hash_cgu_field(&mut h, &fa.layout_id.to_le_bytes());
        hash_cgu_field(&mut h, &[u8::from(fa.allow_redirect), u8::from(fa.allow_fast_path)]);
        for n in &fa.names {
            hash_cgu_field(&mut h, n.as_bytes());
        }
    }
    hash_cgu_field(&mut h, &(o.import_redirects.len() as u64).to_le_bytes());
    for (from, to) in &o.import_redirects {
        hash_cgu_field(&mut h, from.as_bytes());
        hash_cgu_field(&mut h, to.as_bytes());
    }
    hash_cgu_field(&mut h, &(o.private_statics.len() as u64).to_le_bytes());
    for n in &o.private_statics {
        hash_cgu_field(&mut h, n.as_bytes());
    }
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
    let key = cgu_body_cache_key(cache_id.as_encoded_bytes(), module, name);
    Some(root.join("cgu").join(format!("{key}.fcache")))
}

/// Where the whole-program step keeps its per-function snapshots
/// (`FunctionCache`: `<key>.early`, `.bodies`, `.codegen`): under
/// `<cache_root>/bodies/`. Each function's own key covers its body and the
/// declarations of the symbols it names, so this key holds only what those
/// do not: the compiler and whole-program mode, the target, the crate and
/// the options. Not the dependencies' modules (`deps_key`) nor this
/// module's digest: after an edit anywhere in the program, the functions
/// the edit does not reach still hit.
fn whole_program_body_cache_path(module: &ForgeModule, name: &str) -> Option<PathBuf> {
    let root = crate::lto::cache_root()?;
    let cache_id = std::env::var_os("__FORGE_LTO_CACHE_ID")?;
    let lto = std::env::var_os("FORGE_LTO").unwrap_or_default();
    let key = whole_program_body_cache_key(module, name, cache_id.as_encoded_bytes(), lto.as_encoded_bytes());
    let dir = root.join("bodies");
    prune_body_cache_dir(&dir, &key);
    Some(dir.join(format!("{key}.bodies")))
}

fn whole_program_body_cache_key(module: &ForgeModule, name: &str, cache_id: &[u8], lto: &[u8]) -> String {
    let mut k = crate::lto::Key::new();
    k.field(b"forge-whole-program-bodies 1");
    k.field(cache_id);
    k.field(lto);
    k.field(module.opts.triple.as_bytes());
    k.field(name.as_bytes());
    k.field(&module.stable_crate_id.to_le_bytes());
    let o = &module.opts;
    k.field(&[o.relocatable_jump_tables as u8, o.unwind_info as u8]);
    k.field(
        format!(
            "{:?}",
            (
                (level_number(o.opt_level), o.verify, o.function_sections, &o.import_redirects, &o.private_statics, &o.system_alloc),
                (o.inline_policy, o.tls, o.frame_pointers, o.disable_redzone, o.static_reloc, o.no_unique_section_names),
                (o.fold_identical, o.fast_o0),
            )
        )
        .as_bytes(),
    );
    crate::lto::key_pgo_into(&o.pgo, &mut k);
    k.hex()
}

/// Snapshot generations kept in `<cache_root>/bodies/` (newest first, by
/// modification time: a hit touches its snapshot).
const BODY_CACHE_KEEP: usize = 64;
/// Bytes kept in `<cache_root>/bodies/`.
const BODY_CACHE_MAX_BYTES: u64 = 8 << 30;
/// Age past which a leftover temporary snapshot (`<key>.tmp<pid>-<n>`) is
/// another process's crash, not its write in progress.
const BODY_CACHE_TMP_AGE: std::time::Duration = std::time::Duration::from_secs(60 * 60);

/// Once per process: bounds `dir` (see [`BODY_CACHE_KEEP`]) without
/// touching the snapshots of `keep`, the key this compile uses.
fn prune_body_cache_dir(dir: &Path, keep: &str) {
    static PRUNED: std::sync::OnceLock<()> = std::sync::OnceLock::new();
    PRUNED.get_or_init(|| {
        prune_body_cache_dir_now(dir, keep, BODY_CACHE_KEEP, BODY_CACHE_MAX_BYTES, std::time::SystemTime::now());
    });
}

fn prune_body_cache_dir_now(dir: &Path, keep: &str, max_stems: usize, max_bytes: u64, now: std::time::SystemTime) {
    use std::time::SystemTime;
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    // Key: (newest modification time, bytes, files).
    let mut stems: std::collections::HashMap<String, (SystemTime, u64, Vec<PathBuf>)> = Default::default();
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(md) = entry.metadata() else { continue };
        if !md.is_file() {
            continue;
        }
        let Some((stem, ext)) = path.file_name().and_then(|n| n.to_str()).and_then(|n| n.split_once('.')) else {
            continue;
        };
        let mtime = md.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        if ext.starts_with("tmp") {
            if now.duration_since(mtime).is_ok_and(|age| age > BODY_CACHE_TMP_AGE) {
                let _ = std::fs::remove_file(&path);
            }
            continue;
        }
        if !matches!(ext, "early" | "bodies" | "codegen") {
            continue;
        }
        let slot = stems.entry(stem.to_string()).or_insert((SystemTime::UNIX_EPOCH, 0, Vec::new()));
        slot.0 = slot.0.max(mtime);
        slot.1 += md.len();
        slot.2.push(path);
    }
    // The generation in use counts first.
    let (mut kept, mut bytes) = stems.remove(keep).map_or((0, 0), |(_, size, _)| (1usize, size));
    let mut stems: Vec<_> = stems.into_iter().collect();
    stems.sort_by(|(a, (ta, ..)), (b, (tb, ..))| tb.cmp(ta).then_with(|| a.cmp(b)));
    let mut full = false;
    for (_, (_, size, paths)) in stems {
        full |= kept >= max_stems || bytes.saturating_add(size) > max_bytes;
        if full {
            for path in paths {
                let _ = std::fs::remove_file(path);
            }
            continue;
        }
        kept += 1;
        bytes = bytes.saturating_add(size);
    }
}

/// Under `FORGE_CGU_CACHE=verify`, after a cached compile differed from a
/// fresh one: removes the function snapshots of `body_cache` and the stored
/// whole-program `object` with its `.linked-drop` companion, so that the
/// next build starts over. Returns what it removed.
fn purge_verified_caches(body_cache: Option<&Path>, object: Option<&Path>) -> Vec<String> {
    let mut purged = Vec::new();
    let mut remove = |p: PathBuf| {
        let _ = std::fs::remove_file(&p);
        purged.push(p.display().to_string());
    };
    if let Some(path) = body_cache {
        for ext in ["early", "bodies", "codegen"] {
            remove(path.with_extension(ext));
        }
    }
    if let Some(object) = object {
        remove(object.to_path_buf());
        remove(crate::lto::cache_linked_drop_path(object));
    }
    purged
}

/// `FORGE_TIME`: the function cache's hits of each phase, out of the
/// functions it keyed (per-CGU, or for a whole program).
fn print_body_cache_stats(name: &str, cgu: bool, stats: forge_ir::body_cache::BodyCacheStats) {
    if !forge_ir::time::enabled() || !(cgu || stats.any_activity()) {
        return;
    }
    forge_ir::time::print(format_args!(
        "cgu {name}: {} early {}/{} bodies {}/{} codegen {}/{}",
        if cgu { "cgu-cache" } else { "whole-program cache" },
        stats.early.hits,
        stats.early.total(),
        stats.bodies.hits,
        stats.bodies.total(),
        stats.codegen.hits,
        stats.codegen.total(),
    ));
}

fn level_number(l: crate::backend::OptLevel) -> u8 {
    match l {
        crate::backend::OptLevel::O0 => 0,
        crate::backend::OptLevel::O1 => 1,
        crate::backend::OptLevel::O2 => 2,
        crate::backend::OptLevel::O3 => 3,
    }
}

/// Whether a library's module is written for the whole-program mode before
/// the optimizer runs (see `whole_program`).
fn lto_raw(module: &ForgeModule) -> bool {
    matches!(module.opts.opt_level, crate::backend::OptLevel::O0) || crate::env_flag("FORGE_LTO_RAW")
}

/// Where the store keeps the object of this module's whole-program step
/// (see `crate::lto`), and the hint to leave with it: for an executable
/// about to link its dependencies' modules, in a build that has a cache.
/// The key is everything the step reads: the dependencies' modules (their
/// bytes), this module as the sidecars print one, the names the step makes
/// local or keeps, the assembly, the options, and the identity of rustc
/// and of the plugin (`__FORGE_LTO_CACHE_ID`).
fn whole_program_cache(module: &ForgeModule, name: &str) -> Option<(PathBuf, PathBuf)> {
    let crate::lto::Role::Link { paths, .. } = module.lto else { return None };
    if !module.whole_crate || module.dump_ir {
        return None;
    }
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

/// The part of [`whole_program_cache`]'s key that is not the dependencies'
/// modules: `cache_id` is the compiler's identity, `lto` the mode's
/// setting. A dylib's export contract is in it: the same module internalizes
/// differently under another contract, and an executable not at all alike.
fn whole_program_key(module: &ForgeModule, name: &str, cache_id: &[u8], lto: &[u8]) -> Option<String> {
    let crate::lto::Role::Link { localize_statics, exports, .. } = module.lto else { return None };
    let mut k = crate::lto::Key::new();
    k.field(b"forge-whole-program 1");
    k.field(cache_id);
    k.field(lto);
    k.field(name.as_bytes());
    k.field(&[u8::from(*localize_statics)]);
    // (Nothing for an executable: its keys stay what they were.)
    if let Some(exports) = exports {
        exports.key_into(&mut k);
    }
    let o = &module.opts;
    k.field(&[o.relocatable_jump_tables as u8, o.unwind_info as u8]);
    if let Some(payload) = &o.ir_payload {
        k.field(payload);
    }
    k.field(&[u8::from(o.eager_binding)]);
    k.field(format!("{:?}", (&o.triple, level_number(o.opt_level), o.verify, (o.function_sections, o.section_groups), &o.import_redirects, &o.system_alloc, o.inline_policy, o.tls, o.static_reloc, o.no_unique_section_names, (o.fold_identical, o.share_bodies), o.fast_o0)).as_bytes());
    if let Some(fa) = &o.forge_alloc {
        k.field(b"forge-alloc-v1");
        k.field(&fa.layout_id.to_le_bytes());
        k.field(&[u8::from(fa.allow_redirect), u8::from(fa.allow_fast_path)]);
        for n in &fa.names {
            k.field(n.as_bytes());
        }
    }
    crate::lto::key_pgo_into(&o.pgo, &mut k);
    for list in [&module.crate_private, &module.lto_private, &module.asm_syms] {
        k.field(&(list.len() as u64).to_le_bytes());
        for n in list {
            k.field(n.as_bytes());
        }
    }
    k.field(&(module.asm.len() as u64).to_le_bytes());
    for (sym, text) in &module.asm {
        k.field(sym.as_bytes());
        k.field(text.as_bytes());
    }
    let own_digest = forge_ir::body_cache::module_digest(&module.module, "forge-whole-program-own 1")?;
    k.field(&own_digest);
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
    Ok(objects.into_iter().enumerate().map(|(i, object)| CompiledModule {
        name: format!("forge-lto-asm.{i}"),
        kind: ModuleKind::Regular,
        object: None,
        global_asm_object: Some(object),
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
        #[cfg(not(forge_rustc_1_100))]
        links_from_incr_cache: Vec::new(),
    }).collect())
}

/// The rlib's unreferenced marker is a separate member so linking the
/// crate's native code never pulls the record into the program.
#[cfg(feature = "backend")]
pub(crate) fn module_record_object(
    sess: &Session,
    outputs: &rustc_session::config::OutputFilenames,
    symbol: &str,
) -> Result<CompiledModule, String> {
    let triple = rustc_codegen_ssa::back::versioned_llvm_target(sess);
    let bytes = forge::lookup_isa(&triple).and_then(|isa| forge::stub_object(&*isa, symbol))
        .map_err(|e| format!("cannot record the library's LTO modules: {e}"))?;
    let name = "forge-lto-module".to_owned();
    let object = outputs.temp_path_for_cgu(OutputType::Object, &name);
    std::fs::write(&object, bytes).map_err(|e| format!("cannot write {}: {e}", object.display()))?;
    Ok(CompiledModule {
        name,
        kind: ModuleKind::Regular,
        object: Some(object),
        global_asm_object: None,
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: None,
        #[cfg(not(forge_rustc_1_100))]
        links_from_incr_cache: Vec::new(),
    })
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

/// Number of concurrent workers used by [`deferred_objects`], scaled with the
/// process thread budget while never exceeding the number of pending modules.
fn deferred_concurrency(todo_len: usize, thread_limit: usize) -> usize {
    todo_len.min(thread_limit.max(1))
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
    // Scale with available worker threads (bounded by Forge's jobserver/thread
    // budget) while keeping inner per-function pools within the same budget.
    let workers = deferred_concurrency(todo.len(), crate::backend::ir::threads::limit());
    crate::backend::ir::threads::run(workers, || {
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
        .map(|(i, (krate, _, object))| CompiledModule {
            name: format!("forge-deferred.{krate}.{i}"),
            kind: ModuleKind::Regular,
            object: Some(object),
            global_asm_object: None,
            dwarf_object: None,
            bytecode: None,
            assembly: None,
            llvm_ir: None,
            #[cfg(not(forge_rustc_1_100))]
            links_from_incr_cache: Vec::new(),
        })
        .collect())
}

/// The whole-program step (see `crate::lto`) of a whole-crate module.
fn whole_program(module: &mut ForgeModule, name: &str, cache: &mut Option<(PathBuf, PathBuf)>) -> Result<(), String> {
    use crate::backend::ir::Linkage;
    // Debugging aid: compile every module from its printed IR.
    if crate::env_flag("FORGE_IR_ROUNDTRIP") {
        let text = crate::backend::ir::print::module_to_string(&module.module);
        module.module = crate::backend::ir::parse::parse_module(&text).map_err(|e| format!("{name}: IR round trip: {e}"))?;
    }
    if !module.whole_crate {
        return Ok(());
    }
    let t0 = Instant::now();
    match module.lto {
        crate::lto::Role::None => {}
        // Written by `emit_module`, once the module went through inlining
        // and the early pipeline; as it is here when the optimizer will not
        // run, or (`FORGE_LTO_RAW=1`) to compare with the executable doing
        // all of the work.
        crate::lto::Role::Write(path) => {
            if lto_raw(module) {
                crate::lto::write(
                    path,
                    &module.module,
                    &module.lto_private,
                    &module.asm_syms,
                    level_number(module.opts.opt_level),
                    opt_size_of(module.opts.inline_policy),
                )?;
                if forge_ir::time::enabled() {
                    forge_ir::time::print(format_args!("{name}: wrote LTO module {} in {:?}", path.display(), t0.elapsed()));
                }
            }
        }
        crate::lto::Role::Link { paths, helpers, localize_statics, exports, opaque_crates, is_dylib } => {
            // Debugging aid (with FORGE_LTO_NO_INTERNALIZE=1): link only the
            // dependencies whose path contains one of these words.
            let only: Option<Vec<String>> = std::env::var("FORGE_LTO_ONLY").ok().map(|v| v.split(',').map(str::to_string).collect());
            let mut paths: Vec<_> = paths.iter().filter(|p| only.as_ref().is_none_or(|o| o.iter().any(|w| p.to_string_lossy().contains(w.as_str())))).cloned().collect();
            // A module this plugin cannot read (written by another version,
            // into a target directory cargo considers up to date): when the
            // mode was not asked for by name, the executable is linked the
            // usual way, from the objects the rlibs always carry.
            // What the executable's own code names is what it can reach
            // of the dependencies; a dylib's export contract, what other
            // images can (the walk's roots, and so in the key of the
            // pruned selection, see `lto::pruned::root_key`).
            let decls = &module.module.decls;
            let own: Vec<&str> = decls.funcs.iter().map(|d| d.name.as_str())
                .chain(decls.datas.iter().map(|d| d.name.as_str()))
                .chain(decls.data_aliases.iter().map(|a| a.name.as_str()))
                .chain(decls.func_aliases.iter().map(|a| a.name.as_str()))
                .chain(module.asm_syms.iter().map(String::as_str))
                .chain(exports.iter().flat_map(|e| e.names()).map(String::as_str))
                .collect();
            let mut read = crate::lto::take_or_read_with(&paths, &mut own.iter().copied(), *is_dylib);
            if read.is_err() && paths.iter().any(|p| crate::lto::c_ir::is_c(p)) {
                // A library's C is also in its rlib: a module of it that
                // cannot be read stops nothing.
                paths.retain(|p| !crate::lto::c_ir::is_c(p) || crate::lto::c_ir::readable(p));
                read = crate::lto::take_or_read_with(&paths, &mut own.iter().copied(), *is_dylib);
            }
            let (loaded, actual_key) = match read {
                Ok(loaded) => loaded,
                Err(e) if crate::lto::lenient() => {
                    if forge_ir::time::enabled() {
                        forge_ir::time::print(format_args!("{name}: no whole-program step: {e}"));
                    }
                    return Ok(());
                }
                Err(e) => return Err(e),
            };
            // A hint may have predicted an object that disappeared or failed
            // validation. Only publish under the generation actually compiled.
            if let Some((object, _)) = cache
                && object.parent().and_then(|p| p.file_name()).and_then(|n| n.to_str()) != actual_key.as_deref()
            {
                *cache = None;
            }
            let t1 = t0.elapsed();
            let private_cap = module.lto_private.len() + loaded.iter().map(|l| l.private.len()).sum::<usize>();
            let asm_cap = module.asm_syms.len() + loaded.iter().map(|l| l.asm_syms.len()).sum::<usize>();
            let mut private = FxHashSet::with_capacity_and_hasher(private_cap, Default::default());
            private.extend(module.lto_private.drain(..));
            let mut asm_syms = FxHashSet::with_capacity_and_hasher(asm_cap, Default::default());
            asm_syms.extend(module.asm_syms.iter().cloned());
            let mut own = std::mem::take(&mut module.module);
            let mut loaded = loaded;
            apply_mixed_lto_profiles(&mut own, &mut loaded, &mut module.opts, std::env::var_os("FORGE_OPT").is_some());
            let mut parts = Vec::with_capacity(1 + loaded.len());
            parts.push(own);
            for l in loaded {
                private.extend(l.private);
                asm_syms.extend(l.asm_syms);
                parts.push(l.module);
            }
            let c: Vec<bool> = std::iter::once(false).chain(paths.iter().map(|p| crate::lto::c_ir::is_c(p))).collect();
            let has_c = c.contains(&true);
            let n = c.iter().filter(|c| !**c).count();
            let settled = if has_c { crate::lto::c_ir::settle_definitions(&mut parts, &c) } else { Default::default() };
            let mut m = crate::backend::ir::try_merge_modules(parts)?;
            crate::memory::release_free_pages();
            let optimized = module.opts.opt_level != crate::backend::OptLevel::O0;
            let merge_consts = |m: &mut crate::backend::ir::Module| {
                if !crate::env_flag("FORGE_NO_CONST_MERGE") {
                    if optimized {
                        crate::backend::ir::merge_identical_consts_with_statics(m);
                    } else {
                        crate::backend::ir::merge_identical_consts(m);
                    }
                }
            };
            if !has_c {
                merge_consts(&mut m);
            }
            let mut internalized = 0;
            let mut dropped_linked = Vec::new();
            // (Read once: the lookup was 2% of this step for carnet's bench.)
            let internalize = !crate::env_flag("FORGE_LTO_NO_INTERNALIZE");
            let exports = exports.as_ref();
            for (i, d) in m.decls.funcs.iter_mut().enumerate() {
                if internalize && matches!(d.linkage, Linkage::Hidden | Linkage::Export)
                    && crate::lto::internalizable(&d.name, &private, &asm_syms, exports)
                {
                    if m.bodies.get(i).is_some_and(|b| b.is_some()) {
                        d.linkage = Linkage::Local;
                        internalized += 1;
                        if *is_dylib {
                            dropped_linked.push(d.name.clone());
                        }
                    } else if *is_dylib {
                        // Pruned before merge (`Scans::load` / `pruned::Snapshot`):
                        // the merged object will not define it globally either.
                        dropped_linked.push(d.name.clone());
                    }
                }
            }
            // Rust statics and MinGW's companion import cells have the
            // same closed set of users once the Rust modules are linked.
            if internalize && *localize_statics && only.is_none() {
                for d in &m.decls.datas {
                    if matches!(d.linkage, Linkage::Hidden | Linkage::Export)
                        && crate::lto::internalizable(&d.name, &private, &asm_syms, exports)
                    {
                        module.opts.private_statics.push(d.name.clone());
                        if *is_dylib {
                            dropped_linked.push(d.name.clone());
                        }
                    }
                }
            }
            if *is_dylib {
                dropped_linked.sort_unstable();
                dropped_linked.dedup();
                module.dropped_linked_symbols = dropped_linked;
            }
            let c_stats = has_c.then(|| {
                let stats = crate::lto::c_ir::link(&mut m, &c, settled, |name| asm_syms.contains(name) || exports.is_some_and(|e| e.contains(name)));
                // (Not before: a constant of Rust's that is merged into a
                // static of C's would make the program reach that C.)
                merge_consts(&mut m);
                stats
            });
            // (Not with `FORGE_LTO_ONLY`: the dependencies left out may
            // write them.)
            let frozen = if internalize && only.is_none() {
                crate::lto::freeze_unwritten_statics(&mut m, &private, &asm_syms, exports)
            } else {
                0
            };
            m.decls.whole_program = true;
            remember_merged(&paths, helpers);
            module.module = m;
            module.opts.threads = 0;
            if forge_ir::time::enabled() {
                use std::fmt::Write as _;
                let mut kind = String::new();
                if let Some(n) = exports.and_then(|e| e.dylib_export_count()) {
                    let _ = write!(kind, ", dylib exporting {n}");
                }
                if *opaque_crates > 0 {
                    let pins = exports.map_or(0, |e| e.opaque_pin_count());
                    let noun = if *opaque_crates == 1 { "crate" } else { "crates" };
                    let _ = write!(kind, ", {opaque_crates} opaque {noun} pinning {pins} boundary symbols");
                }
                if let Some(c) = c_stats {
                    let _ = write!(kind, ", C: {} fns from {} crates, {} Rust->C calls kept indirect", c.funcs, c.crates, c.indirect);
                }
                forge_ir::time::print(format_args!(
                    "{name}: whole program of {n} crates ({} fns, {internalized} made local, {frozen} statics read-only{kind}): read {t1:?}, linked {:?}",
                    module.module.defined_funcs().count(),
                    t0.elapsed()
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
            if result.status.success() && staged.exists() {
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

    /// For MSVC, `cl` and `clang-cl` count as no compiler: they do not take the
    /// options of the assembler's command, and `cl` ignores them with success.
    fn cc(self, var: impl Fn(&str) -> Option<OsString>) -> Option<OsString> {
        let msvc = self.llvm == "x86_64-pc-windows-msvc";
        self.env("CC", var).filter(|cc| !(msvc && is_cl_driver(cc)))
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
) -> Result<std::process::Output, String> {
    let cannot_run = |e: std::io::Error| format!("cannot run the system assembler: {e}");
    let triple = target.llvm;
    // An object from an earlier run must not pass for this one's.
    let _ = std::fs::remove_file(object);
    if triple == "x86_64-pc-windows-msvc"
        && target.cc(|v| std::env::var_os(v)).is_none()
        && let Some(mut cmd) = rustc_assembler(triple, false, on_path("clang"), source).map_err(cannot_run)?
    {
        let out = cmd.arg("-o").arg(object).output();
        let _ = std::fs::remove_file(source.with_extension("rs"));
        return assembled(&cmd, out.map_err(cannot_run)?, object);
    }
    let mut cmd = target.command();
    let out = run_object_tool(cmd.arg("-c"), &[source], object).map_err(cannot_run)?;
    assembled(&cmd, out, object)
}

/// A program that does not know the options it is given can ignore them and
/// succeed. Name it here rather than fail later on the missing object.
fn assembled(cmd: &Command, out: std::process::Output, object: &Path) -> Result<std::process::Output, String> {
    if out.status.success() && !object.exists() {
        return Err(format!(
            "the system assembler `{}` succeeded without writing {} ({cmd:?}):\n{}",
            cmd.get_program().display(),
            object.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    Ok(out)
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

/// Whether `cc` runs `cl` or `clang-cl` (`clang-cl-18`), behind any wrappers.
fn is_cl_driver(cc: &std::ffi::OsStr) -> bool {
    let Some(mut cc) = cc.to_str() else { return false };
    loop {
        cc = cc.trim();
        // As in `compiler_command`, a file is one name, spaces included.
        // Windows also finds it without its `.exe`.
        let is_file = Path::new(cc).is_file() || Path::new(&format!("{cc}.exe")).is_file();
        let quote = cc.chars().next().filter(|c| matches!(c, '"' | '\''));
        let quoted = quote.and_then(|q| cc[1..].split_once(q));
        let (program, args) = if is_file {
            (cc, "")
        } else {
            quoted.or_else(|| cc.split_once(char::is_whitespace)).unwrap_or((cc, ""))
        };
        let name = program.rsplit(['/', '\\']).next().unwrap_or(program).to_ascii_lowercase();
        let name = name.strip_suffix(".exe").unwrap_or(&name);
        if !COMPILER_WRAPPERS.contains(&name) || args.is_empty() {
            return name == "cl" || name.strip_prefix("clang-cl").is_some_and(is_version_suffix);
        }
        cc = args;
    }
}

const COMPILER_WRAPPERS: [&str; 3] = ["ccache", "sccache", "distcc"];

/// Nothing, or the `-18` of `clang-18`.
fn is_version_suffix(rest: &str) -> bool {
    rest.is_empty()
        || rest.strip_prefix('-').is_some_and(|v| !v.is_empty() && v.bytes().all(|b| b.is_ascii_digit() || b == b'.'))
}

/// Whether the compiler behind any wrappers is a bare `clang` driver (such as `clang`,
/// `/path/to/clang`, `clang-18`, or `clang++`) rather than a
/// target-prefixed driver (`aarch64-linux-android24-clang`) or GCC.
fn is_clang_driver(cmd: &Command) -> bool {
    let words = std::iter::once(cmd.get_program()).chain(cmd.get_args());
    let Some(lower) = words
        .map_while(|word| Some(Path::new(word).file_stem()?.to_str()?.to_ascii_lowercase()))
        .find(|stem| !COMPILER_WRAPPERS.contains(&stem.as_str()))
    else {
        return false;
    };
    lower.strip_prefix("clang++").or_else(|| lower.strip_prefix("clang")).is_some_and(is_version_suffix)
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
    try_link_cgus(outputs, modules).unwrap_or_else(|e| dcx.fatal(e))
}

fn try_link_cgus(
    outputs: &rustc_session::config::OutputFilenames,
    mut modules: Vec<(String, ForgeModule)>,
) -> Result<(String, ForgeModule), String> {
    let t0 = Instant::now();
    unpack(modules.iter_mut().map(|(_, m)| m));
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
            let object = assemble_text(outputs, &format!("{name}.global"), &mut m)?;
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
    lto_private.dedup();
    asm_syms.sort();
    asm_syms.dedup();
    let asm: Vec<(String, String)> = parts.iter_mut().flat_map(|p| std::mem::take(&mut p.2)).collect();
    let (mut names, parts): (Vec<_>, Vec<_>) = parts.into_iter().map(|p| (p.0, p.1)).unzip();
    let mut module = crate::backend::ir::try_merge_modules(parts)?;
    crate::memory::release_free_pages();
    // Each CGU brought its own copy of the constants it mentions.
    let mut opts = opts.expect("no modules");
    if !crate::env_flag("FORGE_NO_CONST_MERGE") {
        if opts.opt_level != crate::backend::OptLevel::O0 {
            crate::backend::ir::merge_identical_consts_with_statics(&mut module);
        } else {
            crate::backend::ir::merge_identical_consts(&mut module);
        }
    }
    // Every CGU of the crate is in the module: what only they could
    // reference is local now (dead once inlined everywhere, and free to
    // change its calling convention).
    if !crate::env_flag("FORGE_NO_INTERNALIZE") {
        for (i, d) in module.decls.funcs.iter_mut().enumerate() {
            if d.linkage == crate::backend::ir::Linkage::Hidden
                && module.bodies.get(i).is_some_and(|b| b.is_some())
                && private.contains(&d.name)
                && asm_syms.binary_search(&d.name).is_err()
            {
                d.linkage = crate::backend::ir::Linkage::Local;
            }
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
    Ok((names.swap_remove(0), fm))
}

#[test]
fn proc_macros_and_build_scripts_run_during_the_build() {
    use crate::CrateType::{Executable, ProcMacro, Rlib};
    let cargo = |var: &str| var == "CARGO_PKG_NAME";
    let cargo_bin = |var: &str| matches!(var, "CARGO_PKG_NAME" | "CARGO_BIN_NAME");
    let no_cargo = |_: &str| false;
    assert!(runs_during_build(&[ProcMacro], "mac", false, cargo));
    assert!(runs_during_build(&[ProcMacro], "mac", false, no_cargo));
    assert!(runs_during_build(&[Executable], "build_script_build", false, cargo));
    // A program, a test harness and a library, and a file rustc was given.
    assert!(!runs_during_build(&[Executable], "app", false, cargo_bin));
    assert!(!runs_during_build(&[Executable], "build_script_build", false, cargo_bin));
    assert!(!runs_during_build(&[Executable], "build_script_build", true, cargo));
    assert!(!runs_during_build(&[Executable], "build_script_build", false, no_cargo));
    assert!(!runs_during_build(&[Rlib], "build_script_utils", false, cargo));
}

#[test]
fn parse_cgu_cache_mode_values() {
    assert_eq!(parse_cgu_cache_mode(None), CguCacheMode::Off);
    assert_eq!(parse_cgu_cache_mode(Some("")), CguCacheMode::Off);
    assert_eq!(parse_cgu_cache_mode(Some("0")), CguCacheMode::Off);
    assert_eq!(parse_cgu_cache_mode(Some("off")), CguCacheMode::Off);
    assert_eq!(parse_cgu_cache_mode(Some("false")), CguCacheMode::Off);
    assert_eq!(parse_cgu_cache_mode(Some("1")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("true")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("True")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("yes")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("YES")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("on")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("On")), CguCacheMode::On);
    assert_eq!(parse_cgu_cache_mode(Some("verify")), CguCacheMode::Verify);
    assert_eq!(parse_cgu_cache_mode(Some("VERIFY")), CguCacheMode::Verify);
    assert_eq!(parse_cgu_cache_mode(Some("unknown")), CguCacheMode::Off);
}

#[test]
fn verify_mismatch_purges_snapshots_object_and_linked_drop() {
    let dir = std::env::temp_dir().join(format!("forge-verify-purge-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let snapshots = dir.join("0123.bodies");
    let object = dir.join("4567.o");
    let unrelated = [dir.join("0123.o"), dir.join("89ab.bodies"), dir.join("89ab.early")];
    let removed = [
        snapshots.with_extension("early"),
        snapshots.with_extension("bodies"),
        snapshots.with_extension("codegen"),
        object.clone(),
        crate::lto::cache_linked_drop_path(&object),
    ];
    for p in removed.iter().chain(&unrelated) {
        std::fs::write(p, b"x").unwrap();
    }
    let purged = purge_verified_caches(Some(&snapshots), Some(&object));
    assert_eq!(purged, removed.iter().map(|p| p.display().to_string()).collect::<Vec<_>>());
    assert!(removed.iter().all(|p| !p.exists()), "{purged:?}");
    assert!(unrelated.iter().all(|p| p.exists()));
    // A per-CGU cache has no object; a missing file is not an error.
    assert_eq!(purge_verified_caches(Some(&snapshots), None).len(), 3);
    assert!(purge_verified_caches(None, None).is_empty());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cgu_body_cache_key_distinguishes_every_option() {
    use crate::backend::{CompileOptions, FramePointers, InlinePolicy, OptLevel, TlsModel};
    let make_base = || {
        let mut opts = CompileOptions {
            triple: "aarch64-apple-darwin".into(),
            opt_level: OptLevel::O1,
            verify: false,
            threads: 0,
            function_sections: true,
            section_groups: false,
            import_redirects: Vec::new(),
            private_statics: Vec::new(),
            inline_policy: InlinePolicy::Default,
            system_alloc: None,
            forge_alloc: None,
            tls: Default::default(),
            eager_binding: false,
            frame_pointers: FramePointers::NonLeaf,
            disable_redzone: false,
            static_reloc: false,
            no_unique_section_names: false,
            fold_identical: true,
            share_bodies: false,
            pgo: Default::default(),
            fast_o0: false,
            relocatable_jump_tables: false,
            unwind_info: true,
            ir_payload: None,
        };
        opts.tls.model = TlsModel::GeneralDynamic;
        let mut fm = ForgeModule::new(crate::backend::ir::Module::new(), opts);
        fm.stable_crate_id = 0x0123_4567_89ab_cdef;
        fm.debuginfo = 0;
        fm
    };
    let base_fm = make_base();
    let base = cgu_body_cache_key(b"cache-id-1", &base_fm, "cgu.0");
    assert_eq!(base.len(), 64);
    assert_eq!(base, cgu_body_cache_key(b"cache-id-1", &base_fm, "cgu.0"));
    assert_ne!(base, cgu_body_cache_key(b"cache-id-2", &base_fm, "cgu.0"));
    assert_ne!(base, cgu_body_cache_key(b"cache-id-1", &base_fm, "cgu.1"));

    type Mutation = (&'static str, fn(&mut ForgeModule));
    let mutations: &[Mutation] = &[
        ("triple", |m| m.opts.triple = "x86_64-unknown-linux-gnu".into()),
        ("stable_crate_id", |m| m.stable_crate_id ^= 1),
        ("opt_level", |m| m.opts.opt_level = OptLevel::O2),
        ("opt_level_o0", |m| m.opts.opt_level = OptLevel::O0),
        ("fast_o0", |m| m.opts.fast_o0 = true),
        ("inline_policy", |m| m.opts.inline_policy = InlinePolicy::Size),
        ("whole_program_speed", |m| m.opts.inline_policy = InlinePolicy::WholeProgramSpeed),
        ("whole_crate", |m| m.whole_crate = true),
        ("debuginfo", |m| m.debuginfo = 4),
        ("target_cpu", |m| m.target_cpu = "native".into()),
        ("target_feature", |m| m.target_feature = "+crc".into()),
        ("decls.debug", |m| m.module.decls.debug = Some(Default::default())),
        ("decls.unwind", |m| m.module.decls.unwind = true),
        ("decls.no_builtins", |m| m.module.decls.no_builtins = true),
        ("eager_binding", |m| m.opts.eager_binding = !m.opts.eager_binding),
        ("tls.shared", |m| m.opts.tls.shared = !m.opts.tls.shared),
        ("tls.local_definitions", |m| m.opts.tls.local_definitions = !m.opts.tls.local_definitions),
        ("tls.model", |m| m.opts.tls.model = TlsModel::InitialExec),
        ("frame_pointers", |m| m.opts.frame_pointers = FramePointers::Always),
        ("disable_redzone", |m| m.opts.disable_redzone = true),
        ("static_reloc", |m| m.opts.static_reloc = true),
        ("relocatable_jump_tables", |m| m.opts.relocatable_jump_tables = true),
        ("function_sections", |m| m.opts.function_sections = false),
        ("section_groups", |m| m.opts.section_groups = true),
        ("no_unique_section_names", |m| m.opts.no_unique_section_names = true),
        ("fold_identical", |m| m.opts.fold_identical = false),
        ("share_bodies", |m| m.opts.share_bodies = true),
        ("verify", |m| m.opts.verify = true),
        ("unwind_info", |m| m.opts.unwind_info = false),
        ("forge_alloc", |m| {
            m.opts.forge_alloc = Some(crate::backend::ForgeAlloc {
                names: ["a", "z", "d", "r"].map(str::to_owned),
                layout_id: forge_allocator_core::LAYOUT_ID,
                allow_redirect: true,
                allow_fast_path: true,
            });
        }),
    ];
    for (label, mutate) in mutations {
        let mut fm = make_base();
        mutate(&mut fm);
        let key = cgu_body_cache_key(b"cache-id-1", &fm, "cgu.0");
        assert_ne!(base, key, "mutating {label} must change per-CGU cache scope key");
    }
    let mut fm_full = make_base();
    fm_full.opts.forge_alloc = Some(crate::backend::ForgeAlloc {
        names: ["a", "z", "d", "r"].map(str::to_owned),
        layout_id: forge_allocator_core::LAYOUT_ID,
        allow_redirect: true,
        allow_fast_path: true,
    });
    let mut fm_no_fast = make_base();
    fm_no_fast.opts.forge_alloc = Some(crate::backend::ForgeAlloc {
        names: ["a", "z", "d", "r"].map(str::to_owned),
        layout_id: forge_allocator_core::LAYOUT_ID,
        allow_redirect: true,
        allow_fast_path: false,
    });
    let mut fm_hardened = make_base();
    fm_hardened.opts.forge_alloc = Some(crate::backend::ForgeAlloc {
        names: ["a", "z", "d", "r"].map(str::to_owned),
        layout_id: forge_allocator_core::LAYOUT_ID_HARDENED,
        allow_redirect: true,
        allow_fast_path: false,
    });
    assert_ne!(
        cgu_body_cache_key(b"cache-id-1", &fm_full, "cgu.0"),
        cgu_body_cache_key(b"cache-id-1", &fm_no_fast, "cgu.0"),
        "forge_alloc fast-path switch must change per-CGU cache scope key"
    );
    assert_ne!(
        cgu_body_cache_key(b"cache-id-1", &fm_no_fast, "cgu.0"),
        cgu_body_cache_key(b"cache-id-1", &fm_hardened, "cgu.0"),
        "forge-hardened layout_id must change per-CGU cache scope key"
    );
}

/// The whole-program snapshots are keyed by compiler, mode, target, crate
/// and options, not by the program's modules: an edit to the module (or to
/// a dependency) keeps the snapshot file, whose per-function keys decide.
#[test]
fn whole_program_body_cache_key_ignores_module_contents_and_covers_options() {
    use crate::backend::{CompileOptions, FramePointers, InlinePolicy, OptLevel, TlsModel};
    let make_base = || {
        let opts = CompileOptions { triple: "x86_64-unknown-linux-gnu".into(), opt_level: OptLevel::O3, ..Default::default() };
        let mut fm = ForgeModule::new(crate::backend::ir::Module::new(), opts);
        fm.stable_crate_id = 0x0123_4567_89ab_cdef;
        fm
    };
    let key = |fm: &ForgeModule| whole_program_body_cache_key(fm, "main.0", b"cache-id-1", b"1");
    let base = key(&make_base());
    let mut edited = make_base();
    let f = edited.module.declare_func("new_fn", Default::default(), crate::backend::ir::Linkage::Export);
    edited.module.define_func(f, crate::backend::ir::Function::new("new_fn".to_string(), Default::default()));
    edited.module.decls.whole_program = true;
    assert_eq!(base, key(&edited), "module contents must not enter the snapshot key");
    assert_ne!(base, whole_program_body_cache_key(&make_base(), "main.0", b"cache-id-2", b"1"));
    assert_ne!(base, whole_program_body_cache_key(&make_base(), "main.0", b"cache-id-1", b"0"));
    assert_ne!(base, whole_program_body_cache_key(&make_base(), "other.0", b"cache-id-1", b"1"));
    type Mutation = (&'static str, fn(&mut ForgeModule));
    let mutations: &[Mutation] = &[
        ("triple", |m| m.opts.triple = "aarch64-apple-darwin".into()),
        ("stable_crate_id", |m| m.stable_crate_id ^= 1),
        ("opt_level", |m| m.opts.opt_level = OptLevel::O2),
        ("inline_policy", |m| m.opts.inline_policy = InlinePolicy::Size),
        ("tls.model", |m| m.opts.tls.model = TlsModel::InitialExec),
        ("frame_pointers", |m| m.opts.frame_pointers = FramePointers::Always),
        ("disable_redzone", |m| m.opts.disable_redzone = true),
        ("static_reloc", |m| m.opts.static_reloc = true),
        ("relocatable_jump_tables", |m| m.opts.relocatable_jump_tables = !m.opts.relocatable_jump_tables),
        ("unwind_info", |m| m.opts.unwind_info = !m.opts.unwind_info),
        ("function_sections", |m| m.opts.function_sections = !m.opts.function_sections),
        ("verify", |m| m.opts.verify = !m.opts.verify),
        ("private_statics", |m| m.opts.private_statics.push("S".into())),
    ];
    for (label, mutate) in mutations {
        let mut fm = make_base();
        mutate(&mut fm);
        assert_ne!(base, key(&fm), "mutating {label} must change the whole-program snapshot key");
    }
}

#[test]
fn prune_body_cache_dir_keeps_newest_generations_and_the_current_one() {
    use std::time::{Duration, SystemTime};
    let dir = std::env::temp_dir().join(format!("forge-prune-bodies-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let now = SystemTime::now();
    let put = |name: &str, len: usize, age_secs: u64| {
        let path = dir.join(name);
        std::fs::write(&path, vec![0u8; len]).unwrap();
        std::fs::File::options().write(true).open(&path).unwrap().set_modified(now - Duration::from_secs(age_secs)).unwrap();
    };
    // Generations a (newest) .. d (oldest); `cur` is old but in use.
    for (stem, age) in [("a", 10), ("b", 20), ("c", 30), ("d", 40), ("cur", 1000)] {
        for ext in ["early", "bodies", "codegen"] {
            put(&format!("{stem}.{ext}"), 100, age);
        }
    }
    put("a.tmp1-0", 10, 10);
    put("b.tmp2-0", 10, 2 * 60 * 60);
    put("unrelated.txt", 10, 5000);
    let exists = |name: &str| dir.join(name).exists();
    prune_body_cache_dir_now(&dir, "cur", 3, u64::MAX, now);
    assert!(exists("a.bodies") && exists("b.codegen") && exists("cur.early"));
    assert!(!exists("c.bodies") && !exists("c.early") && !exists("d.codegen"), "older generations past the count go");
    assert!(exists("a.tmp1-0"), "a fresh temporary file may be a write in progress");
    assert!(!exists("b.tmp2-0"), "a stale temporary file goes");
    assert!(exists("unrelated.txt"));
    // The byte cap: 600 bytes hold `cur` and one other generation.
    prune_body_cache_dir_now(&dir, "cur", 64, 600, now);
    assert!(exists("a.bodies") && exists("cur.bodies"));
    assert!(!exists("b.bodies"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn msvc_assembly_uses_a_targeted_clang_driver() {
    let triple = "x86_64-pc-windows-msvc";
    for (cc, program) in [(None, "clang"), (Some("custom-clang".into()), "custom-clang")] {
        let cmd = assembler_command(triple, cc);
        assert_eq!(cmd.get_program(), program);
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", triple]);
    }
}

#[test]
fn msvc_assembly_ignores_cl_drivers() {
    let msvc = AssemblerTarget { rust: "x86_64-pc-windows-msvc", llvm: "x86_64-pc-windows-msvc" };
    let dir = std::env::temp_dir().join(format!("forge msvc cc {}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let file = |name: &str| {
        let path = dir.join(name);
        std::fs::File::create(&path).unwrap();
        path.into_os_string().into_string().unwrap()
    };
    // Paths with spaces, as Visual Studio has them.
    let (cl, clang_cl, clang) = (file("cl.exe"), file("clang-cl.exe"), file("clang.exe"));

    let ignored = [
        "cl", "cl.exe", "CL.EXE", " cl.exe /nologo", "clang-cl", "clang-cl.exe", "clang-cl-18",
        "sccache cl", "sccache.exe cl.exe", "ccache clang-cl", "ccache sccache cl", r"C:\tools\sccache.exe cl",
        r"C:\VC\bin\Hostx64\x64\cl.exe", "/opt/llvm/bin/clang-cl",
        r#""C:\Program Files\VC\bin\cl.exe" /nologo"#, r#"sccache "C:\Program Files\LLVM\bin\clang-cl.exe""#,
    ];
    let ignored = ignored.map(String::from).into_iter().chain([
        cl.clone(), cl.strip_suffix(".exe").unwrap().into(), clang_cl.clone(),
        format!("sccache {cl}"), format!("ccache \"{clang_cl}\""),
    ]);
    for cc in ignored {
        for key in ["CC_x86_64-pc-windows-msvc", "CC_x86_64_pc_windows_msvc", "CC"] {
            assert_eq!(msvc.cc(env_lookup(&[(key, &cc)])), None, "{key}={cc}");
        }
        // The choice is then the one made without a compiler, not another variable's.
        assert_eq!(msvc.cc(env_lookup(&[("CC_x86_64_pc_windows_msvc", &cc), ("CC", "gcc")])), None, "{cc}");
        // MinGW and the others keep what they are given.
        let gnu = AssemblerTarget { rust: "x86_64-pc-windows-gnu", llvm: "x86_64-pc-windows-gnu" };
        assert_eq!(gnu.cc(env_lookup(&[("CC", &cc)])), Some(OsString::from(&cc)));
    }

    let kept = [
        "clang", "clang.exe", "clang-18", "custom-clang", "sccache clang", "ccache custom-clang", "clang -v cl",
        "my-cl", "clang-cl-wrapper", "sccache", "gcc",
    ];
    for cc in kept.map(String::from).into_iter().chain([clang.clone(), format!("sccache \"{clang}\"")]) {
        let kept = msvc.cc(env_lookup(&[("CC_x86_64_pc_windows_msvc", &cc)]));
        assert_eq!(kept, Some(OsString::from(&cc)));
    }
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn an_assembler_that_writes_no_object_is_named() {
    let object = std::env::temp_dir().join(format!("forge-no-object-{}.o", std::process::id()));
    let _ = std::fs::remove_file(&object);
    let mut cmd = Command::new("sccache");
    cmd.args(["my-cc", "-c"]);
    let success = || std::process::Output {
        status: Default::default(),
        stdout: Vec::new(),
        stderr: b"warning: ignoring unknown option '-c'".to_vec(),
    };
    let error = assembled(&cmd, success(), &object).unwrap_err();
    for part in ["`sccache` succeeded without writing", "my-cc", "ignoring unknown option", &object.display().to_string()] {
        assert!(error.contains(part), "{part}: {error}");
    }
    std::fs::write(&object, "").unwrap();
    assert!(assembled(&cmd, success(), &object).is_ok());
    std::fs::remove_file(&object).unwrap();
}

#[test]
fn msvc_assembly_without_clang_falls_back_to_rustc() {
    let rel_src = Path::new("dir").join("m.asm.s");
    let abs_src = std::env::temp_dir().join("dir").join("m.asm.s");
    let msvc = "x86_64-pc-windows-msvc";
    let expected_stub = "#![no_std]\ncore::arch::global_asm!(include_str!(\"m.asm.s\"), options(att_syntax, raw));\n";
    // A C compiler set or clang on PATH keeps the clang driver; other targets never use rustc.
    assert!(rustc_assembler(msvc, true, false, &rel_src).unwrap().is_none());
    assert!(rustc_assembler(msvc, false, true, &rel_src).unwrap().is_none());
    assert!(rustc_assembler("x86_64-pc-windows-gnu", false, false, &rel_src).unwrap().is_none());
    // Both relative and absolute source paths resolve via the sibling filename.
    for src in [&rel_src, &abs_src] {
        let stub = rustc_assembly_stub(src);
        assert!(!stub.contains("dir"), "{stub}");
        assert_eq!(stub, expected_stub);
    }
    // Only a rustc executable triggers the fallback, writing the stub next to `source`.
    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-msvc-rustc-asm-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();
    let src = dir.0.join("m.asm.s");
    let stub_path = dir.0.join("m.asm.rs");
    assert!(rustc_assembler_with(msvc, false, false, Path::new("/usr/bin/cargo"), &src).unwrap().is_none());
    assert!(!stub_path.exists());
    let rustc = Path::new("/toolchain/bin/rustc");
    let cmd = rustc_assembler_with(msvc, false, false, rustc, &src).unwrap().expect("expected rustc fallback");
    assert_eq!(cmd.get_program(), rustc);
    let args: Vec<_> = cmd.get_args().collect();
    assert_eq!(
        args,
        [
            std::ffi::OsStr::new("--crate-type=lib"),
            std::ffi::OsStr::new("--emit=obj"),
            std::ffi::OsStr::new("--crate-name=forge_asm"),
            std::ffi::OsStr::new("-Cpanic=abort"),
            std::ffi::OsStr::new("--cap-lints=allow"),
            std::ffi::OsStr::new("--target"),
            std::ffi::OsStr::new(msvc),
            stub_path.as_os_str(),
        ]
    );
    assert_eq!(std::fs::read_to_string(&stub_path).unwrap(), expected_stub);
}

#[cfg(test)]
fn env_lookup<'a>(set: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<OsString> + 'a {
    move |name: &str| set.iter().find(|(k, _)| *k == name).map(|(_, v)| OsString::from(v))
}

#[test]
fn darwin_assembly_selects_cc_by_rust_target_and_passes_the_deployment_target() {
    // MACOSX_DEPLOYMENT_TARGET=13.0 only affects the LLVM target.
    for (rust, llvm, key) in [
        ("aarch64-apple-darwin", "arm64-apple-macosx13.0.0", "CC_aarch64_apple_darwin"),
        ("x86_64-apple-darwin", "x86_64-apple-macosx13.0.0", "CC_x86_64_apple_darwin"),
    ] {
        let target = AssemblerTarget { rust, llvm };
        let cc = target.cc(env_lookup(&[(key, "clang"), ("CC", "missing-cc")]));
        let cmd = assembler_command(llvm, cc);
        assert_eq!(cmd.get_program(), "clang");
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", llvm]);
    }
}

#[test]
fn assembler_prefers_rust_cc_names_then_llvm_names_then_generic_cc() {
    let target = AssemblerTarget { rust: "aarch64-apple-darwin", llvm: "arm64-apple-macosx13.0.0" };
    let env = [
        ("CC_aarch64-apple-darwin", "rust-cc"),
        ("CC_aarch64_apple_darwin", "rust-underscore-cc"),
        ("CC_arm64-apple-macosx13.0.0", "llvm-cc"),
        ("CC_arm64_apple_macosx13.0.0", "llvm-underscore-cc"),
        ("TARGET_CC", "cross-cc"),
        ("CC", "generic-cc"),
    ];
    for (i, &(key, expected)) in env.iter().enumerate() {
        if key == "TARGET_CC" && !is_cross(target.llvm) {
            continue;
        }
        assert_eq!(target.cc(env_lookup(&env[i..])), Some(expected.into()), "{key}");
    }
    assert_eq!(target.cc(env_lookup(&[])), None);
    let blank = [
        ("CC_aarch64-apple-darwin", " \t"),
        ("CC_aarch64_apple_darwin", ""),
        ("CC_arm64-apple-macosx13.0.0", " \n"),
        ("TARGET_CC", " "),
        ("CC", "clang -v"),
    ];
    let cmd = assembler_command(target.llvm, target.cc(env_lookup(&blank)));
    assert_eq!(cmd.get_program(), "clang");
    assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-v", "-target", target.llvm]);
    assert_eq!(target.cc(env_lookup(&[("CC", "  ")])), None);

    let linux = AssemblerTarget { rust: "x86_64-unikraft-linux-musl", llvm: "x86_64-unknown-linux-musl" };
    let env = [("CC_x86_64_unikraft_linux_musl", "unikraft-cc"), ("CC_x86_64_unknown_linux_musl", "linux-cc")];
    assert_eq!(linux.cc(env_lookup(&env)), Some("unikraft-cc".into()));
}

#[test]
fn assembler_preserves_an_existing_cc_path_with_spaces() {
    let path = std::env::temp_dir().join(format!("forge test cc {}", std::process::id()));
    std::fs::File::create_new(&path).unwrap();
    let cmd = assembler_command("aarch64-apple-darwin", Some(path.clone().into_os_string()));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(cmd.get_program(), path);
    assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", "aarch64-apple-darwin"]);
}

#[test]
fn assembler_prefers_rust_cflags_then_llvm_cflags() {
    let target = AssemblerTarget { rust: "aarch64-apple-darwin", llvm: "arm64-apple-macosx13.0.0" };
    let env = [
        ("CFLAGS_aarch64-apple-darwin", "--target=arm64-apple-macosx14.0"),
        ("CFLAGS_aarch64_apple_darwin", "-target arm64-apple-macosx13.0"),
        ("CFLAGS_arm64-apple-macosx13.0.0", "--target=arm64-apple-macosx12.0"),
        ("CFLAGS_arm64_apple_macosx13.0.0", "-target arm64-apple-macosx11.0"),
    ];
    for (i, version) in [14, 13, 12, 11].into_iter().enumerate() {
        let expected = format!("arm64-apple-macosx{version}.0");
        assert_eq!(target.cflags_target(env_lookup(&env[i..])), Some(expected));
    }
}

#[test]
fn cross_assembly_looks_through_compiler_wrappers() {
    let triple = "aarch64-linux-android";
    for wrapper in ["ccache", "/usr/bin/sccache", "distcc.exe"] {
        let cmd = assembler_command(triple, Some(format!("{wrapper} clang -v").into()));
        assert_eq!(cmd.get_program(), wrapper);
        assert!(is_clang_driver(&cmd));
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["clang", "-v", "-target", triple]);
    }
    for cc in ["ccache gcc", "ccache aarch64-linux-android24-clang", "gcc -o clang"] {
        let cmd = assembler_command(triple, Some(cc.into()));
        assert!(!is_clang_driver(&cmd));
        assert!(!cmd.get_args().any(|arg| arg == "-target"));
    }
}

#[test]
fn cross_assembly_uses_the_targets_c_compiler() {
    let host = format!("{}-unknown-{}-gnu", std::env::consts::ARCH, std::env::consts::OS);
    let cross = if std::env::consts::ARCH == "aarch64" { "x86_64-unknown-linux-musl" } else { "aarch64-unknown-linux-musl" };
    assert!(!is_cross(&host));
    assert!(is_cross(cross));
    let underscored = format!("CC_{}", cross.replace('-', "_"));
    let cc = |triple: &str, set: &[(&str, &str)]| {
        AssemblerTarget { rust: triple, llvm: triple }.cc(env_lookup(set))
    };
    assert_eq!(cc(cross, &[("CC", "host-cc")]), Some("host-cc".into()));
    assert_eq!(cc(cross, &[("CC", "host-cc"), ("TARGET_CC", "t-cc")]), Some("t-cc".into()));
    assert_eq!(cc(cross, &[("TARGET_CC", "t-cc"), (&underscored, "u-cc")]), Some("u-cc".into()));
    // TARGET_CC only applies when cross compiling.
    assert_eq!(cc(&host, &[("TARGET_CC", "t-cc"), ("CC", "host-cc")]), Some("host-cc".into()));
    // An explicit non-Apple compiler is used as is (never passed `-target`, even on macOS hosts).
    let cmd = assembler_command(cross, Some("my-cc".into()));
    assert_eq!(cmd.get_program(), "my-cc");
    assert_eq!(cmd.get_args().count(), 0);
    let gcc = assembler_command("x86_64-unknown-linux-musl", Some("x86_64-linux-musl-gcc".into()));
    assert_eq!(gcc.get_program(), "x86_64-linux-musl-gcc");
    assert_eq!(gcc.get_args().count(), 0);
    // Apple targets still pass `-target`.
    let apple = assembler_command("aarch64-apple-darwin", None);
    assert_eq!(apple.get_args().collect::<Vec<_>>(), ["-target", "aarch64-apple-darwin"]);
}

#[test]
fn cross_assembly_with_clang_and_android_cflags_passes_target() {
    let android = "aarch64-linux-android";
    assert!(is_cross(android));

    // cargo-ndk style: bare NDK clang in CC_<triple> with API-qualified --target in CFLAGS_<triple>.
    let ndk_clang = "/opt/ndk/toolchains/llvm/prebuilt/darwin-x86_64/bin/clang";
    let env = [
        ("CC_aarch64-linux-android", ndk_clang),
        ("CFLAGS_aarch64-linux-android", "--target=aarch64-linux-android24 -D__ANDROID_API__=24"),
    ];
    let target = AssemblerTarget { rust: android, llvm: android };
    let cc = target.cc(env_lookup(&env));
    let cflags_target = target.cflags_target(env_lookup(&env));
    assert_eq!(cc, Some(OsString::from(ndk_clang)));
    assert_eq!(cflags_target.as_deref(), Some("aarch64-linux-android24"));
    let cmd = assembler_command_with_target(android, cc, cflags_target.as_deref());
    assert_eq!(cmd.get_program(), ndk_clang);
    assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", "aarch64-linux-android24"]);

    // Underscored CFLAGS_<triple> with separate `-target <triple>` and quoted flags.
    let env_underscored = [
        ("CC_aarch64_linux_android", ndk_clang),
        ("CFLAGS_aarch64_linux_android", "-DMSG=\"hello world\" -target aarch64-linux-android28"),
    ];
    let cflags_target = target.cflags_target(env_lookup(&env_underscored));
    assert_eq!(cflags_target.as_deref(), Some("aarch64-linux-android28"));
    let cmd = assembler_command_with_target(android, target.cc(env_lookup(&env_underscored)), cflags_target.as_deref());
    assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", "aarch64-linux-android28"]);

    // Bare `clang` / `clang-18` without CFLAGS passes `-target <triple>` for cross targets.
    for clang in [ndk_clang, "clang", "clang-18", "clang++", "/usr/bin/clang-19.1", "clang.exe"] {
        let cmd = assembler_command(android, Some(clang.into()));
        assert!(is_clang_driver(&cmd), "{clang}");
        assert_eq!(cmd.get_program(), clang);
        assert_eq!(cmd.get_args().collect::<Vec<_>>(), ["-target", android], "{clang}");
    }

    // Target-prefixed NDK clang wrapper keeps its built-in API target when CFLAGS has no --target.
    let prefixed = "/opt/ndk/bin/aarch64-linux-android24-clang";
    let cmd = assembler_command(android, Some(prefixed.into()));
    assert!(!is_clang_driver(&cmd));
    assert_eq!(cmd.get_program(), prefixed);
    assert_eq!(cmd.get_args().count(), 0);

    // Non-clang compilers (gcc, cc, clang-cl) are not treated as bare clang drivers.
    for other in ["gcc", "aarch64-linux-gnu-gcc", "cc", "clang-cl", "my-cc"] {
        assert!(!is_clang_driver(&Command::new(other)), "{other}");
    }
}

#[test]
fn whole_program_keys_follow_the_export_contract() {
    use crate::lto::{Exports, Role};
    let m = crate::backend::ir::parse::parse_module("func @f() -> i64 export {\nblock0:\n  v0 = iconst.i64 1\n  return v0\n}\n").unwrap();
    let role = |exports: Option<Exports>, opaque_crates: usize| -> &'static Role {
        let is_dylib = exports.as_ref().is_some_and(|e| e.dylib_export_count().is_some());
        Box::leak(Box::new(Role::Link { paths: Vec::new(), helpers: Vec::new(), localize_statics: false, exports, opaque_crates, is_dylib }))
    };
    let dylib_role = |exports: Option<&[&str]>| -> &'static Role {
        role(exports.map(|e| Exports::new(e.iter().map(|s| s.to_string()))), 0)
    };
    let key = |lto: &'static Role| {
        let mut fm = ForgeModule::new(m.clone(), crate::backend::CompileOptions::default());
        fm.lto = lto;
        whole_program_key(&fm, "cgu", b"compiler", b"1")
    };
    let exe = key(dylib_role(None)).unwrap();
    let dylib = key(dylib_role(Some(&["f"]))).unwrap();
    assert_eq!(key(dylib_role(None)).unwrap(), exe);
    // The same module under a dylib's contract is another program.
    assert_ne!(exe, dylib);
    // The contract is a set: its order and repeats do not matter.
    assert_eq!(key(dylib_role(Some(&["f", "f"]))).unwrap(), dylib);
    assert_eq!(key(dylib_role(Some(&["g", "f"]))).unwrap(), key(dylib_role(Some(&["f", "g"]))).unwrap());
    assert_ne!(key(dylib_role(Some(&["f", "g"]))).unwrap(), dylib);
    // An empty contract is still a dylib's.
    assert_ne!(key(dylib_role(Some(&[]))).unwrap(), exe);
    // Filtering a dylib contract with `FORGE_DYLIB_EXPORTS` changes the key
    // (even when the matched symbol names happen to be identical).
    let filter_a = crate::lto::DylibExportFilter::parse("f").unwrap().unwrap();
    let filter_b = crate::lto::DylibExportFilter::parse("f*").unwrap().unwrap();
    let filtered_a = key(role(Some(Exports::new(["f".to_string(), "g".to_string()]).filter_with(filter_a)), 0)).unwrap();
    let filtered_b = key(role(Some(Exports::new(["f".to_string(), "g".to_string()]).filter_with(filter_b)), 0)).unwrap();
    assert_ne!(filtered_a, dylib);
    assert_ne!(filtered_a, filtered_b);
    // Opaque boundary pins change the executable's cache key too, and follow
    // set semantics regardless of order or duplicates.
    let opaque = key(role(Some(Exports::opaque_boundary(["f".to_string()])), 1)).unwrap();
    assert_ne!(exe, opaque);
    assert_eq!(opaque, key(role(Some(Exports::opaque_boundary(["f".to_string(), "f".to_string()])), 1)).unwrap());
    assert_ne!(opaque, key(role(Some(Exports::opaque_boundary(["f".to_string(), "g".to_string()])), 1)).unwrap());
    assert!(key(&Role::None).is_none());

    // PGO mode and profile content hash must distinguish LTO cache keys so plain,
    // instrumented, and profile-optimized objects never collide.
    let pgo_key = |pgo: crate::backend::PgoMode| {
        let opts = crate::backend::CompileOptions { pgo, ..Default::default() };
        let mut fm = ForgeModule::new(m.clone(), opts);
        fm.lto = dylib_role(None);
        whole_program_key(&fm, "cgu", b"compiler", b"1").unwrap()
    };
    let k_off = pgo_key(crate::backend::PgoMode::Off);
    let k_gen = pgo_key(crate::backend::PgoMode::Gen { output_path: "/tmp/pgo".into(), atomic: false });
    let k_gen_atomic = pgo_key(crate::backend::PgoMode::Gen { output_path: "/tmp/pgo".into(), atomic: true });
    let p1 = std::sync::Arc::new(crate::backend::ir::pgo::PgoProfile::from_entries(vec![
        crate::backend::ir::pgo::FuncProfile { name: "f".into(), cfg_hash: 1, num_blocks: 1, num_counters: 1, counters: vec![10] },
    ]));
    let p2 = std::sync::Arc::new(crate::backend::ir::pgo::PgoProfile::from_entries(vec![
        crate::backend::ir::pgo::FuncProfile { name: "f".into(), cfg_hash: 1, num_blocks: 1, num_counters: 1, counters: vec![20] },
    ]));
    let k_use1 = pgo_key(crate::backend::PgoMode::Use(p1));
    let k_use2 = pgo_key(crate::backend::PgoMode::Use(p2));
    assert_eq!(k_off, exe);
    assert_ne!(k_off, k_gen);
    assert_ne!(k_gen, k_gen_atomic);
    assert_ne!(k_off, k_use1);
    assert_ne!(k_gen, k_use1);
    assert_ne!(k_use1, k_use2);
}

/// Compiling a heap-allocating executable with `-C prefer-dynamic` links
/// dynamically against `libstd` (whose allocator shim exports `__rust_alloc`
/// etc. while keeping `__rdl_alloc` hidden on ELF). The executable must keep
/// calling `__rust_*` instead of redirecting to `__rdl_*`, and link and run
/// cleanly at both `-O0` and `-O2`.
#[test]
fn prefer_dynamic_executable_uses_dylib_allocator_shim() {
    use object::{Object as _, ObjectSymbol as _};
    use std::process::Command;

    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let plugin = std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file())
        })
        .or_else(|| {
            let p = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target-plugin/release")
                .join(lib_name);
            p.is_file().then_some(p)
        });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };

    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let libdir_out = Command::new(&rustc).args(["--print", "target-libdir"]).output().unwrap();
    assert!(libdir_out.status.success(), "rustc --print target-libdir failed");
    let target_libdir = PathBuf::from(String::from_utf8_lossy(&libdir_out.stdout).trim());
    let has_dynamic_std = std::fs::read_dir(&target_libdir).ok().is_some_and(|entries| {
        entries.flatten().any(|e| {
            let name = e.file_name();
            let Some(name) = name.to_str() else { return false };
            if cfg!(target_os = "windows") {
                name.starts_with("std-") && name.ends_with(".dll")
            } else if cfg!(target_os = "macos") {
                name.starts_with("libstd-") && name.ends_with(".dylib")
            } else {
                name.starts_with("libstd-") && name.ends_with(".so")
            }
        })
    });
    if !has_dynamic_std {
        eprintln!("skipped: no dynamic libstd in {}", target_libdir.display());
        return;
    }

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-prefer-dynamic-alloc-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();

    let rs_path = dir.0.join("alloc_dyn.rs");
    std::fs::write(
        &rs_path,
        r#"
use std::hint::black_box;

fn main() {
    let mut v: Vec<u64> = Vec::with_capacity(black_box(4));
    for i in 1..=black_box(16u64) {
        v.push(i);
    }
    let zeros = vec![0u8; black_box(64)];
    let mut s = String::from("sum=");
    let sum: u64 = v.iter().sum();
    s.push_str(&sum.to_string());
    let boxed = Box::new((s, zeros.len()));
    println!("{}:{}", boxed.0, boxed.1);
}
"#,
    )
    .unwrap();

    for opt in ["0", "2"] {
        let out_dir = dir.0.join(format!("o{opt}"));
        std::fs::create_dir_all(&out_dir).unwrap();
        let compile = Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "--edition=2024",
                "--crate-name=alloc_dyn",
                "-Cprefer-dynamic",
                "-Ccodegen-units=1",
                "--emit=obj,link",
            ])
            .arg(format!("-Copt-level={opt}"))
            .arg(&rs_path)
            .arg("--out-dir")
            .arg(&out_dir)
            .output()
            .unwrap();
        assert!(
            compile.status.success(),
            "rustc -Cprefer-dynamic -O{opt} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&compile.stdout),
            String::from_utf8_lossy(&compile.stderr),
        );

        let obj_path = {
            let o = out_dir.join("alloc_dyn.o");
            if o.is_file() { o } else { out_dir.join("alloc_dyn.obj") }
        };
        let obj_bytes = std::fs::read(&obj_path).unwrap();
        let obj = object::File::parse(obj_bytes.as_slice()).unwrap();
        for sym in obj.symbols() {
            let Ok(name) = sym.name() else { continue };
            for forbidden in ["__rdl_alloc", "__rdl_alloc_zeroed", "__rdl_dealloc", "__rdl_realloc"] {
                assert!(
                    !name.contains(forbidden),
                    "object for -Cprefer-dynamic -O{opt} must not reference `{forbidden}` (found `{name}`)"
                );
            }
        }

        let bin_name = if cfg!(target_os = "windows") { "alloc_dyn.exe" } else { "alloc_dyn" };
        let bin_path = out_dir.join(bin_name);
        let mut run = Command::new(&bin_path);
        if cfg!(target_os = "windows") {
            let mut paths = vec![target_libdir.clone()];
            if let Some(existing) = std::env::var_os("PATH") {
                paths.extend(std::env::split_paths(&existing));
            }
            run.env("PATH", std::env::join_paths(paths).unwrap());
        } else if cfg!(target_os = "macos") {
            run.env("DYLD_LIBRARY_PATH", &target_libdir);
        } else {
            run.env("LD_LIBRARY_PATH", &target_libdir);
        }
        let out = run.output().unwrap();
        assert!(
            out.status.success(),
            "running -Cprefer-dynamic -O{opt} binary failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "sum=136:64");
    }
}

/// `-Zfunction-sections=no` reaches the object writer: a crate's object
/// holds one `.text` section instead of one per function, and the merged
/// code still links and runs.
#[test]
fn function_sections_disabled_shares_the_text_section() {
    use std::process::Command;

    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };
    if cfg!(target_os = "macos") {
        // Mach-O functions share one `__text` (subsections via symbols) with
        // or without the flag: there is no per-function section to split.
        eprintln!("skipped: function sections are a no-op on Mach-O");
        return;
    }
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-function-sections-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();
    let rs_path = dir.0.join("function_sections.rs");
    std::fs::write(
        &rs_path,
        r#"
#[inline(never)]
#[no_mangle]
pub fn alpha(x: u64) -> u64 {
    x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17) ^ 0xdead_beef
}
#[inline(never)]
#[no_mangle]
pub fn beta(x: u64) -> u64 {
    x.wrapping_mul(0x94d049bb133111eb).rotate_left(31) + 7
}

fn main() {
    println!("{} {}", alpha(2), beta(3));
}
"#,
    )
    .unwrap();

    // The object's text sections, for a compile with `flag` and `emit`.
    let compile = |flag: Option<&str>, emit: &str, out: &std::path::Path| {
        let mut cmd = Command::new(&rustc);
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-name=function_sections", "-Copt-level=2", "-Ccodegen-units=1"])
            .arg(format!("--emit={emit}"))
            .arg(&rs_path)
            .arg("-o")
            .arg(out);
        if let Some(flag) = flag {
            cmd.arg(flag);
        }
        let compile = cmd.output().unwrap();
        assert!(
            compile.status.success(),
            "rustc {flag:?} --emit={emit} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&compile.stdout),
            String::from_utf8_lossy(&compile.stderr),
        );
    };
    let text_sections = |path: &std::path::Path| -> Vec<String> {
        use object::{Object as _, ObjectSection as _};
        let bytes = std::fs::read(path).unwrap();
        let file = object::File::parse(&*bytes).unwrap();
        file.sections()
            .filter_map(|s| s.name().ok())
            .filter(|n| n.starts_with(".text"))
            .map(str::to_string)
            .collect()
    };

    // `.text.unlikely.` holds cold code in both modes; count the rest.
    let hot = |v: &[String]| v.iter().filter(|n| !n.starts_with(".text.unlikely")).count();
    let split = dir.0.join("split.o");
    compile(None, "obj", &split);
    let split = text_sections(&split);
    assert!(hot(&split) > 1, "without the flag every function has its own section: {split:?}");

    let shared = dir.0.join("shared.o");
    compile(Some("-Zfunction-sections=no"), "obj", &shared);
    let shared = text_sections(&shared);
    assert_eq!(hot(&shared), 1, "with the flag all functions share one `.text`: {shared:?}");

    // The merged sections still link and run.
    let exe = dir.0.join("shared");
    compile(Some("-Zfunction-sections=no"), "link", &exe);
    let run = Command::new(&exe).output().unwrap();
    assert!(run.status.success(), "running the merged binary failed: {}", String::from_utf8_lossy(&run.stderr));
    assert_eq!(
        String::from_utf8_lossy(&run.stdout).trim(),
        "16637982751713773106 11297731430843969183",
    );
}

/// `-Z merge-functions=disabled` stops identical code folding: two functions
/// with the same machine code keep distinct addresses, as they do with
/// LLVM's MergeFunctions pass off. Without it they are folded, as LLVM folds
/// them by default.
#[test]
fn merge_functions_disabled_keeps_function_addresses_distinct() {
    use std::process::Command;

    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let plugin = std::env::var_os("FORGE_BACKEND").map(PathBuf::from).or_else(|| {
        let exe = std::env::current_exe().ok()?;
        exe.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file())
    });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-merge-functions-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();
    let rs_path = dir.0.join("merge_functions.rs");
    std::fs::write(
        &rs_path,
        r#"
use std::hint::black_box;

#[inline(never)]
#[no_mangle]
pub fn fold_a(x: u64) -> u64 {
    x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17) ^ 0xdead_beef
}
#[inline(never)]
#[no_mangle]
pub fn fold_b(x: u64) -> u64 {
    x.wrapping_mul(0x9e3779b97f4a7c15).rotate_left(17) ^ 0xdead_beef
}

fn main() {
    // `black_box`: the addresses are compared at run time, not folded.
    let a = black_box(fold_a as usize);
    let b = black_box(fold_b as usize);
    println!("{}", a == b);
}
"#,
    )
    .unwrap();

    for (flag, folded) in [(None, true), (Some("-Zmerge-functions=disabled"), false)] {
        let exe = dir.0.join(if folded { "folded" } else { "distinct" });
        let mut cmd = Command::new(&rustc);
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args(["--edition=2021", "--crate-name=merge_functions", "-Copt-level=2", "-Ccodegen-units=1"])
            .arg(&rs_path)
            .arg("-o")
            .arg(&exe);
        if cfg!(all(windows, target_env = "msvc")) {
            // Keep the linker from folding functions after code generation.
            cmd.arg("-Clink-arg=/OPT:NOICF");
        }
        if let Some(flag) = flag {
            cmd.arg(flag);
        }
        let compile = cmd.output().unwrap();
        assert!(
            compile.status.success(),
            "rustc {flag:?} failed:\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&compile.stdout),
            String::from_utf8_lossy(&compile.stderr),
        );
        let run = Command::new(&exe).output().unwrap();
        assert!(run.status.success(), "running the {flag:?} binary failed");
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            folded.to_string(),
            "with {flag:?}, two identical functions {} share one address",
            if folded { "must" } else { "must not" },
        );
    }
}

#[test]
fn interleave_largest_smallest_matches_rustc_cgu_order() {
    assert_eq!(interleave_largest_smallest::<(u32, usize)>(&[], |x| x.1), vec![]);
    assert_eq!(interleave_largest_smallest(&[(1, 10)], |x| x.1), vec![(1, 10)]);
    // Even length: sorted descending is [(a, 40), (b, 30), (c, 20), (d, 10)].
    // First half [a, b], second half reversed [d, c] -> [a, d, b, c].
    let even = [(1, 20), (2, 40), (3, 10), (4, 30)];
    let got_even: Vec<u32> = interleave_largest_smallest(&even, |x| x.1).into_iter().map(|x| x.0).collect();
    assert_eq!(got_even, vec![2, 3, 4, 1]);
    // Odd length: sorted descending is [50, 40, 30, 20, 10].
    // First half [50, 40], second half reversed [10, 20, 30] -> [50, 10, 40, 20, 30].
    let odd = [(1, 10), (2, 50), (3, 30), (4, 40), (5, 20)];
    let got_odd: Vec<u32> = interleave_largest_smallest(&odd, |x| x.1).into_iter().map(|x| x.0).collect();
    assert_eq!(got_odd, vec![2, 1, 4, 5, 3]);
    // Equal sizes preserve stable input order.
    let tied = [(1, 10), (2, 10), (3, 10), (4, 10)];
    let got_tied: Vec<u32> = interleave_largest_smallest(&tied, |x| x.1).into_iter().map(|x| x.0).collect();
    assert_eq!(got_tied, vec![1, 4, 2, 3]);
    assert_eq!(batch_size_for(2), 4);
    assert_eq!(batch_size_for(4), 8);
}

#[test]
fn fast_o0_only_enabled_at_o0() {
    use crate::backend::OptLevel;
    assert!(fast_o0_for(OptLevel::O0));
    for opt in [OptLevel::O1, OptLevel::O2, OptLevel::O3] {
        assert!(!fast_o0_for(opt), "fast_o0 must be false at {opt:?}");
    }
}

#[test]
fn deferred_concurrency_scales_with_thread_limit() {
    assert_eq!(deferred_concurrency(0, 8), 0);
    assert_eq!(deferred_concurrency(12, 0), 1);
    assert_eq!(deferred_concurrency(12, 1), 1);
    assert_eq!(deferred_concurrency(12, 4), 4);
    assert_eq!(deferred_concurrency(12, 8), 8);
    assert_eq!(deferred_concurrency(12, 16), 12);
    assert_eq!(deferred_concurrency(3, 16), 3);
}

/// Parallel batched `-O0` CGU lowering runs for both non-incremental and
/// incremental debug builds, preserves `FORGE_NO_LOWER_AHEAD=1`, and keeps
/// incremental rebuilds sound across edits.
#[test]
fn debug_parallel_batched_lowering_non_incremental_and_incremental() {
    use std::process::Command;

    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    let plugin = std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file())
        })
        .or_else(|| {
            let p = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target-plugin/release")
                .join(lib_name);
            p.is_file().then_some(p)
        });
    let Some(plugin) = plugin.filter(|p| p.is_file()) else {
        eprintln!("skipped: {lib_name} not built yet");
        return;
    };
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-debug-par-ir-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();

    // Generate enough modules to populate >4 CGUs at -O0.
    let write_crate = |version: u64, shared_bias: u64| {
        let mut src = format!("const SHARED_BIAS: u64 = {shared_bias};\n");
        for i in 0..16u64 {
            src.push_str(&format!(
                "mod m{i} {{\n\
                 #[inline(never)]\n\
                 pub fn compute(x: u64) -> u64 {{ x.wrapping_mul({}).wrapping_add(super::SHARED_BIAS + {i}) }}\n\
                 }}\n",
                i * 2 + 3
            ));
        }
        src.push_str(&format!(
            "fn main() {{\n\
             let mut acc = {version}u64;\n"
        ));
        for i in 0..16u64 {
            src.push_str(&format!("    acc = acc.wrapping_add(m{i}::compute(std::hint::black_box({i})));\n"));
        }
        src.push_str("    println!(\"{acc}\");\n}\n");
        let path = dir.0.join("par_debug.rs");
        std::fs::write(&path, src).unwrap();
        path
    };
    let expected = |version: u64, shared_bias: u64| -> u64 {
        let mut acc = version;
        for i in 0..16u64 {
            acc = acc.wrapping_add(i.wrapping_mul(i * 2 + 3).wrapping_add(shared_bias + i));
        }
        acc
    };

    let rs_path = write_crate(10, 1);

    // 1. Non-incremental -O0 with -Zthreads=2 and 8 CGUs: batched lowering runs.
    let exe_non_incr = dir.0.join("non_incr");
    let compile = Command::new(&rustc)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "-Zthreads=2",
            "--edition=2024",
            "--crate-name=par_debug",
            "-Copt-level=0",
            "-Ccodegen-units=8",
        ])
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_non_incr)
        .env("FORGE_TIME", "1")
        .env_remove("FORGE_NO_LOWER_AHEAD")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&compile.stderr);
    assert!(compile.status.success(), "non-incremental -O0 compile failed:\n{stderr}");
    assert!(
        stderr.contains("[forge] lowered batch of "),
        "expected parallel batch lowering on multi-CGU -O0 build:\n{stderr}"
    );
    let run = Command::new(&exe_non_incr).output().unwrap();
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), expected(10, 1).to_string());

    // 2. FORGE_NO_LOWER_AHEAD=1 disables batched lowering while keeping output identical.
    let exe_disabled = dir.0.join("disabled");
    let compile = Command::new(&rustc)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "-Zthreads=2",
            "--edition=2024",
            "--crate-name=par_debug",
            "-Copt-level=0",
            "-Ccodegen-units=8",
        ])
        .arg(&rs_path)
        .arg("-o")
        .arg(&exe_disabled)
        .env("FORGE_TIME", "1")
        .env("FORGE_NO_LOWER_AHEAD", "1")
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&compile.stderr);
    assert!(compile.status.success(), "FORGE_NO_LOWER_AHEAD=1 compile failed:\n{stderr}");
    assert!(
        !stderr.contains("[forge] lowered batch of "),
        "FORGE_NO_LOWER_AHEAD=1 must disable parallel batch lowering:\n{stderr}"
    );
    let run = Command::new(&exe_disabled).output().unwrap();
    assert!(run.status.success());
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), expected(10, 1).to_string());

    // 3. Incremental -O0: clean build, leaf edit, shared edit (dirtying all modules),
    // and follow-up leaf edit must all compile without dep-graph panics and produce
    // fresh binaries.
    let incr_dir = dir.0.join("incr");
    std::fs::create_dir_all(&incr_dir).unwrap();
    let exe_incr = dir.0.join("incr_bin");
    for (step, (version, shared_bias, expect_batch)) in
        [(10, 1, true), (20, 1, false), (20, 5, true), (30, 5, false)].into_iter().enumerate()
    {
        write_crate(version, shared_bias);
        let compile = Command::new(&rustc)
            .arg(format!("-Zcodegen-backend={}", plugin.display()))
            .arg(format!("-Cincremental={}", incr_dir.display()))
            .args([
                "-Zthreads=2",
                "--edition=2024",
                "--crate-name=par_debug",
                "-Copt-level=0",
                "-Ccodegen-units=16",
            ])
            .arg(&rs_path)
            .arg("-o")
            .arg(&exe_incr)
            .env("FORGE_TIME", "1")
            .env_remove("FORGE_NO_LOWER_AHEAD")
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&compile.stderr);
        assert!(compile.status.success(), "incremental step {step} failed:\n{stderr}");
        if expect_batch {
            assert!(
                stderr.contains("[forge] lowered batch of "),
                "incremental step {step} should use parallel batch lowering:\n{stderr}"
            );
        }
        let run = Command::new(&exe_incr).output().unwrap();
        assert!(run.status.success(), "incremental step {step} binary failed");
        assert_eq!(
            String::from_utf8_lossy(&run.stdout).trim(),
            expected(version, shared_bias).to_string(),
            "incremental step {step} produced stale output"
        );
    }
}

#[cfg(test)]
fn find_plugin_for_tests() -> Option<PathBuf> {
    let lib_name = if cfg!(target_os = "windows") {
        "rustc_codegen_forge.dll"
    } else if cfg!(target_os = "macos") {
        "librustc_codegen_forge.dylib"
    } else {
        "librustc_codegen_forge.so"
    };
    std::env::var_os("FORGE_BACKEND")
        .map(PathBuf::from)
        .or_else(|| {
            let exe = std::env::current_exe().ok()?;
            exe.ancestors().take(6).map(|d| d.join(lib_name)).find(|p| p.is_file())
        })
        .or_else(|| {
            let p = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target-plugin/release")
                .join(lib_name);
            p.is_file().then_some(p)
        })
        .filter(|p| p.is_file())
}

/// Collapsed `Role::Write` libraries (`-C linker-plugin-lto` and `Lto::No`
/// with `FORGE_LTO=1`) preserve multi-CGU parallel MIR -> Forge IR lowering
/// via `lower_ahead` and merge the lowered modules in memory cleanly across
/// `-O2`, `-O0`, fat LTO, thin LTO, exports, and shared inline generics.
#[test]
fn parallel_lowering_merges_collapsed_linker_plugin_lto_and_lto_no_crates() {
    use std::process::Command;

    let Some(plugin) = find_plugin_for_tests() else {
        eprintln!("skipped: plugin not built yet");
        return;
    };
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-par-collapsed-lto-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();

    // Multi-module library with private helpers, shared inline generics,
    // statics, `#[no_mangle]`, and `#[export_name]`.
    let mut lib_src = String::from(
        "static BASE: u64 = 17;\n\
         #[inline]\n\
         fn mix<const K: u64>(x: u64) -> u64 { x.wrapping_mul(K).wrapping_add(BASE) }\n\
         #[unsafe(no_mangle)]\n\
         pub extern \"C\" fn par_lto_no_mangle(x: u64) -> u64 { mix::<5>(x) }\n\
         #[unsafe(export_name = \"par_lto_custom_export\")]\n\
         pub extern \"C\" fn exported_helper(x: u64) -> u64 { mix::<7>(x) }\n",
    );
    for i in 0..12u64 {
        lib_src.push_str(&format!(
            "mod m{i} {{\n\
             static LOCAL_BIAS: u64 = {bias};\n\
             #[inline(never)]\n\
             fn priv_step(x: u64) -> u64 {{ super::mix::<{k}>(x).wrapping_add(LOCAL_BIAS) }}\n\
             #[inline(never)]\n\
             pub fn eval(x: u64) -> u64 {{ priv_step(x ^ {i}) }}\n\
             }}\n",
            bias = i * 3 + 1,
            k = i * 2 + 3,
        ));
    }
    lib_src.push_str("pub fn total(seed: u64) -> u64 {\n    let mut acc = 0u64;\n");
    for i in 0..12u64 {
        lib_src.push_str(&format!("    acc = acc.wrapping_add(m{i}::eval(seed.wrapping_add({i})));\n"));
    }
    lib_src.push_str("    acc\n}\n");
    let lib_rs = dir.0.join("par_lib.rs");
    std::fs::write(&lib_rs, &lib_src).unwrap();

    let bin_src = "\
        unsafe extern \"C\" {\n\
            fn par_lto_no_mangle(x: u64) -> u64;\n\
            fn par_lto_custom_export(x: u64) -> u64;\n\
        }\n\
        fn main() {\n\
            let t = par_lib::total(std::hint::black_box(42));\n\
            let a = unsafe { par_lto_no_mangle(std::hint::black_box(11)) };\n\
            let b = unsafe { par_lto_custom_export(std::hint::black_box(13)) };\n\
            println!(\"{t}:{a}:{b}\");\n\
        }\n";
    let bin_rs = dir.0.join("app.rs");
    std::fs::write(&bin_rs, bin_src).unwrap();

    let expected = {
        let mix = |k: u64, x: u64| x.wrapping_mul(k).wrapping_add(17);
        let mut acc = 0u64;
        for i in 0..12u64 {
            let x = 42u64.wrapping_add(i);
            acc = acc.wrapping_add(mix(i * 2 + 3, x ^ i).wrapping_add(i * 3 + 1));
        }
        format!("{acc}:{}:{}", mix(5, 11), mix(7, 13))
    };

    let modes: &[(&str, &[&str], Option<&str>, bool)] = &[
        ("o2-linker-plugin-lto", &["-Copt-level=2", "-Clinker-plugin-lto"], None, true),
        ("o0-linker-plugin-lto", &["-Copt-level=0", "-Clinker-plugin-lto"], None, true),
        ("o2-lto-off-forge-lto", &["-Copt-level=2", "-Clto=off"], Some("1"), true),
        ("o2-no-lower-ahead", &["-Copt-level=2", "-Clinker-plugin-lto"], None, false),
    ];

    for &(tag, extra_args, forge_lto, allow_ahead) in modes {
        let sub = dir.0.join(tag);
        std::fs::create_dir_all(&sub).unwrap();
        let rlib = sub.join("libpar_lib.rlib");
        let mut cmd = Command::new(&rustc);
        cmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
            .args([
                "-Zthreads=2",
                "--edition=2024",
                "--crate-type=rlib",
                "--crate-name=par_lib",
                "-Ccodegen-units=8",
            ])
            .args(extra_args)
            .arg(&lib_rs)
            .arg("-o")
            .arg(&rlib)
            .env("FORGE_TIME", "1");
        if let Some(v) = forge_lto {
            cmd.env("FORGE_LTO", v);
        } else {
            cmd.env_remove("FORGE_LTO");
        }
        if allow_ahead {
            cmd.env_remove("FORGE_NO_LOWER_AHEAD");
        } else {
            cmd.env("FORGE_NO_LOWER_AHEAD", "1");
        }
        let out = cmd.output().unwrap();
        let stderr = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{tag} rlib compile failed:\n{stderr}");
        let sidecar = rlib.with_extension("forge-lto");
        assert!(sidecar.is_file(), "{tag} expected LTO sidecar at {}", sidecar.display());
        if allow_ahead {
            assert!(
                stderr.contains("CGUs ahead in "),
                "{tag} expected parallel lower_ahead on collapsed CGUs:\n{stderr}"
            );
            assert!(
                stderr.contains("CGUs into one module in "),
                "{tag} expected in-memory CGU merge:\n{stderr}"
            );
        } else {
            assert!(
                !stderr.contains("CGUs ahead in "),
                "{tag} FORGE_NO_LOWER_AHEAD=1 must disable parallel lowering:\n{stderr}"
            );
        }

        // Link and execute downstream binaries under both `-Clto=fat` and `-Clto=thin`.
        for lto_flag in ["-Clto=fat", "-Clto=thin"] {
            let exe = sub.join(format!("app_{}", lto_flag.trim_start_matches("-Clto=")));
            let mut bcmd = Command::new(&rustc);
            bcmd.arg(format!("-Zcodegen-backend={}", plugin.display()))
                .args(["--edition=2024", "--crate-name=app", "-Copt-level=2", lto_flag])
                .arg("--extern")
                .arg(format!("par_lib={}", rlib.display()))
                .arg(&bin_rs)
                .arg("-o")
                .arg(&exe);
            let bout = bcmd.output().unwrap();
            let berr = String::from_utf8_lossy(&bout.stderr);
            assert!(bout.status.success(), "{tag} {lto_flag} link failed:\n{berr}");
            let run = Command::new(&exe).output().unwrap();
            assert!(run.status.success(), "{tag} {lto_flag} run failed");
            assert_eq!(
                String::from_utf8_lossy(&run.stdout).trim(),
                expected,
                "{tag} {lto_flag} output mismatch"
            );
        }
    }
}

/// Proc-macro crates compile and execute soundly inside `rustc` under `-O0`
/// fast codegen (including unwinding with `catch_unwind` and large stack frames).
#[test]
fn proc_macro_compiles_and_expands_under_fast_o0() {
    use std::process::Command;

    let Some(plugin) = find_plugin_for_tests() else {
        eprintln!("skipped: plugin not built yet");
        return;
    };
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());

    struct Cleanup(PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let dir = Cleanup(std::env::temp_dir().join(format!("forge-fast-o0-procmacro-{}", std::process::id())));
    let _ = std::fs::remove_dir_all(&dir.0);
    std::fs::create_dir_all(&dir.0).unwrap();

    let macro_src = "\
        extern crate proc_macro;\n\
        use proc_macro::TokenStream;\n\
        #[inline(never)]\n\
        fn recursive_sum(n: u64) -> u64 {\n\
            let mut buf = [0u64; 64];\n\
            for i in 0..64 { buf[i] = n.wrapping_add(i as u64); }\n\
            let cur = buf[(n as usize) & 63];\n\
            if n == 0 { cur } else { cur.wrapping_add(recursive_sum(n - 1)) }\n\
        }\n\
        #[proc_macro]\n\
        pub fn compute_answer(_input: TokenStream) -> TokenStream {\n\
            let recovered = std::panic::catch_unwind(|| -> u64 {\n\
                panic!(\"expected unwind inside fast-O0 proc-macro\");\n\
            });\n\
            assert!(recovered.is_err());\n\
            let val = recursive_sum(12);\n\
            format!(\"{val}u64\").parse().unwrap()\n\
        }\n";
    let macro_rs = dir.0.join("fast_mac.rs");
    std::fs::write(&macro_rs, macro_src).unwrap();

    let mac_lib_name = if cfg!(target_os = "windows") {
        "fast_mac.dll"
    } else if cfg!(target_os = "macos") {
        "libfast_mac.dylib"
    } else {
        "libfast_mac.so"
    };
    let mac_out = dir.0.join(mac_lib_name);
    let mac_compile = Command::new(&rustc)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args([
            "--edition=2024",
            "--crate-type=proc-macro",
            "--crate-name=fast_mac",
            "-Copt-level=0",
        ])
        .arg(&macro_rs)
        .arg("-o")
        .arg(&mac_out)
        .env_remove("FORGE_NO_FAST_O0")
        .output()
        .unwrap();
    let mac_stderr = String::from_utf8_lossy(&mac_compile.stderr);
    assert!(mac_compile.status.success(), "proc-macro compile failed:\n{mac_stderr}");

    let app_rs = dir.0.join("app.rs");
    std::fs::write(&app_rs, "fn main() { println!(\"{}\", fast_mac::compute_answer!()); }\n").unwrap();
    let app_exe = dir.0.join("app");
    let app_compile = Command::new(&rustc)
        .arg(format!("-Zcodegen-backend={}", plugin.display()))
        .args(["--edition=2024", "--crate-name=app", "-Copt-level=0"])
        .arg("--extern")
        .arg(format!("fast_mac={}", mac_out.display()))
        .arg(&app_rs)
        .arg("-o")
        .arg(&app_exe)
        .output()
        .unwrap();
    let app_stderr = String::from_utf8_lossy(&app_compile.stderr);
    assert!(app_compile.status.success(), "consumer compile failed:\n{app_stderr}");

    let mut expected = 0u64;
    for n in 0..=12u64 {
        expected = expected.wrapping_add(n.wrapping_add(n & 63));
    }
    let run = Command::new(&app_exe).output().unwrap();
    assert!(run.status.success(), "consumer execution failed");
    assert_eq!(String::from_utf8_lossy(&run.stdout).trim(), expected.to_string());
}

#[test]
fn apply_mixed_lto_profiles_preserves_hot_deps_under_size_root() {
    use crate::backend::{CompileOptions, InlinePolicy, OptLevel, ir};
    use crate::lto::Loaded;

    let make_mod = |name: &str, opt_cap: u8, opt_size: ir::OptSize| -> ir::Module {
        let mut m = ir::Module::new();
        let id = m.declare_func(name, ir::Signature::default(), ir::Linkage::Export);
        let mut f = ir::Function::new(name.to_string(), ir::Signature::default());
        f.opt_cap = opt_cap;
        f.opt_size = opt_size;
        m.define_func(id, f);
        m
    };
    let make_dep = |name: &str, level: u8, opt_size: ir::OptSize| Loaded {
        module: make_mod(name, 0, ir::OptSize::None),
        private: Vec::new(),
        asm_syms: Vec::new(),
        level,
        opt_size,
    };
    let body_meta = |m: &ir::Module| -> (u8, ir::OptSize) {
        let f = m.bodies.iter().flatten().next().unwrap();
        (f.opt_cap, f.opt_size)
    };
    let make_opts = |opt_level: OptLevel, inline_policy: InlinePolicy| CompileOptions {
        triple: "aarch64-apple-darwin".into(),
        opt_level,
        inline_policy,
        ..Default::default()
    };

    // 1. Pure -Oz build (with another -Oz dep and an unoptimized bitcode dep)
    //    leaves options and bodies completely untouched.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![
        make_dep("cold_oz", 2, ir::OptSize::MinSize),
        make_dep("raw_bc", 0, ir::OptSize::None),
    ];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::MinSize);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O2);
    assert_eq!(opts.inline_policy, InlinePolicy::MinSize);
    assert_eq!(body_meta(&own), (0, ir::OptSize::None));
    assert_eq!(body_meta(&deps[0].module), (0, ir::OptSize::None));
    assert_eq!(body_meta(&deps[1].module), (0, ir::OptSize::None));

    // 2. Mixed -Oz root + -O3 hot dep + -O2/-Os/-Oz/-O1/bitcode deps:
    //    promotes module to O3 + Default while preserving each crate's exact
    //    (opt_cap, opt_size) and inheriting root's -Oz for level-0 bitcode.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![
        make_dep("hot_o3", 3, ir::OptSize::None),
        make_dep("med_o2", 2, ir::OptSize::None),
        make_dep("dep_o1", 1, ir::OptSize::None),
        make_dep("dep_os", 2, ir::OptSize::Size),
        make_dep("dep_oz", 2, ir::OptSize::MinSize),
        make_dep("raw_bc", 0, ir::OptSize::None),
    ];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::MinSize);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O3);
    assert_eq!(opts.inline_policy, InlinePolicy::Default);
    assert_eq!(body_meta(&own), (2, ir::OptSize::MinSize));
    assert_eq!(body_meta(&deps[0].module), (0, ir::OptSize::None));
    assert_eq!(body_meta(&deps[1].module), (2, ir::OptSize::None));
    assert_eq!(body_meta(&deps[2].module), (1, ir::OptSize::None));
    assert_eq!(body_meta(&deps[3].module), (2, ir::OptSize::Size));
    assert_eq!(body_meta(&deps[4].module), (2, ir::OptSize::MinSize));
    assert_eq!(body_meta(&deps[5].module), (2, ir::OptSize::MinSize));

    // 3. Mixed -Oz root + -Os dep (no speed dep): loosens module policy to Size
    //    and tags root with MinSize while keeping -Os dep at O2/Size.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![make_dep("dep_os", 2, ir::OptSize::Size)];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::MinSize);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O2);
    assert_eq!(opts.inline_policy, InlinePolicy::Size);
    assert_eq!(body_meta(&own), (0, ir::OptSize::MinSize));
    assert_eq!(body_meta(&deps[0].module), (0, ir::OptSize::None));

    // 4. Pruned/empty -O3 dep (0 surviving bodies) does not disturb pure -Oz.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![Loaded {
        module: ir::Module::new(),
        private: Vec::new(),
        asm_syms: Vec::new(),
        level: 3,
        opt_size: ir::OptSize::None,
    }];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::MinSize);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O2);
    assert_eq!(opts.inline_policy, InlinePolicy::MinSize);
    assert_eq!(body_meta(&own), (0, ir::OptSize::None));

    // 5. Mixed -O2 root + -O3 hot dep promotes module to O3 and caps root at O2.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![make_dep("hot_o3", 3, ir::OptSize::None)];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::Default);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O3);
    assert_eq!(opts.inline_policy, InlinePolicy::Default);
    assert_eq!(body_meta(&own), (2, ir::OptSize::None));
    assert_eq!(body_meta(&deps[0].module), (0, ir::OptSize::None));

    // 6. -O0 root and explicit FORGE_OPT override never promote opt_level.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![make_dep("hot_o3", 3, ir::OptSize::None)];
    let mut opts = make_opts(OptLevel::O0, InlinePolicy::Default);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O0);
    assert_eq!(opts.inline_policy, InlinePolicy::Default);
    assert_eq!(body_meta(&own), (0, ir::OptSize::None));

    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![make_dep("hot_o3", 3, ir::OptSize::None)];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::Default);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, true);
    assert_eq!(opts.opt_level, OptLevel::O2);
    assert_eq!(body_meta(&own), (0, ir::OptSize::None));

    // 7. An -O1 root keeps identical functions apart (`fold_identical` off)
    //    when an -O3 dep promotes the module; an -O2 root still folds them.
    for (root_level, folds) in [(OptLevel::O1, false), (OptLevel::O2, true), (OptLevel::O3, true)] {
        let mut own = make_mod("root", 0, ir::OptSize::None);
        let mut deps = vec![make_dep("hot_o3", 3, ir::OptSize::None)];
        let mut opts = make_opts(root_level, InlinePolicy::Default);
        apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
        assert_eq!((opts.opt_level, opts.fold_identical), (OptLevel::O3, folds), "{root_level:?} root");
    }

    // 8. Monotonic preservation: pre-existing stricter opt_cap / opt_size stays.
    let mut own = make_mod("root", 1, ir::OptSize::MinSize);
    let mut deps = vec![make_dep("hot_o3", 3, ir::OptSize::None)];
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::Size);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    assert_eq!(opts.opt_level, OptLevel::O3);
    assert_eq!(opts.inline_policy, InlinePolicy::Default);
    assert_eq!(body_meta(&own), (1, ir::OptSize::MinSize));

    // Explicit speed wins over size inherited from either crate, including
    // raw bitcode that gets the root's policy. The level cap still applies.
    let mut own = make_mod("root", 0, ir::OptSize::None);
    let mut deps = vec![
        make_dep("dep_os", 2, ir::OptSize::Size),
        make_dep("raw", 0, ir::OptSize::None),
        make_dep("hot", 3, ir::OptSize::None),
    ];
    own.bodies[0].as_mut().unwrap().opt_speed = true;
    for dep in &mut deps[..2] {
        dep.module.bodies[0].as_mut().unwrap().opt_speed = true;
    }
    let mut opts = make_opts(OptLevel::O2, InlinePolicy::MinSize);
    apply_mixed_lto_profiles(&mut own, &mut deps, &mut opts, false);
    for m in [&own, &deps[0].module, &deps[1].module] {
        assert_eq!(body_meta(m), (2, ir::OptSize::None));
        assert!(m.bodies[0].as_ref().unwrap().opt_speed);
    }
}

#[test]
fn object_stream_writer_streams_primary_and_whole_program_cache() {
    use object::{Architecture, BinaryFormat, Endianness, write};
    use std::io::Write as _;

    let dir = std::env::temp_dir().join(format!("forge-obj-stream-writer-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // Build a valid minimal relocatable ELF64 object so `lto::cache_get` validates it.
    let mut obj = write::Object::new(BinaryFormat::Elf, Architecture::X86_64, Endianness::Little);
    let text = obj.section_id(write::StandardSection::Text);
    obj.append_section_data(text, &[0xc3; 32], 16);
    obj.add_symbol(write::Symbol {
        name: b"entry".to_vec(),
        value: 0,
        size: 32,
        kind: object::SymbolKind::Text,
        scope: object::SymbolScope::Dynamic,
        weak: false,
        section: write::SymbolSection::Section(text),
        flags: object::SymbolFlags::None,
    });
    let expected = obj.write().unwrap();

    let primary = dir.join("out.o");
    let cache_obj = dir.join("store").join("cached.o");
    let cache_hint = dir.join("store").join("cached.hint");
    let mut writer = ObjectStreamWriter::new(&primary, Some((&cache_obj, &cache_hint)));
    {
        let mut buffered = std::io::BufWriter::with_capacity(256 * 1024, &mut writer);
        // Write in small chunks through the outer BufWriter to verify batched
        // BLAKE3 hashing and teeing.
        for chunk in expected.chunks(17) {
            buffered.write_all(chunk).unwrap();
        }
        buffered.flush().unwrap();
    }
    let written = writer.finish(None).unwrap();
    assert_eq!(written, expected.len());
    assert_eq!(std::fs::read(&primary).unwrap(), expected);

    // Restoring from the streamed whole-program cache entry must pass BLAKE3 + complete_object checks.
    let restored = dir.join("restored.o");
    assert_eq!(crate::lto::cache_get(&cache_obj, &restored), Some(expected.len() as u64));
    assert_eq!(std::fs::read(&restored).unwrap(), expected);

    // Abort cleans up partial primary and cache temp files.
    let bad_primary = dir.join("aborted.o");
    let abort_cache = dir.join("store").join("aborted.o");
    let abort_hint = dir.join("store").join("aborted.hint");
    let mut aborted = ObjectStreamWriter::new(&bad_primary, Some((&abort_cache, &abort_hint)));
    aborted.write_all(b"partial").unwrap();
    assert!(aborted.abort().is_none());
    assert!(!bad_primary.exists());
    assert!(!abort_cache.exists());

    // Failing to create primary reports the underlying io::Error.
    let missing = dir.join("no-such-dir").join("out.o");
    let mut failing = ObjectStreamWriter::new(&missing, None);
    assert!(failing.write_all(b"x").is_err());
    assert!(failing.abort().is_some());

    let _ = std::fs::remove_dir_all(&dir);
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
        let out = run_assembler(target, &source, &object).map_err(|e| format!("forge failed to compile {name}: {e}"))?;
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

#[test]
fn whole_program_speed_only_for_optimized_rust_lto() {
    use crate::backend::{CompileOptions, InlinePolicy, OptLevel, PgoMode};
    let opts = CompileOptions {
        triple: "x86_64-unknown-linux-gnu".into(),
        opt_level: OptLevel::O3,
        ..CompileOptions::default()
    };
    let mut m = ForgeModule::new(crate::backend::ir::Module::new(), opts);
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
    m.whole_crate = true;
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
    m.lto = Box::leak(Box::new(crate::lto::Role::Write("lib.forge-lto".into())));
    assert!(matches!(inline_policy(&m), InlinePolicy::WholeProgramSpeed));
    m.module.decls.unwind = true;
    assert!(matches!(inline_policy(&m), InlinePolicy::WholeProgramSpeed));
    m.whole_crate = false;
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
    m.module.decls.whole_program = true;
    assert!(matches!(inline_policy(&m), InlinePolicy::WholeProgramSpeed));
    m.module.decls.unwind = false;
    assert!(matches!(inline_policy(&m), InlinePolicy::WholeProgramSpeed));
    m.opts.inline_policy = InlinePolicy::MinSize;
    assert!(matches!(inline_policy(&m), InlinePolicy::MinSize));
    m.opts.inline_policy = InlinePolicy::Default;
    m.opts.opt_level = OptLevel::O2;
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
    m.opts.opt_level = OptLevel::O3;
    m.opts.pgo = PgoMode::Gen { output_path: "profile".into(), atomic: false };
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
    m.opts.pgo = PgoMode::Use(Default::default());
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
    m.opts.pgo = PgoMode::Off;
    m.opts.triple = "aarch64-unknown-linux-gnu".into();
    assert!(matches!(inline_policy(&m), InlinePolicy::Default));
}

/// Choose the policy after linking so the final module can see shared callees.
/// The CGUs of an optimized crate that stay separate (`lto = "off"`) each
/// copy the bodies they share, which makes a large unwinding program much
/// larger for hardly any speed on AArch64 macOS.
fn inline_policy(module: &ForgeModule) -> crate::backend::InlinePolicy {
    if matches!(module.opts.inline_policy, crate::backend::InlinePolicy::Size | crate::backend::InlinePolicy::MinSize) {
        return module.opts.inline_policy;
    }
    let decls = &module.module.decls;
    let triple = &module.opts.triple;
    // Specializing shared wrappers can remove stack slots and temporary
    // allocations. Apply the policy to the sidecar too, since the linker
    // reuses its pre-optimized bodies. Keep PGO generation and use on the
    // same policy. At the final link, Default can revisit small helpers
    // with counts and still reward large inlines.
    if triple == "x86_64-unknown-linux-gnu"
        && (decls.whole_program || (module.whole_crate && matches!(module.lto, crate::lto::Role::Write(_))))
        && matches!(module.opts.opt_level, crate::backend::OptLevel::O3)
        && matches!(module.opts.pgo, crate::backend::PgoMode::Off)
    {
        return crate::backend::InlinePolicy::WholeProgramSpeed;
    }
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

/// Streams a compiled object directly into `rustc`'s temporary `.o` file and,
/// when whole-program caching is active, simultaneously tees the exact bytes
/// into a temporary cache file + BLAKE3 hasher without holding a `Vec<u8>`
/// copy of the object in memory. Callers wrap this in an outer `BufWriter` so
/// primary writes, cache writes, and `blake3::Hasher::update` all operate on
/// large buffered chunks.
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
        if !self.committed {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

impl<'a> ObjectStreamWriter<'a> {
    fn new(
        primary_path: &'a std::path::Path,
        cache_target: Option<(&'a std::path::Path, &'a std::path::Path)>,
    ) -> Self {
        Self {
            primary_path,
            primary: None,
            primary_created: false,
            primary_err: None,
            bytes_written: 0,
            cache_target,
            cache_stream: None,
            cache_failed: false,
        }
    }

    fn ensure_open(&mut self) -> bool {
        if self.primary.is_none() {
            match std::fs::File::create(self.primary_path) {
                Ok(file) => {
                    self.primary_created = true;
                    self.primary = Some(file);
                }
                Err(e) => {
                    self.primary_err = Some(e);
                    return false;
                }
            }
        }
        if self.cache_stream.is_none() && !self.cache_failed
            && let Some((object, _)) = self.cache_target
        {
            use std::sync::atomic::{AtomicUsize, Ordering};
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let tmp = object.with_extension(format!(
                "stmp{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let opened = object
                .parent()
                .map(std::fs::create_dir_all)
                .transpose()
                .ok()
                .flatten()
                .and_then(|()| std::fs::File::create_new(&tmp).ok());
            if let Some(file) = opened {
                self.cache_stream = Some(WholeProgramCacheStream {
                    tmp,
                    writer: Some(file),
                    hasher: blake3::Hasher::new(),
                    committed: false,
                });
            } else {
                self.cache_failed = true;
            }
        }
        true
    }

    fn abort(mut self) -> Option<std::io::Error> {
        self.primary.take();
        if self.primary_created {
            let _ = std::fs::remove_file(self.primary_path);
        }
        self.cache_stream.take();
        self.primary_err.take()
    }

    fn finish(mut self, drop_payload: Option<&[u8]>) -> Result<usize, std::io::Error> {
        use std::io::Write as _;
        if let Some(e) = self.primary_err.take() {
            self.abort();
            return Err(e);
        }
        if !self.ensure_open() {
            let e = self.abort().expect("ensure_open records primary_err on failure");
            return Err(e);
        }
        if let Some(mut primary) = self.primary.take()
            && let Err(e) = primary.flush()
        {
            drop(primary);
            let _ = std::fs::remove_file(self.primary_path);
            self.cache_stream.take();
            return Err(e);
        }
        if !self.cache_failed
            && let (Some((object, hint)), Some(mut stream)) = (self.cache_target, self.cache_stream.take())
        {
            let drop_ok = match drop_payload {
                Some(payload) => {
                    let cache_drop = crate::lto::cache_linked_drop_path(object);
                    crate::lto::cache_put_linked_drop(&cache_drop, payload)
                }
                None => true,
            };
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
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        self.write_all(buf)?;
        Ok(buf.len())
    }

    fn write_all(&mut self, buf: &[u8]) -> std::io::Result<()> {
        if self.primary_err.is_some() || !self.ensure_open() {
            return Err(std::io::Error::other("primary object write failed"));
        }
        if let Err(e) = self.primary.as_mut().unwrap().write_all(buf) {
            self.primary_err = Some(e);
            return Err(std::io::Error::other("primary object write failed"));
        }
        self.bytes_written += buf.len();
        if !self.cache_failed
            && let Some(stream) = &mut self.cache_stream
        {
            stream.hasher.update(buf);
            if stream.writer.as_mut().is_none_or(|w| w.write_all(buf).is_err()) {
                self.cache_failed = true;
                self.cache_stream = None;
            }
        }
        Ok(())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        if let Some(primary) = &mut self.primary
            && let Err(e) = primary.flush()
        {
            if self.primary_err.is_none() {
                self.primary_err = Some(e);
            }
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
    if let Some(parts) = module.pending_link.take() {
        module = try_link_cgus(output_filenames, parts)?.1;
    }
    unpack_with(std::iter::once(&mut module), true);
    // Unmerged CGUs can still have declaration-only imports. Restore the
    // dense table expected by the cache, optimizer and object writer.
    let m = &mut module.module;
    m.bodies.resize_with(m.decls.funcs.len(), || None);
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
            return Ok(CompiledModule {
                name,
                kind,
                object: Some(tmp_file),
                global_asm_object: asm_object,
                dwarf_object: None,
                bytecode: None,
                assembly: None,
                llvm_ir: ir_file,
                #[cfg(not(forge_rustc_1_100))]
                links_from_incr_cache: Vec::new(),
            });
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
        let whole_program_body_cache = cache
            .as_ref()
            .filter(|_| is_whole_program && matches!(module.opts.pgo, crate::backend::PgoMode::Off))
            .and_then(|_| whole_program_body_cache_path(&module, &name));
        let cgu_body_cache = (cgu_cache_mode() != CguCacheMode::Off
            && !is_whole_program
            && kind == ModuleKind::Regular
            && !module.dump_ir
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
                        // background FunctionCache publish threads. `verify`
                        // writes nothing before the comparison.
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
            entry.publish_local(path, bytes, written_digest.get());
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
    Ok(CompiledModule {
        name,
        kind,
        object: Some(tmp_file),
        global_asm_object: asm_object,
        dwarf_object: None,
        bytecode: None,
        assembly: None,
        llvm_ir: ir_file,
        #[cfg(not(forge_rustc_1_100))]
        links_from_incr_cache: Vec::new(),
    })
}

#[derive(Copy, Clone)]
pub(crate) struct ForgeDriver;

impl ExtraBackendMethods for ForgeDriver {
    type Module = ForgeModule;

    fn codegen_allocator<'tcx>(&self, tcx: TyCtxt<'tcx>, _module_name: &str, methods: &[AllocatorMethod]) -> ForgeModule {
        let mut mcx = ModuleCx::new(tcx);
        crate::shims::codegen_allocator(&mut mcx, methods);
        let mut m = ForgeModule::new(mcx.module, compile_options(tcx));
        m.stable_crate_id = tcx.stable_crate_id(rustc_hir::def_id::LOCAL_CRATE).as_u64();
        m.debuginfo = debuginfo_tag(tcx.sess.opts.debuginfo);
        m.target_cpu = tcx.sess.opts.cg.target_cpu.clone().unwrap_or_default();
        m.target_feature = tcx.sess.opts.cg.target_feature.clone();
        m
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

/// Number of CGUs lowered together in each parallel batch after rustc's
/// `compile_first_CGU_batch`. Two CGUs per frontend thread balances rustc's
/// largest/smallest interleaved CGU order (largest items run first on all
/// threads, smallest fill the tail) while keeping peak IR memory bounded and
/// feeding Forge's backend workers without pipeline stalls.
fn batch_size_for(threads: usize) -> usize {
    threads.saturating_mul(2)
}

fn compile_codegen_unit_impl(tcx: TyCtxt<'_>, cgu_name: Symbol) -> (ModuleCodegen<ForgeModule>, u64) {
    use rustc_data_structures::sync::{IntoDynSyncSend, par_map};
    // If `lower_ahead` already lowered all CGUs upfront, just wrap in `with_task` as usual.
    if LOWERED.lock().unwrap().is_some() || crate::env_flag("FORGE_NO_LOWER_AHEAD") {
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

    #[cfg(forge_rustc_1_101)]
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

    #[cfg(not(forge_rustc_1_101))]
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
