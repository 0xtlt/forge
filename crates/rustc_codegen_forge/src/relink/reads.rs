//! What a crate asked its dependencies for. Everything type checking, MIR
//! and code generation learn about another crate goes through a query, so
//! each is wrapped. Name resolution and macros don't use queries: for those,
//! every name the crate mentions counts.

use super::map::{file_key, name, path_hash};
use super::metadata::sites::Site;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_hir::def::Res;
use rustc_hir::def_id::{CrateNum, DefId, LOCAL_CRATE, LocalDefId, ModId};
use rustc_hir::intravisit::Visitor;
use rustc_hir::{HirId, UseKind, UseTree, def::DefKind as Kind};
use rustc_middle::hir::nested_filter;
use rustc_middle::queries::ExternProviders;
use rustc_middle::ty::fast_reject::SimplifiedType;
use rustc_middle::ty::{InstanceKind, TyCtxt};
use rustc_middle::util::Providers;
use rustc_session::config::DebugInfo;
use rustc_span::hygiene::{ExpnId, ExpnKind, LocalExpnId};
use rustc_span::{Ident, Symbol};
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, OnceLock};

pub(super) const MAGIC: &[u8; 8] = b"forgerd4";

// The columns of an item in a map.
const OUTLINE: u8 = 1;
const DEFINITION: u8 = 2;
const BODY: u8 = 4;
const LOCATED: u8 = 8;
// The inherent impls of a type and the impls of a trait.
const INHERENT: u8 = 16;
const IMPLS: u8 = 32;
/// Every item of the crate.
const WHOLE: u8 = 64;

static DEFAULT: OnceLock<ExternProviders> = OnceLock::new();
static ENABLED: AtomicBool = AtomicBool::new(false);
static READS: [Mutex<Option<FxHashMap<DefId, u8>>>; 16] = [const { Mutex::new(None) }; 16];
static FILES: Mutex<BTreeSet<(CrateNum, u32)>> = Mutex::new(BTreeSet::new());
static SITES: Mutex<Vec<Site>> = Mutex::new(Vec::new());

/// Where the metadata just written has numbers from other crates.
pub(super) fn sites(sites: Vec<Site>) {
    *SITES.lock().unwrap() = sites;
}

fn note(id: DefId, groups: u8) {
    let shard = (id.index.as_u32() ^ id.krate.as_u32()) as usize % READS.len();
    let mut shard = READS[shard].lock().unwrap();
    *shard.get_or_insert_default().entry(id).or_default() |= groups;
}

/// Code compiled here contains a location in this item.
pub(super) fn located(id: DefId) {
    note(id, LOCATED);
}

/// The metadata being written refers to a file of another crate by its index.
pub(super) fn file(krate: CrateNum, index: u32) {
    FILES.lock().unwrap().insert((krate, index));
}

trait Key {
    fn id(&self) -> DefId;
}

impl Key for DefId {
    fn id(&self) -> DefId {
        *self
    }
}

impl Key for ModId {
    fn id(&self) -> DefId {
        self.to_def_id()
    }
}

impl Key for CrateNum {
    fn id(&self) -> DefId {
        self.as_def_id()
    }
}

/// The impls of a trait in one crate. All of them are asked for together.
impl Key for (CrateNum, DefId) {
    fn id(&self) -> DefId {
        self.1
    }
}

impl Key for (CrateNum, SimplifiedType) {
    fn id(&self) -> DefId {
        self.0.as_def_id()
    }
}

impl Key for InstanceKind<'_> {
    fn id(&self) -> DefId {
        self.def_id()
    }
}

/// Without `..`, so a query which a later rustc adds can't be missed.
macro_rules! wrap {
    ($providers:expr; $($groups:expr => $($name:ident)*;)*) => {
        let ExternProviders { $($($name,)*)* } = $providers;
        $($(
            if $groups != 0 {
                *$name = |tcx, key| {
                    note(Key::id(&key), $groups);
                    (DEFAULT.get().unwrap().$name)(tcx, key)
                };
            }
        )*)*
    };
}

pub(crate) fn provide(providers: &mut Providers) {
    if std::env::var_os("__FORGE_RELINK_NUMBERS").is_none()
        || DEFAULT.set(providers.extern_queries).is_err()
    {
        return;
    }
    ENABLED.store(true, Ordering::Relaxed);
    wrap! { &mut providers.extern_queries;
        OUTLINE => def_kind associated_item visibility defaultness impl_parent;
        BODY => optimized_mir promoted_mir mir_coroutine_witnesses thir_abstract_const trivial_const
            mir_const_qualif closure_saved_names_of_captured_variables rendered_const;
        // A constant can hold the location of a call in it.
        BODY | LOCATED => mir_for_ctfe;
        INHERENT => inherent_impls;
        IMPLS => implementations_of_trait;
        WHOLE => traits trait_impls_in_crate;
        DEFINITION => explicit_item_bounds explicit_item_self_bounds explicit_clauses_of generics_of
            inferred_outlives_of explicit_super_clauses_of explicit_implied_clauses_of type_of
            type_alias_is_checked variances_of fn_sig codegen_fn_attrs impl_trait_header
            impl_is_fully_generic_for_reflection const_param_default object_lifetime_default
            lookup_stability lookup_const_stability lookup_default_body_stability
            lookup_deprecation_entry params_in_repr constness const_conditions
            explicit_implied_const_bounds coerce_unsized_info rendered_precise_capturing_args
            asyncness fn_arg_idents coroutine_kind coroutine_for_closure
            coroutine_by_move_body_def_id eval_static_initializer trait_def deduced_param_attrs
            opaque_ty_origin assumed_wf_types_for_rpitit
            collect_return_position_impl_trait_in_trait_tys
            associated_types_for_impl_traits_in_trait_or_impl adt_def adt_destructor
            adt_async_destructor associated_item_def_ids attrs_for_def is_mir_available
            cross_crate_inlinable intrinsic_raw default_field is_doc_hidden anon_const_kind
            const_of_item args_known_to_outlive_alias_params;
        // Only diagnostics use where something is, or what a module contains.
        0 => def_span def_ident_span module_children expn_that_defined
            doc_link_resolutions doc_link_traits_in_scope;
        // Part of what each map says about the whole crate, or there is no
        // map of a crate which has any: see `interface` in `metadata.rs`.
        0 => dylib_dependency_formats is_private_dep is_panic_runtime is_compiler_builtins
            has_global_allocator has_alloc_error_handler has_panic_handler is_profiler_runtime
            required_panic_strategy panic_in_drop_strategy is_no_builtins symbol_mangling_version
            specialization_enabled_in native_libraries foreign_modules crate_name lib_features
            defined_lang_items diagnostic_items canonical_symbols fake_doc_items
            missing_lang_items debugger_visualizers crate_incoherent_impls
            stability_implications exportable_items stable_order_of_exportable_impls
            externally_implementable_items;
        // The symbols that were used are in the object files.
        0 => reachable_non_generics is_reachable_non_generic upstream_monomorphizations_for
            exported_non_generic_symbols exported_generic_symbols;
        // How this crate loaded the other one, and what it is patched for.
        0 => extern_crate crate_hash crate_host_hash num_extern_def_ids extra_filename
            crate_dep_kind missing_extern_crate_item used_crate_source crate_extern_paths
            stripped_cfg_items;
    }
}

struct Names<'tcx> {
    tcx: TyCtxt<'tcx>,
    names: FxHashSet<Symbol>,
    /// Modules whose every name this crate exports.
    globs: Vec<[u8; 16]>,
    /// Modules whose every trait is in scope somewhere.
    scopes: Vec<[u8; 16]>,
    /// The `use` being visited is public.
    exports: bool,
    everything: bool,
}

impl<'tcx> Visitor<'tcx> for Names<'tcx> {
    type NestedFilter = nested_filter::All;

    fn maybe_tcx(&mut self) -> TyCtxt<'tcx> {
        self.tcx
    }

    fn visit_name(&mut self, name: Symbol) {
        self.names.insert(name);
    }

    fn visit_ident(&mut self, ident: Ident) {
        self.names.insert(ident.name);
    }

    fn visit_item(&mut self, item: &'tcx rustc_hir::Item<'tcx>) {
        self.exports = self.tcx.local_visibility(item.owner_id.def_id).is_public();
        rustc_hir::intravisit::walk_item(self, item);
    }

    fn visit_use(&mut self, tree: &'tcx UseTree<'tcx>, id: HirId, _: LocalDefId) {
        if matches!(tree.kind, UseKind::Glob) {
            let globs = if self.exports {
                &mut self.globs
            } else {
                &mut self.scopes
            };
            self.everything |= tree.prefix.res.is_empty();
            for res in tree.prefix.res.present_items() {
                match res {
                    Res::Def(Kind::Mod | Kind::Enum | Kind::Trait, id) if id.is_local() => {}
                    Res::Def(Kind::Mod | Kind::Enum | Kind::Trait, id) => {
                        globs.push(path_hash(self.tcx, id));
                    }
                    // The standard prelude, or this module itself.
                    Res::Err if !self.exports => {}
                    _ => self.everything = true,
                }
            }
        }
        rustc_hir::intravisit::walk_use(self, tree, id);
    }
}

/// The names in every file of the crate, and those in what macros made of it.
fn names(tcx: TyCtxt<'_>) -> Names<'_> {
    let mut out = Names {
        tcx,
        names: FxHashSet::default(),
        globs: Vec::new(),
        scopes: Vec::new(),
        exports: false,
        everything: false,
    };
    tcx.hir_walk_toplevel_module(&mut out);
    let end = LocalExpnId::fresh_empty().as_u32();
    for id in (1..end).map(|id| LocalExpnId::from_u32(id).to_expn_id()) {
        // An id which was set aside and never used has no data to ask for.
        if id.expn_hash() == ExpnId::root().expn_hash() {
            continue;
        }
        let data = id.expn_data();
        if let Some(id) = data.macro_def_id.filter(|id| !id.is_local()) {
            note(id, DEFINITION | LOCATED);
        }
        if let ExpnKind::Macro(_, path) = data.kind {
            for part in path.as_str().split("::") {
                out.names.insert(Symbol::intern(part.trim()));
            }
        }
    }
    out
}

pub(crate) fn save(tcx: TyCtxt<'_>, path: &std::path::Path) {
    let options = &tcx.sess.opts;
    if !ENABLED.load(Ordering::Relaxed) || options.incremental.is_some() {
        return;
    }
    // A shim is at the definition of the item. `locations` notes the others
    // that have a location in them.
    let units = if options.output_types.should_codegen() {
        tcx.collect_and_partition_mono_items(()).codegen_units
    } else {
        &[]
    };
    for unit in units {
        for item in unit.items().keys() {
            if let rustc_middle::mono::MonoItem::Fn(instance) = item
                && !instance.def_id().is_local()
            {
                let shim = !matches!(instance.def, InstanceKind::Item(_));
                note(instance.def_id(), if shim { BODY | LOCATED } else { BODY });
            }
        }
    }
    let names = names(tcx);
    let mut words: FxHashSet<u64> = names.names.iter().map(|n| name(n.as_str())).collect();
    for file in tcx.sess.source_map().files().iter() {
        let Some(source) = file.src.as_deref().filter(|_| !file.is_imported()) else {
            continue;
        };
        let mut at = 0;
        for token in rustc_lexer::tokenize(source, rustc_lexer::FrontmatterAllowed::Yes) {
            let text = &source[at..][..token.len as usize];
            at += token.len as usize;
            match token.kind {
                rustc_lexer::TokenKind::Ident => words.insert(name(text)),
                rustc_lexer::TokenKind::RawIdent => words.insert(name(&text[2..])),
                _ => false,
            };
        }
    }
    // The body of a future also describes its layout, which debug info
    // gives locations to, and coverage counts lines. An inlined body keeps
    // its own.
    let everywhere = options.debuginfo != DebugInfo::None
        || tcx.sess.instrument_coverage()
        || tcx.sess.mir_opt_level() > 1
        || options.unstable_opts.inline_mir == Some(true);
    let mut reads: FxHashMap<CrateNum, Vec<[u64; 2]>> = FxHashMap::default();
    for shard in &READS {
        // Not locked below, where questions are asked that are noted here.
        let noted = shard.lock().unwrap().take().unwrap_or_default();
        for (id, mut groups) in noted {
            if everywhere && groups & BODY != 0 {
                groups |= LOCATED;
            }
            // Which methods a type has is a question of its own. Each of
            // them is asked what it is, whatever its name.
            let inherent = |id| matches!(tcx.def_kind(id), Kind::Impl { of_trait: false });
            if groups == OUTLINE && (inherent(id) || tcx.opt_parent(id).is_some_and(inherent)) {
                continue;
            }
            if id.krate != LOCAL_CRATE {
                let hash = tcx.def_path_hash(id).local_hash().as_u64();
                reads
                    .entry(id.krate)
                    .or_default()
                    .push([hash, groups.into()]);
            }
        }
    }
    for &(krate, index) in &*FILES.lock().unwrap() {
        let read = [file_key(index), OUTLINE.into()];
        reads.entry(krate).or_default().push(read);
    }

    let mut sites: FxHashMap<CrateNum, Vec<[u64; 2]>> = FxHashMap::default();
    for (krate, hash, pos, number) in SITES.lock().unwrap().drain(..) {
        let Ok(pos) = u32::try_from(pos) else {
            return;
        };
        let site = [hash, u64::from(pos) << 32 | u64::from(number)];
        sites.entry(krate).or_default().push(site);
    }
    let mut out = MAGIC.to_vec();
    out.push(names.everything.into());
    let count = |out: &mut Vec<u8>, n: usize| out.extend((n as u32).to_le_bytes());
    count(&mut out, tcx.crates(()).len());
    for &krate in tcx.crates(()) {
        out.extend(tcx.stable_crate_id(krate).as_u64().to_le_bytes());
        out.extend(tcx.crate_hash(krate).as_u128().to_le_bytes());
        let source = tcx.used_crate_source(krate);
        let path = source
            .rmeta
            .as_ref()
            .or(source.rlib.as_ref())
            .or(source.dylib.as_ref());
        // Without a map its numbers can't change under this crate. Those of
        // the standard library and the registry are most there are.
        let mapped = path
            .and_then(|path| path.parent())
            .is_some_and(|out| out.with_file_name(".forge-relink").join("map").is_file());
        let path = path.map_or(&[][..], |path| path.as_os_str().as_encoded_bytes());
        count(&mut out, path.len());
        out.extend(path);
        let mut items = reads.remove(&krate).unwrap_or_default();
        items.sort_unstable();
        count(&mut out, items.len());
        out.extend(items.iter().flatten().flat_map(|n| n.to_le_bytes()));
        let sites = sites.remove(&krate).unwrap_or_default();
        out.push(mapped.into());
        if mapped {
            count(&mut out, sites.len());
            out.extend(sites.iter().flatten().flat_map(|n| n.to_le_bytes()));
        }
    }
    let mut words: Vec<u64> = words.into_iter().collect();
    words.sort_unstable();
    count(&mut out, words.len());
    out.extend(words.iter().flat_map(|n| n.to_le_bytes()));
    for modules in [names.globs, names.scopes] {
        count(&mut out, modules.len());
        out.extend(modules.as_flattened());
    }
    if sites.is_empty() {
        let _ = super::create(path, &out);
    }
}
