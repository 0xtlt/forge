//! Walk from what other crates can name to everything that leads to. Each
//! definition contributes the metadata tables rustc actually filled for it,
//! instead of a second implementation of its should_encode_* decisions.

use super::encoder::{Observer, Stream};
use super::metadata::{Table, little};
use rustc_attr_ir::{Attribute, AttributeKind, EncodeCrossCrate};
use rustc_data_structures::fx::FxHashMap;
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::{CRATE_DEF_ID, DefId, LOCAL_CRATE, LocalDefId, LocalDefIdSet};
use rustc_middle::middle::codegen_fn_attrs::CodegenFnAttrFlags;
use rustc_middle::middle::exported_symbols::{ExportedSymbol, SymbolExportInfo, SymbolExportLevel};
use rustc_middle::middle::privacy::Level;
use rustc_middle::middle::resolve::{ModChild, Reexport};
use rustc_middle::mir::interpret::GlobalId;
use rustc_middle::mir::{Body, TerminatorKind};
use rustc_middle::ty::{self, InstanceKind, TyCtxt};
use rustc_serialize::{Encodable, Encoder};
use rustc_span::BytePos;

pub(super) struct Proof {
    pub(super) definitions: [u8; 32],
    pub(super) bodies: [u8; 32],
    pub(super) symbols: [u8; 32],
    /// Shared generic instances a dependent may have used.
    pub(super) instances: Vec<[u8; 8]>,
    /// The same, by item.
    pub(super) items: FxHashMap<LocalDefId, Item>,
    pub(super) crate_items: [u8; 32],
    /// Every item of the crate is visible to dependents.
    pub(super) transparent: bool,
}

/// One observed item. A module doesn't include what it contains, nor a type
/// its inherent impls: those are looked up by name.
#[derive(Clone, Copy, Default)]
pub(super) struct Item {
    pub(super) definition: u64,
    /// Its MIR, without locations.
    pub(super) body: u64,
    /// The same with locations, or the tokens of a macro.
    pub(super) located: u64,
}

/// Zero is for what doesn't exist.
pub(super) fn short(digest: [u8; 32]) -> u64 {
    u64::from_le_bytes(digest[..8].try_into().unwrap()).max(1)
}

pub(super) struct Walk<'a, 'tcx> {
    cx: Observer<'tcx>,
    tables: &'a [Table<'a>],
    indexes: FxHashMap<LocalDefId, usize>,
    /// What other crates can name, or resolve without naming it.
    roots: LocalDefIdSet,
    transparent: bool,
    /// Trait impls whose trait or type hasn't been observed.
    waiting: Vec<(LocalDefId, [Option<LocalDefId>; 2])>,
    defined: usize,
    compiled: usize,
    items: FxHashMap<LocalDefId, Item>,
    /// What is looked up by name, for the items that have any.
    lists: FxHashMap<LocalDefId, [u8; 32]>,
}

pub(super) fn extern_symbol(info: &SymbolExportInfo) -> bool {
    info.used || info.level == SymbolExportLevel::C
}

impl<'a, 'tcx> Walk<'a, 'tcx> {
    pub(super) fn new(
        tcx: TyCtxt<'tcx>,
        tables: &'a [Table<'a>],
        ids: &[Option<LocalDefId>],
        numbered: Option<FxHashMap<BytePos, u32>>,
    ) -> Self {
        let mut cx = Observer::new(tcx);
        cx.numbered = numbered;
        let ids = ids.iter().enumerate();
        Self {
            cx,
            tables,
            indexes: ids.filter_map(|(i, id)| Some(((*id)?, i))).collect(),
            roots: LocalDefIdSet::default(),
            transparent: false,
            waiting: Vec::new(),
            defined: 0,
            compiled: 0,
            items: FxHashMap::default(),
            lists: FxHashMap::default(),
        }
    }

    pub(super) fn prove(mut self) -> Option<Proof> {
        let tcx = self.cx.tcx;
        self.roots()?;
        self.crate_items();
        self.cx.drain();
        let crate_items = self.cx.digest(Stream::Definitions);
        self.define()?;
        let definitions = self.combined(0, |item| item.definition, &crate_items);
        let first = self.defined;
        // A body can lead to more definitions, and those to more bodies.
        while self.compiled < self.cx.observed.len() {
            while let Some(&id) = self.cx.observed.get_index(self.compiled) {
                self.compiled += 1;
                self.body(id)?;
            }
            self.define()?;
        }
        let bodies = self.combined(first, |item| item.definition, &[]);
        let bodies = self.combined(0, |item| item.located, &bodies);

        let mut symbols = blake3::Hasher::new();
        for symbol in tcx.exported_non_generic_symbols(LOCAL_CRATE) {
            if let Some(digest) = self.cx.instance(symbol) {
                symbols.update(&digest);
            } else if extern_symbol(&symbol.1) {
                return None;
            }
        }
        let mut instances: Vec<[u8; 8]> = Vec::new();
        for symbol in tcx.exported_generic_symbols(LOCAL_CRATE) {
            if let Some(digest) = self.cx.instance(symbol) {
                instances.push(digest[..8].try_into().ok()?);
            }
        }
        instances.sort_unstable();
        instances.dedup();
        self.cx.valid.then(|| Proof {
            definitions,
            bodies,
            symbols: *symbols.finalize().as_bytes(),
            instances,
            items: self.items,
            crate_items,
            transparent: self.transparent,
        })
    }

    /// The items observed from the given one on, in an order that doesn't
    /// depend on how they were reached.
    fn combined(&self, from: usize, part: impl Fn(&Item) -> u64, seed: &[u8]) -> [u8; 32] {
        let tcx = self.cx.tcx;
        let mut items: Vec<_> = self.cx.observed[from..]
            .iter()
            .map(|id| (tcx.def_path_hash(id.to_def_id()).local_hash(), id))
            .collect();
        items.sort_unstable_by_key(|(hash, _)| *hash);
        let mut hasher = blake3::Hasher::new();
        hasher.update(seed);
        for (hash, id) in items {
            hasher.update(&hash.as_u64().to_le_bytes());
            hasher.update(&part(&self.items[id]).to_le_bytes());
            if let Some(list) = self.lists.get(id) {
                hasher.update(list);
            }
        }
        *hasher.finalize().as_bytes()
    }

    fn slot(&self, id: LocalDefId, table: usize) -> Option<&'a [u8]> {
        self.tables[table].get(*self.indexes.get(&id)?)
    }

    fn roots(&mut self) -> Option<()> {
        let tcx = self.cx.tcx;
        let visible = tcx.effective_visibilities(());
        // A macros 2.0 definition resolves names where it was written, past
        // any privacy. Its expansions can use every item of this crate.
        self.transparent = tcx.iter_local_def_id().any(|id| {
            matches!(tcx.def_kind(id), DefKind::Macro(_))
                && (self.slot(id, 1).is_none()
                    || tcx
                        .hir_attrs(tcx.local_def_id_to_hir_id(id))
                        .iter()
                        .any(|attr| {
                            matches!(
                                attr,
                                Attribute::Parsed(AttributeKind::RustcMacroTransparency(_))
                            )
                        }))
        });
        let mut roots: Vec<LocalDefId> = tcx
            .iter_local_def_id()
            .filter(|&id| {
                id == CRATE_DEF_ID
                    || self.transparent && self.indexes.contains_key(&id)
                    || visible.is_public_at_level(id, Level::ReachableThroughImplTrait)
            })
            .collect();
        for (symbol, info) in tcx.exported_non_generic_symbols(LOCAL_CRATE) {
            if let (ExportedSymbol::NonGeneric(id) | ExportedSymbol::ThreadLocalShim(id), true) =
                (symbol, extern_symbol(info))
            {
                roots.push(id.as_local()?);
            }
        }
        let known: LocalDefIdSet = roots.iter().copied().collect();
        let (inherent, _) = tcx.crate_inherent_impls(());
        if !inherent.incoherent_impls.is_empty() {
            return None;
        }
        for &id in inherent.inherent_impls.values().flatten() {
            let id = id.expect_local();
            if tcx
                .associated_item_def_ids(id)
                .iter()
                .any(|i| known.contains(&i.expect_local()))
            {
                roots.push(id);
            }
        }
        // Inference can only pick an impl once the self type is known. Until
        // something leads to a private type or trait, other crates can't
        // tell its impls exist. An impl of a visible trait for a visible type
        // always counts: `From<Private> for Public` can make one ambiguous.
        for (&of, impls) in tcx.all_local_trait_impls(()) {
            let unseen = |id: DefId| id.as_local().filter(|id| !known.contains(id));
            for &id in impls {
                let this = tcx.impl_trait_header(id).trait_ref.instantiate_identity();
                let this = this.skip_norm_wip().self_ty();
                let adt = this.ty_adt_def().and_then(|adt| unseen(adt.did()));
                let needs = [unseen(of), adt];
                if needs == [None; 2] {
                    roots.push(id);
                } else {
                    self.waiting.push((id, needs));
                }
            }
        }
        self.waiting
            .sort_by_cached_key(|(id, _)| tcx.def_path_hash(id.to_def_id()));
        roots.sort_by_cached_key(|id| tcx.def_path_hash(id.to_def_id()));
        self.roots = roots.iter().copied().collect();
        self.cx.observed.extend(roots);
        Some(())
    }

    fn is_root(&self, id: DefId) -> bool {
        id.as_local().is_some_and(|id| self.roots.contains(&id))
    }

    /// The lists of the crate root which aren't about one definition.
    fn crate_items(&mut self) {
        let tcx = self.cx.tcx;
        let cx = &mut self.cx;
        cx.select(Stream::Definitions);
        for (item, id) in tcx.lang_items().iter().filter(|(_, id)| id.is_local()) {
            (item, id).encode(cx);
        }
        tcx.lang_items().missing.encode(cx);
        for (name, id) in &tcx.diagnostic_items(LOCAL_CRATE).name_to_id {
            (*name, *id).encode(cx);
        }
        for symbol in tcx.canonical_symbols(LOCAL_CRATE).iter() {
            (symbol.symbol, symbol.def_id).encode(cx);
        }
        tcx.fake_doc_items(LOCAL_CRATE).encode(cx);
        tcx.native_libraries(LOCAL_CRATE).encode(cx);
        for module in tcx.foreign_modules(LOCAL_CRATE).values() {
            module.encode(cx);
        }
        for file in tcx.debugger_visualizers(LOCAL_CRATE) {
            file.path_erased().encode(cx);
        }
    }

    /// Everything but the locations and MIR of what has been observed.
    fn define(&mut self) -> Option<()> {
        let tcx = self.cx.tcx;
        self.cx.select(Stream::Definitions);
        loop {
            while let Some(&id) = self.cx.observed.get_index(self.defined) {
                self.defined += 1;
                if let Some(parent) = tcx.opt_local_parent(id) {
                    parent.encode(&mut self.cx);
                }
                let kind = tcx.def_kind(id);
                let listed = |table| match table {
                    11 => true,
                    13 | 14 | 23 => kind == DefKind::Mod,
                    24 => kind == (DefKind::Impl { of_trait: false }),
                    _ => false,
                };
                for lists in [false, true] {
                    let mut any = false;
                    for table in (0..self.tables.len()).filter(|&i| listed(i) == lists) {
                        if let Some(value) = self.slot(id, table) {
                            any = true;
                            self.cx.emit_usize(table);
                            self.definition(table, id, value)?;
                        }
                    }
                    self.cx.drain();
                    let digest = self.cx.digest(Stream::Definitions);
                    if !lists {
                        self.items.entry(id).or_default().definition = short(digest);
                    } else if any {
                        self.lists.insert(id, digest);
                    }
                }
            }
            let Self { cx, waiting, .. } = self;
            let ready = waiting.extract_if(.., |(_, needs)| {
                needs.iter().flatten().all(|id| cx.observed.contains(id))
            });
            let ready: Vec<_> = ready.map(|(id, _)| id).collect();
            self.cx.observed.extend(ready);
            if self.defined == self.cx.observed.len() {
                return Some(());
            }
        }
    }

    fn definition(&mut self, table: usize, id: LocalDefId, value: &[u8]) -> Option<()> {
        let tcx = self.cx.tcx;
        let did = id.to_def_id();
        let variant = || tcx.expect_variant_res(Res::Def(tcx.def_kind(id), did));
        macro_rules! encode {
            ($expr:expr) => {
                ($expr).encode(&mut self.cx)
            };
        }
        match table {
            0 => encode!(tcx.intrinsic(did)),
            // Not lazy: flags and field-less enums.
            1..=3 | 15..=20 | 25 | 56 => self.cx.emit_usize(little(value)?),
            5 => encode!(tcx.explicit_item_bounds(did).skip_binder()),
            6 => encode!(tcx.explicit_item_self_bounds(did).skip_binder()),
            7 => encode!(tcx.inferred_outlives_of(did)),
            8 => encode!(tcx.explicit_super_clauses_of(did).skip_binder()),
            9 => encode!(tcx.explicit_implied_clauses_of(did).skip_binder()),
            10 => encode!(tcx.explicit_implied_const_bounds(did).skip_binder()),
            // A dependent resolving a method tries each of them.
            11 => {
                for &i in tcx.crate_inherent_impls(()).0.inherent_impls.get(&id)? {
                    if self.is_root(i) {
                        encode!(i);
                    }
                }
            }
            12 => encode!(tcx.associated_item(did).opt_name()),
            13 | 23 => {
                let module = tcx.def_kind(id) == DefKind::Mod;
                if !module || self.roots.contains(&id) {
                    for child in tcx.module_children_local(id) {
                        if !module || self.transparent || child.vis.is_public() {
                            self.child(child);
                        }
                    }
                }
            }
            14 => {
                for child in tcx.resolutions(()).ambig_module_children.get(&id)? {
                    self.child(&child.main);
                    self.child(&child.second);
                }
            }
            21 => encode!(tcx.opt_rpitit_info(did)),
            // Documentation only matters to rustdoc.
            22 => {
                for attr in tcx.hir_attrs(tcx.local_def_id_to_hir_id(id)) {
                    if !matches!(attr, Attribute::Parsed(kind)
                        if matches!(kind, AttributeKind::DocComment { .. })
                            || kind.encode_cross_crate() == EncodeCrossCrate::No)
                    {
                        encode!(attr);
                    }
                }
            }
            24 => match tcx.def_kind(id) {
                kind @ (DefKind::Trait | DefKind::Impl { .. }) => {
                    for &item in tcx.associated_item_def_ids(did) {
                        if kind != (DefKind::Impl { of_trait: false }) || self.is_root(item) {
                            encode!(item);
                        }
                    }
                }
                _ => {
                    for field in &variant().fields {
                        encode!(field.did);
                    }
                }
            },
            26 => encode!(tcx.local_visibility(id)),
            27 => encode!(tcx.def_span(id)),
            28 => encode!(tcx.def_ident_span(did)?),
            29 => encode!(tcx.lookup_stability(did)),
            30 => encode!(tcx.lookup_const_stability(did)),
            31 => encode!(tcx.lookup_default_body_stability(did)),
            32 => encode!(tcx.lookup_deprecation(did)),
            33 => encode!(tcx.explicit_clauses_of(did)),
            34 => encode!(tcx.generics_of(did)),
            35 => encode!(tcx.type_of(did)),
            36 => encode!(tcx.variances_of(did)),
            37 if matches!(tcx.def_kind(id), DefKind::Variant | DefKind::Struct) => {
                encode!(tcx.fn_sig(variant().ctor?.1));
            }
            37 => encode!(tcx.fn_sig(did)),
            38 => encode!(tcx.codegen_fn_attrs(did)),
            39 => encode!(tcx.impl_trait_header(did)),
            40 => encode!(tcx.const_param_default(did)),
            41 => encode!(tcx.object_lifetime_default(did)),
            50 => encode!(tcx.const_conditions(did)),
            51 => encode!(tcx.coerce_unsized_info(did).ok()?),
            54 => encode!(tcx.rendered_precise_capturing_args(did)),
            55 => encode!(tcx.fn_arg_idents(did)),
            57 => encode!(tcx.coroutine_for_closure(did)),
            58 => encode!(tcx.adt_destructor(did)),
            59 => encode!(tcx.adt_async_destructor(did)),
            60 => encode!(tcx.coroutine_by_move_body_def_id(did)),
            61 => encode!(tcx.eval_static_initializer(did).ok()?),
            62 => encode!(tcx.trait_def(did)),
            63 => encode!(tcx.expn_that_defined(did)),
            64 => {
                let rustc_hir::Node::Field(field) = tcx.hir_node_by_def_id(id) else {
                    return None;
                };
                encode!(field.default?.def_id);
            }
            65 => encode!(tcx.params_in_repr(did)),
            // The variants and fields are a part of its type.
            66 => encode!(tcx.adt_def(did).repr()),
            68 => {
                let variant = variant();
                encode!((
                    variant.discr,
                    variant.ctor,
                    variant.is_field_list_non_exhaustive()
                ));
                let adt = match tcx.def_kind(id) {
                    DefKind::Variant => tcx.parent(did),
                    _ => did,
                };
                encode!(tcx.adt_def(adt).variant_index_with_id(did));
            }
            69 => encode!(tcx.associated_item(did).container),
            71 => encode!(tcx.deduced_param_attrs(did)),
            72 => encode!(
                tcx.collect_return_position_impl_trait_in_trait_tys(did)
                    .ok()?
            ),
            75 => encode!(tcx.assumed_wf_types_for_rpitit(did)),
            76 => encode!(tcx.opaque_ty_origin(did)),
            77 => encode!(tcx.anon_const_kind(did)),
            78 => encode!(tcx.const_of_item(did)),
            79 => encode!(tcx.associated_types_for_impl_traits_in_trait_or_impl(did)),
            80 => encode!(tcx.args_known_to_outlive_alias_params(did)),
            81 => {
                let rustc_hir::Node::Field(_) = tcx.hir_node_by_def_id(id) else {
                    return None;
                };
                let parent = tcx.parent(did);
                let variant = tcx.expect_variant_res(Res::Def(tcx.def_kind(parent), parent));
                encode!(
                    variant
                        .fields
                        .iter()
                        .find(|f| f.did == did)?
                        .mut_restriction
                );
            }
            // The path hash replaces the key and its own table; only rustdoc
            // resolves links. `body` takes MIR and macros.
            4 | 67 | 73 | 74 => {}
            42..=48 | 52 | 53 | 70 => {}
            // 49 is the parent of a specializing impl.
            _ => return None,
        }
        Some(())
    }

    // The `use` items a name came through are only used for diagnostics, and
    // a private `use` renumbers the following ones.
    fn child(&mut self, child: &ModChild) {
        let cx = &mut self.cx;
        (child.ident, child.res, child.vis).encode(cx);
        for reexport in &child.reexport_chain {
            cx.emit_u8(match reexport {
                Reexport::Single(_) => 1,
                Reexport::Glob(_) => 2,
                Reexport::ExternCrate(_) => 3,
                Reexport::MacroUse => 4,
                Reexport::MacroExport => 5,
            });
        }
        cx.emit_u8(0);
    }

    /// What dependents compile, without and with the locations it can end up
    /// in: panic messages, `Location::caller()` and debug info.
    fn body(&mut self, id: LocalDefId) -> Option<()> {
        let value = self.value(id);
        if self.cx.numbered.is_none() && !value {
            return self.located_body(id);
        }
        self.cx.select(Stream::BodyDefinitions);
        let mut any = self.compiled_values(id)?;
        if value && self.evaluated(id) {
            self.constant(id)?;
        }
        self.cx.drain();
        let body = short(self.cx.digest(Stream::BodyDefinitions));
        let mut located = body;
        let definition = self.located(id, value);
        if definition || any && !value {
            any = true;
            self.cx.select(Stream::Bodies);
            if definition {
                self.cx.tcx.def_span(id).encode(&mut self.cx);
            }
            if value {
                self.cx.emit_u64(body);
            } else {
                self.compiled_values(id)?;
            }
            self.cx.drain();
            located = short(self.cx.digest(Stream::Bodies));
        }
        if any {
            let item = self.items.entry(id).or_default();
            (item.body, item.located) = (body, located);
        }
        Some(())
    }

    /// Only a map tells a body from its locations.
    fn located_body(&mut self, id: LocalDefId) -> Option<()> {
        self.cx.select(Stream::Bodies);
        let definition = self.located(id, false);
        if definition {
            self.cx.tcx.def_span(id).encode(&mut self.cx);
        }
        let any = self.compiled_values(id)?;
        self.cx.drain();
        let located = short(self.cx.digest(Stream::Bodies));
        if definition || any {
            self.items.entry(id).or_default().located = located;
        }
        Some(())
    }

    fn compiled_values(&mut self, id: LocalDefId) -> Option<bool> {
        let tcx = self.cx.tcx;
        let did = id.to_def_id();
        let mut any = false;
        for table in [42, 43, 44, 45, 46, 47, 48, 52, 53, 70] {
            if self.slot(id, table).is_none() {
                continue;
            }
            any = true;
            self.cx.emit_usize(table);
            macro_rules! encode {
                ($expr:expr) => {
                    ($expr).encode(&mut self.cx)
                };
            }
            // Exactly the values EncodeContext::encode_mir writes.
            match table {
                42 => encode!(tcx.optimized_mir(did)),
                43 => encode!(tcx.mir_for_ctfe(did)),
                44 => encode!(tcx.trivial_const(did)?),
                45 => encode!(tcx.closure_saved_names_of_captured_variables(did)),
                46 => encode!(tcx.mir_coroutine_witnesses(did)?),
                47 => encode!(tcx.promoted_mir(did)),
                48 => encode!(tcx.thir_abstract_const(did).ok()??),
                52 => encode!(tcx.mir_const_qualif(did)),
                53 => encode!(rustc_metadata::rendered_const(
                    tcx,
                    tcx.hir_maybe_body_owned_by(id)?,
                    id
                )),
                _ if self.is_root(did) || self.slot(id, 1).is_none() => {
                    let (_, mac, _) = tcx.hir_expect_item(id).expect_macro();
                    self.cx.exported_tokens = true;
                    mac.body.encode(&mut self.cx);
                    self.cx.exported_tokens = false;
                }
                _ => {}
            }
        }
        Some(any)
    }

    // rustc has evaluated this constant here, so a failure can't reach a
    // dependent.
    fn evaluated(&self, id: LocalDefId) -> bool {
        let tcx = self.cx.tcx;
        tcx.def_kind(id) == DefKind::Const && !tcx.generics_of(id).own_requires_monomorphization()
    }

    /// Whether dependents only evaluate this MIR, and no location in it can end
    /// up in the value. Code can only learn its location from a call.
    fn value(&self, id: LocalDefId) -> bool {
        let tcx = self.cx.tcx;
        let evaluated_only = match tcx.def_kind(id) {
            DefKind::Const | DefKind::AssocConst | DefKind::AnonConst => true,
            // With optimized MIR it is compiled there too.
            DefKind::Fn | DefKind::AssocFn => self.slot(id, 42).is_none(),
            _ => false,
        };
        let quiet = |body: &Body<'_>| {
            body.basic_blocks
                .iter()
                .all(|block| match &block.terminator().kind {
                    TerminatorKind::Goto { .. }
                    | TerminatorKind::SwitchInt { .. }
                    | TerminatorKind::Assert { .. }
                    | TerminatorKind::Unreachable
                    | TerminatorKind::Return => true,
                    TerminatorKind::Call { func, .. } => {
                        func.const_fn_def().is_some_and(|(callee, _)| {
                            tcx.trait_of_assoc(callee).is_none()
                                && tcx.intrinsic(callee).is_none()
                                && !InstanceKind::Item(callee).requires_caller_location(tcx)
                        })
                    }
                    _ => false,
                })
        };
        self.slot(id, 43).is_some()
            && evaluated_only
            && (self.evaluated(id)
                || quiet(tcx.mir_for_ctfe(id)) && tcx.promoted_mir(id).iter().all(quiet))
    }

    fn constant(&mut self, id: LocalDefId) -> Option<()> {
        // The same query as rustc's own check.
        let instance = ty::Instance::new_raw(id.to_def_id(), ty::GenericArgs::empty());
        let global = GlobalId {
            instance,
            promoted: None,
        };
        let env = ty::TypingEnv::fully_monomorphized();
        let value = self
            .cx
            .tcx
            .eval_to_const_value_raw(env.as_query_input(global));
        value.ok()?.encode(&mut self.cx);
        Some(())
    }

    // A dependent can generate a shim of its own for one of these, and gives
    // that the location of the definition.
    fn located(&self, id: LocalDefId, value: bool) -> bool {
        let tcx = self.cx.tcx;
        let did = id.to_def_id();
        if self.slot(id, 42).is_some() || self.slot(id, 43).is_some() && !value {
            return true;
        }
        match tcx.def_kind(id) {
            DefKind::Macro(_) => true,
            DefKind::Static { .. } => tcx
                .codegen_fn_attrs(id)
                .flags
                .contains(CodegenFnAttrFlags::THREAD_LOCAL),
            DefKind::Fn | DefKind::AssocFn => {
                InstanceKind::Item(did).requires_caller_location(tcx)
                    || (tcx.trait_of_assoc(did).is_some()
                        && tcx.associated_item(did).is_method()
                        && matches!(
                            tcx.fn_sig(did).skip_binder().skip_binder().inputs()[0].kind(),
                            ty::Param(param) if param.index == 0
                        ))
            }
            _ => false,
        }
    }
}
