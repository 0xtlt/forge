//! What a crate offers to its dependents, item by item. A dependent notes
//! what it asked for (see `reads`), and is only compiled again once one of
//! those answers changes. `forge` compares them; both files are laid out in
//! its `relink/items.rs`.

use super::locations;
use super::observed::{Proof, extern_symbol, short};
use rustc_hir::def::{DefKind, Res};
use rustc_hir::def_id::{DefId, LOCAL_CRATE, LocalDefId};
use rustc_middle::middle::resolve::{ModChild, Reexport};
use rustc_middle::traits::specialization_graph;
use rustc_middle::ty::fast_reject::{SimplifiedType, TreatParams, simplify_type};
use rustc_middle::ty::{AssocContainer, TyCtxt};

pub(super) const MAGIC: &[u8; 8] = b"forgemp5";

/// A name, in a list or in a dependent's source.
pub(super) fn name(name: &str) -> u64 {
    short(*blake3::hash(name.as_bytes()).as_bytes())
}

pub(super) fn path_hash(tcx: TyCtxt<'_>, id: DefId) -> [u8; 16] {
    tcx.def_path_hash(id).0.to_le_bytes()
}

/// The source files of a crate are items too, whose outline is all there is.
pub(super) fn file_key(index: u32) -> u64 {
    name(&format!("source file {index}"))
}

fn local_hash(tcx: TyCtxt<'_>, id: LocalDefId) -> u64 {
    tcx.def_path_hash(id.to_def_id()).local_hash().as_u64()
}

/// One digest of several values.
#[derive(Default)]
struct Digest(blake3::Hasher);

impl Digest {
    fn add(&mut self, bytes: &[u8]) -> &mut Self {
        self.0.update(&(bytes.len() as u64).to_le_bytes());
        self.0.update(bytes);
        self
    }

    fn number(&mut self, n: u64) -> &mut Self {
        self.add(&n.to_le_bytes())
    }

    fn finish(&self) -> u64 {
        short(*self.0.finalize().as_bytes())
    }
}

/// As `should_encode_visibility` of rustc's metadata encoder: dependents can't
/// ask for that of the others, and rustc fails when asked for that of a value
/// behind a static, which it made an item without one.
fn has_visibility(kind: DefKind) -> bool {
    match kind {
        DefKind::Mod
        | DefKind::Struct
        | DefKind::Union
        | DefKind::Enum
        | DefKind::Variant
        | DefKind::Trait
        | DefKind::TyAlias
        | DefKind::ForeignTy
        | DefKind::TraitAlias
        | DefKind::AssocTy
        | DefKind::Fn
        | DefKind::Const
        | DefKind::Static { nested: false, .. }
        | DefKind::Ctor(..)
        | DefKind::AssocFn
        | DefKind::AssocConst
        | DefKind::Macro(..)
        | DefKind::Field => true,
        DefKind::Use
        | DefKind::ForeignMod
        | DefKind::TyParam
        | DefKind::ConstParam
        | DefKind::LifetimeParam
        | DefKind::AnonConst
        | DefKind::Static { nested: true, .. }
        | DefKind::OpaqueTy
        | DefKind::GlobalAsm
        | DefKind::Impl { .. }
        | DefKind::Closure
        | DefKind::ExternCrate
        | DefKind::SyntheticCoroutineBody
        | DefKind::TestBinderConstraints => false,
    }
}

/// What a dependent sees of an item it only passes by: another method of the
/// same type, or the module of something it uses.
fn outline(tcx: TyCtxt<'_>, id: LocalDefId) -> u64 {
    let mut digest = Digest::default();
    let kind = tcx.def_kind(id);
    digest.add(format!("{kind:?}").as_bytes());
    digest.number((has_visibility(kind) && tcx.local_visibility(id).is_public()).into());
    if matches!(
        kind,
        DefKind::AssocFn | DefKind::AssocConst | DefKind::AssocTy
    ) {
        let item = tcx.associated_item(id);
        digest.add(
            item.opt_name()
                .map(|name| name.to_string())
                .unwrap_or_default()
                .as_bytes(),
        );
        digest.number(item.is_method().into());
        if item.container != AssocContainer::InherentImpl {
            digest.add(format!("{:?}", tcx.defaultness(id)).as_bytes());
        }
        match item.container {
            AssocContainer::InherentImpl => digest.number(0),
            AssocContainer::Trait => digest.number(1),
            AssocContainer::TraitImpl(Ok(of)) => digest.add(&path_hash(tcx, of)),
            AssocContainer::TraitImpl(Err(_)) => digest.number(2),
        };
    }
    if kind == (DefKind::Impl { of_trait: true }) {
        digest.add(format!("{:?}", tcx.defaultness(id)).as_bytes());
        // As the metadata encoder finds it.
        let id = id.to_def_id();
        if let Ok(mut ancestors) = tcx.trait_def(tcx.impl_trait_id(id)).ancestors(tcx, id)
            && let Some(specialization_graph::Node::Impl(parent)) = ancestors.nth(1)
        {
            digest.add(&path_hash(tcx, parent));
        }
    }
    digest.finish()
}

/// Parts of a definition which are never asked for on their own.
fn part(kind: DefKind) -> bool {
    matches!(
        kind,
        DefKind::LifetimeParam
            | DefKind::TyParam
            | DefKind::ConstParam
            | DefKind::Closure
            | DefKind::AnonConst
            | DefKind::OpaqueTy
            | DefKind::Use
            | DefKind::GlobalAsm
            | DefKind::SyntheticCoroutineBody
    )
}

/// The sections of a map, each of them sorted.
#[derive(Default)]
struct Sections {
    items: Vec<[u64; 5]>,
    names: Vec<[u64; 3]>,
    inherent: Vec<[u64; 3]>,
    impls: Vec<[u64; 5]>,
    exports: Vec<[u64; 1]>,
}

fn halves(hash: [u8; 16]) -> [u64; 2] {
    let (low, high) = hash.split_at(8);
    [low, high].map(|half| u64::from_le_bytes(half.try_into().unwrap()))
}

fn child(tcx: TyCtxt<'_>, child: &ModChild) -> Digest {
    let mut digest = Digest::default();
    digest.add(child.ident.as_str().as_bytes());
    match child.res {
        Res::Def(kind, id) => {
            digest.add(format!("{kind:?}").as_bytes());
            digest.add(&path_hash(tcx, id));
            if let Some(id) = id.as_local() {
                digest.number(outline(tcx, id));
                if kind == DefKind::Struct
                    && let Some((kind, ctor)) = tcx.adt_def(id).non_enum_variant().ctor
                {
                    digest.add(format!("{kind:?}").as_bytes());
                    digest.number(tcx.visibility(ctor).is_public().into());
                }
            }
        }
        res => {
            digest.add(format!("{res:?}").as_bytes());
        }
    }
    for reexport in &child.reexport_chain {
        digest.number(match reexport {
            Reexport::Single(_) => 1,
            Reexport::Glob(_) => 2,
            Reexport::ExternCrate(_) => 3,
            Reexport::MacroUse => 4,
            Reexport::MacroExport => 5,
        });
    }
    digest
}

/// Instead of a name: every trait of a module. Whoever imports them with a
/// glob calls their methods without naming them.
const TRAITS: &str = "all traits";

/// What paths, glob imports and method calls of a dependent can find here.
fn names(tcx: TyCtxt<'_>, out: &mut Sections) {
    for id in tcx.iter_local_def_id() {
        let parent = local_hash(tcx, id);
        match tcx.def_kind(id) {
            DefKind::Mod | DefKind::Enum => {
                let mut traits = Digest::default();
                let mut scope = |child: &ModChild, digest: u64| {
                    if let Res::Def(DefKind::Trait | DefKind::TraitAlias, _) = child.res {
                        traits.number(digest);
                    }
                };
                let ambiguous = tcx.resolutions(()).ambig_module_children.get(&id);
                for entry in ambiguous.into_iter().flatten() {
                    scope(&entry.main, 1);
                    scope(&entry.second, 2);
                    let mut digest = child(tcx, &entry.main);
                    digest.number(child(tcx, &entry.second).finish());
                    out.names
                        .push([name(entry.main.ident.as_str()), parent, digest.finish()]);
                }
                for entry in tcx.module_children_local(id) {
                    if entry.vis.is_public() {
                        let digest = child(tcx, entry).finish();
                        scope(entry, digest);
                        out.names.push([name(entry.ident.as_str()), parent, digest]);
                    }
                }
                out.names.push([name(TRAITS), parent, traits.finish()]);
            }
            DefKind::Trait => {
                for &item in tcx.associated_item_def_ids(id) {
                    let mut digest = Digest::default();
                    digest.add(&path_hash(tcx, item));
                    digest.number(outline(tcx, item.expect_local()));
                    let item = tcx.associated_item(item);
                    if let Some(own) = item.opt_name() {
                        out.names
                            .push([name(own.as_str()), parent, digest.finish()]);
                    }
                }
            }
            _ => {}
        }
    }
}

fn impls(tcx: TyCtxt<'_>, out: &mut Sections) {
    for (&of, impls) in &tcx.crate_inherent_impls(()).0.inherent_impls {
        for &id in impls {
            for &item in tcx.associated_item_def_ids(id) {
                let Some(own) = tcx.associated_item(item).opt_name() else {
                    continue;
                };
                if !tcx.visibility(item).is_public() {
                    continue;
                }
                let mut digest = Digest::default();
                digest.add(&path_hash(tcx, id));
                digest.add(&path_hash(tcx, item));
                digest.number(outline(tcx, item.expect_local()));
                out.inherent
                    .push([name(own.as_str()), local_hash(tcx, of), digest.finish()]);
            }
        }
    }
    for (&of, impls) in tcx.all_local_trait_impls(()) {
        let [low, high] = halves(path_hash(tcx, of));
        for &id in impls {
            let this = tcx.impl_trait_header(id).trait_ref.instantiate_identity();
            let this = this.skip_norm_wip().self_ty();
            let this = simplify_type(tcx, this, TreatParams::InstantiateWithInfer);
            let mut digest = Digest::default();
            digest.add(&path_hash(tcx, id.to_def_id()));
            digest.number(outline(tcx, id));
            // An impl for anything else can apply to types a dependent
            // never had to look up. Nor does it look at an impl which is
            // for another kind of type than the one it has.
            let [this_low, this_high] = match this {
                Some(SimplifiedType::Adt(adt)) => halves(path_hash(tcx, adt)),
                _ => {
                    match this.and_then(SimplifiedType::def) {
                        Some(of) => digest.add(&path_hash(tcx, of)),
                        None => digest.add(format!("{this:?}").as_bytes()),
                    };
                    [0; 2]
                }
            };
            out.impls
                .push([low, high, this_low, this_high, digest.finish()]);
        }
    }
}

pub(super) fn write(
    tcx: TyCtxt<'_>,
    lineage: u64,
    header: &[u8; 32],
    files: &[u64],
    proof: &Proof,
    numbers: Vec<[u64; 2]>,
) -> Vec<u8> {
    let mut out = Sections::default();
    for id in tcx.iter_local_def_id() {
        let item = proof.items.get(&id);
        let kind = tcx.def_kind(id);
        if item.is_none() && part(kind) {
            continue;
        }
        let mut item = item.copied().unwrap_or_default();
        if let Some(table) = locations::table(tcx, id) {
            item.body = name(&format!("{} {table}", item.body));
        }
        let outline = if part(kind) { 1 } else { outline(tcx, id) };
        let hash = local_hash(tcx, id);
        out.items
            .push([hash, outline, item.definition, item.body, item.located]);
    }
    for (index, &file) in files.iter().enumerate() {
        out.items.push([file_key(index as u32), file, 0, 0, 0]);
    }
    names(tcx, &mut out);
    impls(tcx, &mut out);
    let symbols = tcx.exported_non_generic_symbols(LOCAL_CRATE).iter();
    for (symbol, _) in symbols.chain(tcx.exported_generic_symbols(LOCAL_CRATE)) {
        let symbol = symbol.symbol_name_for_local_instance(tcx);
        if !locations::is_table(symbol.name) {
            out.exports.push([name(symbol.name)]);
        }
    }

    let mut bytes = Vec::new();
    bytes.extend(lineage.to_le_bytes());
    let mut shared = blake3::Hasher::new();
    shared.update(header).update(&proof.crate_items);
    // An executable refers to these whether or not anything uses them.
    for (symbol, info) in tcx.exported_non_generic_symbols(LOCAL_CRATE) {
        if extern_symbol(info) {
            let symbol = symbol.symbol_name_for_local_instance(tcx);
            shared.update(&name(symbol.name).to_le_bytes());
            shared.update(format!("{info:?}").as_bytes());
        }
    }
    bytes.extend(&shared.finalize().as_bytes()[..16]);
    bytes.push(proof.transparent.into());
    section(&mut bytes, out.items);
    section(&mut bytes, out.names);
    section(&mut bytes, out.inherent);
    section(&mut bytes, out.impls);
    section(&mut bytes, out.exports);
    section(&mut bytes, numbers);
    let content = blake3::hash(&bytes);
    [MAGIC, &content.as_bytes()[..16], &bytes].concat()
}

fn section<const N: usize>(bytes: &mut Vec<u8>, mut entries: Vec<[u64; N]>) {
    entries.sort_unstable();
    bytes.extend((entries.len() as u32).to_le_bytes());
    for number in entries.iter().flatten() {
        bytes.extend(number.to_le_bytes());
    }
}
