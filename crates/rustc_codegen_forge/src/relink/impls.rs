//! Name the impls of a crate by what they are, not by where they stand.
//!
//! An impl has no name of its own, so rustc counts those of a module, and so
//! it does with the `const _` that many derives put theirs in. Derived impls
//! come after all others. One more of either kind then renames later ones,
//! with the symbols of their functions, and every crate which uses those has
//! to be compiled again.
//!
//! [`rename`] runs right after name resolution, when definitions exist but
//! nothing has asked for their names yet. It replaces the count by a hash of
//! the trait and the type. An inherent impl goes by its type, and if there are
//! more of them also by an item in it; it keeps the number it had as long as
//! one item is still there. Any numbers do for rustc, as long as they differ.

use rustc_ast as ast;
use rustc_ast_pretty::pprust;
use rustc_data_structures::fx::{FxHashMap, FxHashSet};
use rustc_data_structures::stable_hash::StableHasher;
use rustc_data_structures::unhash::UnhashSet;
use rustc_hashes::Hash64;
use rustc_hir::def_id::{LOCAL_CRATE, LocalDefId};
use rustc_hir::definitions::{DefPathData, Definitions, PerParentDisambiguatorState};
use rustc_middle::middle::resolve::ResolverAstLowering;
use rustc_middle::ty::TyCtxt;
use rustc_span::{Symbol, kw};
use std::hash::Hash;

struct Found {
    /// What it could be called, the preferred one first.
    names: Vec<String>,
    /// By which to recognize an inherent impl.
    items: Option<Vec<Symbol>>,
}

type Names = FxHashMap<LocalDefId, Found>;

fn found(item: &ast::Impl) -> Found {
    let ty = pprust::ty_to_string(&item.self_ty);
    if let Some(of) = &item.of_trait {
        let path = pprust::path_to_string(&of.trait_ref.path);
        return Found {
            names: vec![format!("{path} for {ty}")],
            items: None,
        };
    }
    let items = item.items.iter().filter_map(|item| item.kind.ident());
    let items: Vec<_> = items.map(|name| name.name).collect();
    let mut names = vec![ty];
    for item in &items {
        names.push(format!("{}::{item}", names[0]));
    }
    Found {
        names,
        items: Some(items),
    }
}

/// Statements of the block a `const _` consists of.
fn statements(item: &ast::ConstItem) -> impl Iterator<Item = &ast::Item> {
    let block = match item.body.as_deref() {
        Some(ast::Expr {
            kind: ast::ExprKind::Block(block, _),
            ..
        }) => Some(block),
        _ => None,
    };
    block
        .into_iter()
        .flat_map(|block| &block.stmts)
        .filter_map(|statement| match &statement.kind {
            ast::StmtKind::Item(item) => Some(&**item),
            _ => None,
        })
}

fn collect(resolver: &ResolverAstLowering<'_>, item: &ast::Item, names: &mut Names) {
    let found = match &item.kind {
        ast::ItemKind::Mod(_, _, ast::ModKind::Loaded(items, ..)) => {
            for item in items {
                collect(resolver, item, names);
            }
            return;
        }
        ast::ItemKind::Impl(item) => found(item),
        ast::ItemKind::Const(item) if item.ident.name == kw::Underscore => {
            let mut inside = vec![];
            for item in statements(item) {
                collect(resolver, item, names);
                if let ast::ItemKind::Impl(item) = &item.kind {
                    let found = found(item);
                    // Others can have an impl of the same type.
                    let skip = found.items.is_some_and(|items| !items.is_empty());
                    inside.extend(found.names.into_iter().skip(skip.into()));
                }
            }
            Found {
                names: inside,
                items: None,
            }
        }
        _ => return,
    };
    if let Some(owner) = resolver.owners.get(&item.id)
        && !found.names.is_empty()
    {
        names.insert(owner.def_id, found);
    }
}

/// Never the largest number, after which rustc could not count on.
fn number(name: &str, again: u32) -> u32 {
    let hash = blake3::hash(format!("{name}#{again}").as_bytes());
    u32::from_le_bytes(hash.as_bytes()[..4].try_into().unwrap()) >> 1
}

/// As `DefKey::compute_stable_hash`.
pub(super) fn path_hash(parent: Hash64, data: DefPathData, name: Option<&str>, number: u32) -> u64 {
    let mut hasher = StableHasher::new();
    parent.hash(&mut hasher);
    std::mem::discriminant(&data).hash(&mut hasher);
    if let Some(name) = name {
        name.hash(&mut hasher);
    }
    number.hash(&mut hasher);
    hasher.finish::<Hash64>().as_u64()
}

/// Makes `create_def` give out a certain number.
#[derive(Default)]
struct Next(PerParentDisambiguatorState);

impl Next {
    fn set(&mut self, data: DefPathData, number: u32) -> &mut PerParentDisambiguatorState {
        type Counts = FxHashMap<DefPathData, u32>;
        const { assert!(size_of::<Counts>() == size_of::<PerParentDisambiguatorState>()) };
        // SAFETY: these counts are all there is in the state of a rustc
        // without debug assertions, as the size confirms.
        let counts = unsafe { &mut *std::ptr::from_mut(&mut self.0).cast::<Counts>() };
        counts.clear();
        counts.insert(data, number);
        &mut self.0
    }
}

/// `seen` has the path hashes of an earlier build.
pub(super) fn rename(
    tcx: TyCtxt<'_>,
    resolver: &ResolverAstLowering<'_>,
    krate: &ast::Crate,
    seen: &UnhashSet<u64>,
) {
    let mut names = Names::default();
    for item in &krate.items {
        collect(resolver, item, &mut names);
    }
    if names.is_empty() {
        return;
    }
    let mut table = tcx.untracked().definitions.write();
    let underscore = DefPathData::ValueNs(kw::Underscore);
    let mut taken = FxHashSet::default();
    for (id, key, _) in table.enumerated_keys_and_path_hashes() {
        let data = key.disambiguated_data;
        if [DefPathData::Impl, underscore].contains(&data.data)
            && !names.contains_key(&LocalDefId {
                local_def_index: id,
            })
        {
            taken.insert((key.parent, data.data, data.disambiguator));
        }
    }

    let mut renamed = Definitions::new(tcx.stable_crate_id(LOCAL_CRATE));
    let mut next = Next::default();
    for (id, key, _) in table.enumerated_keys_and_path_hashes().skip(1) {
        let parent = LocalDefId {
            local_def_index: key.parent.unwrap(),
        };
        let data = key.disambiguated_data.data;
        let mut count = key.disambiguated_data.disambiguator;
        if let Some(found) = names.get(&LocalDefId {
            local_def_index: id,
        }) {
            let above = renamed.def_path_hash(parent).local_hash();
            let name = data.get_opt_name();
            let hash = |number| path_hash(above, data, name.as_ref().map(Symbol::as_str), number);
            let known = |number: &u32| seen.contains(&hash(*number));
            let same = |number: &u32| match &found.items {
                None => known(number),
                Some(items) => items.iter().any(|&item| {
                    let above = Hash64::new(hash(*number));
                    let data = DefPathData::ValueNs(item);
                    seen.contains(&path_hash(above, data, Some(item.as_str()), 0))
                }),
            };
            let free = |number: &u32| !taken.contains(&(key.parent, data, *number));
            let numbers = || {
                let numbers = found.names.iter().map(|name| number(name, 0));
                numbers.filter(free)
            };
            count = numbers()
                .find(same)
                // A known one may belong to an impl further down.
                .or_else(|| numbers().find(|number| !known(number)))
                .or_else(|| numbers().next())
                .or_else(|| (1..).map(|again| number(&found.names[0], again)).find(free))
                .unwrap();
            taken.insert((key.parent, data, count));
        }
        renamed.create_def(parent, data, next.set(data, count));
    }
    *table = renamed;
}
