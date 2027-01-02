//! Where the definitions of a merged module come from, to write it as one
//! object per codegen unit again.

use crate::{DataId, Linkage, Module, ModuleDecls, Symbol};
use rustc_hash::{FxHashMap, FxHashSet};
use std::collections::BTreeMap;

/// The codegen units that were merged into a module.
///
/// The optimizer wants a crate in one module, and the linker wants it in
/// several objects: it loads an archive member as a whole, so a definition
/// nothing refers to must not be in the object of one that is referred to,
/// unless the codegen unit already put them together. The functions' units
/// are in [`ModuleDecls::home`](crate::ModuleDecls::home), as indices of
/// [`Units::names`].
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct Units {
    /// The names of the units, in the order of the merge.
    pub names: Vec<String>,
    /// The unit of each data object, sorted by name. Not in it: anonymous
    /// constants, and names that several units define.
    datas: Vec<(String, u32)>,
    /// Names imported weakly by at least one unit, even if another defines them.
    imports: BTreeMap<String, ImportUses>,
    /// What keeps the names of this crate's local symbols apart from other
    /// crates' once several of its objects share them. Upper case
    /// hexadecimal digits: demanglers drop a `.llvm.` suffix made of them.
    pub tag: String,
}

/// The binding of a symbol before merging its declarations.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash, serde::Serialize)]
pub struct ImportUses {
    /// (unit, weak) in unit order. References from the defining unit
    /// require the definition even when its own linkage is weak.
    declarations: Vec<(u32, bool)>,
    /// For mixed bindings, whether each source reached only weak uses.
    sources: BTreeMap<String, bool>,
}

impl ImportUses {
    /// A strong consumer or an inlined strong reference takes precedence.
    /// For newly generated code, fall back to the consumers' declarations.
    pub fn is_weak(&self, source: &str, consumers: &[u32]) -> bool {
        let mut matched = false;
        for &(unit, weak) in &self.declarations {
            if consumers.binary_search(&unit).is_ok() {
                if !weak {
                    return false;
                }
                matched = true;
            }
        }
        self.sources.get(source).copied().unwrap_or_else(|| matched || self.only_weak())
    }

    fn only_weak(&self) -> bool {
        self.declarations.iter().all(|&(_, weak)| weak)
    }
}

impl Units {
    /// `datas`: every data object that a unit defines under a name of its
    /// own, with the unit.
    pub fn new(names: Vec<String>, mut datas: Vec<(String, u32)>, tag: String) -> Self {
        datas.sort_unstable();
        let mut kept: Vec<(String, u32)> = Vec::with_capacity(datas.len());
        for run in datas.chunk_by(|a, b| a.0 == b.0) {
            if let [one] = run {
                kept.push(one.clone());
            }
        }
        Self { names, datas: kept, imports: BTreeMap::new(), tag }
    }

    /// Merge the units while preserving each reference's original binding
    /// and the final names of local symbols.
    pub fn merge(names: Vec<String>, modules: Vec<Module>, tag: String) -> Result<(Module, Self), String> {
        let datas = modules.iter().enumerate().flat_map(|(unit, m)| {
            let own = m.decls.datas.iter().filter(|d| d.linkage.is_definition() && !d.name.starts_with("__forge_alloc."));
            own.map(move |d| (d.name.clone(), unit as u32))
        });
        let mut units = Self::new(names, datas.collect(), tag);
        let declarations = modules.iter().enumerate().flat_map(|(unit, m)| {
            let funcs = m.decls.funcs.iter().map(|d| (&d.name, d.linkage));
            let datas = m.decls.datas.iter().map(|d| (&d.name, d.linkage));
            funcs.chain(datas).filter_map(move |(name, linkage)| match linkage {
                Linkage::Local => None, // A different symbol even if the spelling matches.
                Linkage::WeakImport => Some((name, unit as u32, true)),
                _ => Some((name, unit as u32, false)),
            })
        });
        for (name, _, _) in declarations.clone().filter(|&(_, _, weak)| weak) {
            units.imports.entry(name.clone()).or_default();
        }
        if !units.imports.is_empty() {
            for (name, unit, weak) in declarations {
                if let Some(by) = units.imports.get_mut(name) {
                    by.declarations.push((unit, weak));
                }
            }
        }
        let mut users = units.imports.values().any(|uses| !uses.only_weak()).then(Users::default);
        let module = crate::module::merge_with_users(modules, users.as_mut())?;
        if let Some(users) = users {
            units.record_sources(&module.decls, &users);
        }
        Ok((module, units))
    }

    /// Inlining can replace a reference to a helper or a pointer cell with
    /// a reference to the import itself. Walk backwards from mixed imports
    /// using the merged IDs, then save names once all renames are final.
    fn record_sources(&mut self, decls: &ModuleDecls, users: &Users) {
        for (name, uses) in &mut self.imports {
            if uses.only_weak() {
                continue;
            }
            let target = decls.func_by_name(name).map(Symbol::Func).or_else(|| decls.data_by_name(name).map(Symbol::Data));
            let Some(target) = target else { continue };
            let Some(direct) = users.by_target.get(&target) else { continue };
            let mut stack = direct.clone();
            let mut seen = FxHashSet::default();
            while let Some((source, weak)) = stack.pop() {
                // A recursive call inside the definition cannot strengthen
                // a weak reference to the definition from another unit.
                if source != target && seen.insert((source, weak))
                    && let Some(by) = users.by_target.get(&source)
                {
                    // A path is strong only if every edge is strong. Keep
                    // visiting weak paths for callers with no declaration.
                    stack.extend(by.iter().map(|&(caller, edge_weak)| (caller, weak || edge_weak)));
                }
            }
            for &(source, weak) in &seen {
                if !weak || !seen.contains(&(source, false)) {
                    uses.sources.insert(decls.symbol_name(source).to_owned(), weak);
                }
            }
        }
    }

    /// Symbols imported weakly by one or more units.
    pub fn weak_imports(&self) -> impl Iterator<Item = (&str, &ImportUses)> {
        self.imports.iter().map(|(name, uses)| (name.as_str(), uses))
    }

    /// Separately built static libraries can have the same stable crate ID.
    /// Include the compiled bodies, relocations and data in the namespace.
    pub fn promotion_tag(&self, decls: &ModuleDecls, code: impl serde::Serialize) -> String {
        let digest = crate::body_cache::hash_value(&(self, decls, code));
        let content = u128::from_le_bytes(digest[..16].try_into().unwrap());
        format!("{}{content:032X}", self.tag)
    }

    /// The unit that defines the data object `name`, when it is only one.
    pub fn of_data(&self, name: &str) -> Option<u32> {
        let i = self.datas.binary_search_by(|(n, _)| n.as_str().cmp(name)).ok()?;
        Some(self.datas[i].1)
    }
}

/// Original references, collected one unit at a time before its declarations
/// are consumed. A later unit can still rename any earlier local.
#[derive(Default)]
pub(crate) struct Users {
    pending: Vec<(Symbol, Symbol, bool)>,
    by_target: FxHashMap<Symbol, Vec<(Symbol, bool)>>,
}

impl Users {
    pub(crate) fn collect(&mut self, m: &Module) {
        let mut record = |source, target| {
            let weak = match target {
                Symbol::Func(f) => m.decls.func(f).linkage,
                Symbol::Data(d) => m.decls.data(d).linkage,
            } == Linkage::WeakImport;
            self.pending.push((source, target, weak));
        };
        for (id, body) in m.defined_funcs() {
            for target in crate::body_cache::function_symbols(body) {
                record(Symbol::Func(id), target);
            }
        }
        for (id, d) in m.decls.datas.iter().enumerate() {
            for r in &d.relocs {
                record(Symbol::Data(DataId::new(id)), r.target);
            }
        }
    }

    pub(crate) fn remap(&mut self, map: impl Fn(Symbol) -> Symbol) {
        for (source, target, weak) in self.pending.drain(..) {
            self.by_target.entry(map(target)).or_default().push((map(source), weak));
        }
    }
}

#[test]
fn earlier_local_and_later_export_have_distinct_call_paths() {
    let parts = [
        "decl @hook() -> i64 weak_import
func @helper() -> i64 local {
block0:
  p = symbol_addr @hook
  return p
}",
        "func @hook() -> i64 export {
block0:
  p = symbol_addr @hook
  return p
}
func @helper() -> i64 export {
block0:
  p = call @hook()
  return p
}",
        "decl @hook() -> i64 weak_import
decl @helper() -> i64 import
func @caller() -> i64 export {
block0:
  p = call @helper()
  return p
}",
    ]
    .map(|s| crate::parse::parse_module(s).unwrap());
    let (module, units) = Units::merge(["a", "b", "c"].map(String::from).into(), parts.into(), String::new()).unwrap();
    let uses = &units.imports["hook"];
    assert!(module.decls.func_by_name("helper.m1").is_some());
    assert!(uses.is_weak("helper.m1", &[]));
    assert!(!uses.is_weak("helper", &[]));
    // Inlining the export into a caller with a weak declaration still
    // brings the defining unit's strong call with it.
    assert!(!uses.is_weak("caller", &[2]));
}
