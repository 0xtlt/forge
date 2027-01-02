//! Where the definitions of a merged module come from, to write it as one
//! object per codegen unit again.

use crate::{Linkage, Module, ModuleDecls};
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
    /// Only names imported both weakly and strongly need fixing after merge.
    /// Each entry records (unit, weak) in unit order.
    imports: BTreeMap<String, Vec<(u32, bool)>>,
    /// What keeps the names of this crate's local symbols apart from other
    /// crates' once several of its objects share them. Upper case
    /// hexadecimal digits: demanglers drop a `.llvm.` suffix made of them.
    pub tag: String,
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

    /// Capture the declarations whose provenance would be lost in a merge.
    pub fn from_modules(names: Vec<String>, modules: &[Module], tag: String) -> Self {
        let datas = modules.iter().enumerate().flat_map(|(unit, m)| {
            let own = m.decls.datas.iter().filter(|d| d.linkage.is_definition() && !d.name.starts_with("__forge_alloc."));
            own.map(move |d| (d.name.clone(), unit as u32))
        });
        let mut units = Self::new(names, datas.collect(), tag);
        let imports = modules.iter().enumerate().flat_map(|(unit, m)| {
            let funcs = m.decls.funcs.iter().map(|d| (&d.name, d.linkage));
            let datas = m.decls.datas.iter().map(|d| (&d.name, d.linkage));
            funcs.chain(datas).filter_map(move |(name, linkage)| match linkage {
                Linkage::WeakImport => Some((name, unit as u32, true)),
                Linkage::Import => Some((name, unit as u32, false)),
                _ => None,
            })
        });
        for (name, _, _) in imports.clone().filter(|&(_, _, weak)| weak) {
            units.imports.entry(name.clone()).or_default();
        }
        if !units.imports.is_empty() {
            for (name, unit, weak) in imports {
                if let Some(by) = units.imports.get_mut(name) {
                    by.push((unit, weak));
                }
            }
            units.imports.retain(|_, by| by.iter().any(|&(_, weak)| !weak));
        }
        units
    }

    /// Imports whose strength varies between units.
    pub fn mixed_imports(&self) -> impl Iterator<Item = (&str, &[(u32, bool)])> {
        self.imports.iter().map(|(name, by)| (name.as_str(), by.as_slice()))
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
