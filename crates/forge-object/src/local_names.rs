//! Preserve the Rust v0 item path of object-local functions. The optional
//! instantiating crate disambiguates copies that can meet at link time.

use forge_codegen::CompiledFunction;
use forge_ir::{FuncId, Linkage, ModuleDecls};
use rustc_hash::FxHashMap;

fn item_path(name: &str) -> Option<&str> {
    if !name.starts_with("_R") || name.contains(['.', '$']) {
        return None;
    }
    // rustc emits the instantiating crate either literally (a disambiguated
    // crate-root) or as a backreference. Validate both complete paths with
    // the v0 parser: these letters can also occur inside an identifier.
    let candidates = [name.rfind("Cs"), name.rfind('B')];
    let mut name_valid = None;
    for at in candidates.into_iter().flatten() {
        let prefix = &name[..at];
        if rustc_demangle::try_demangle(prefix).is_ok() {
            if *name_valid.get_or_insert_with(|| rustc_demangle::try_demangle(name).is_ok()) {
                return Some(prefix);
            }
            return None;
        }
    }
    None
}

pub(crate) fn local_names<'a>(
    decls: &'a ModuleDecls,
    funcs: &[(FuncId, CompiledFunction)],
    fcanon: &[u32],
) -> FxHashMap<FuncId, &'a str> {
    let mut names = FxHashMap::default();
    if !decls.whole_program || decls.debug.is_some() {
        return names;
    }
    let mut owners = FxHashMap::default();
    for (k, (id, _)) in funcs.iter().enumerate() {
        if fcanon[k] != k as u32 {
            continue;
        }
        let d = decls.func(*id);
        if d.linkage == Linkage::Local
            && let Some(path) = item_path(&d.name)
            && decls.func_by_name(path).is_none()
            && decls.data_by_name(path).is_none()
        {
            // Reserve the shortened name for one definition. Keeping the
            // longest removable suffix saves the most string-table bytes.
            owners
                .entry(path)
                .and_modify(|owner| {
                    if decls.func(*owner).name.len() < d.name.len() {
                        *owner = *id;
                    }
                })
                .or_insert(*id);
        }
    }
    for (name, owner) in owners {
        names.insert(owner, name);
    }
    names
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_ir::Module;

    #[test]
    fn private_unique_item_paths_preserve_demangling() {
        let mut m = Module::new();
        m.decls.whole_program = true;
        let names = [
            ("_RNvC3foo3oneCs_3bar", Linkage::Local),
            ("_RNvC3foo3twoB2_", Linkage::Local),
            ("_RNvC3foo3dupCs_3bar", Linkage::Local),
            ("_RNvC3foo3dupCs_3baz", Linkage::Local),
            ("_RNvC3foo3pubCs_3bar", Linkage::Export),
            ("_RNvC3foo8abCs_3zz", Linkage::Local),
            ("_RNvC3foo3oldCs_3bar", Linkage::Local),
            ("_RNvC3foo3old", Linkage::Import),
        ];
        let funcs: Vec<_> = names
            .iter()
            .map(|(name, linkage)| {
                let id = m.declare_func(name, Default::default(), *linkage);
                (id, CompiledFunction::default())
            })
            .collect();
        let fcanon: Vec<u32> = (0..funcs.len() as u32).collect();
        let short = local_names(&m.decls, &funcs, &fcanon);
        assert_eq!(short.len(), 3);
        // One of the instantiations can use the path. Its sibling retains
        // its full spelling, so addresses remain distinguishable by name.
        assert_eq!(short[&funcs[2].0], "_RNvC3foo3dup");
        assert!(!short.contains_key(&funcs[3].0));
        for (i, expected) in ["_RNvC3foo3one", "_RNvC3foo3two"].iter().enumerate() {
            let value = short[&funcs[i].0];
            assert_eq!(value, *expected);
            assert_eq!(
                rustc_demangle::demangle(value).to_string(),
                rustc_demangle::demangle(names[i].0).to_string()
            );
        }
        m.decls.debug = Some(Default::default());
        assert!(local_names(&m.decls, &funcs, &fcanon).is_empty());
    }
}
