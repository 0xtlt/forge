//! Closed components of a native link. The object graph is a proposal only:
//! code generation can erase references that the optimizer would still see.
//! Every participating module must pass [`policy`] before a split is valid.

use crate::program::{Symbols, Visible, is_runtime, level};
use forge_ir::{InstData, Linkage, Module};
use rustc_hash::{FxHashMap, FxHashSet};

pub struct Component {
    /// Indices in the original load order.
    pub members: Vec<usize>,
    /// One flag per strong definition, in member and symbol-table order.
    /// This is also the entire native resolution input to this component.
    pub roots: Vec<u8>,
}

/// Each pair gives a loaded object's symbols and whether it participates in LTO.
/// Connect both ends of every reference, including one-way calls. A component
/// owns every definition it uses. Native callers may root definitions in any
/// number of components, but never supply a competing definition.
pub fn components(objects: &[(&Symbols, bool)], visible: &Visible) -> Option<Vec<Component>> {
    let mut owners = FxHashMap::default();
    let mut native = FxHashSet::default();
    for (i, &(s, lto)) in objects.iter().enumerate() {
        if !lto {
            native.extend(&s.used);
            continue;
        }
        if s.foreign || s.constructors || !s.sections.is_empty() || !s.weak.is_empty() || s.strong.is_empty() {
            return None;
        }
        for name in &s.strong {
            if owners.insert(name, i).is_some() {
                return None;
            }
        }
    }

    let mut edges = vec![Vec::new(); objects.len()];
    for (i, &(s, lto)) in objects.iter().enumerate() {
        if lto {
            for name in &s.used {
                let &j = owners.get(name)?;
                edges[i].push(j);
                edges[j].push(i);
            }
        } else if s.defined().any(|name| owners.contains_key(name)) {
            return None;
        }
    }

    let mut seen = vec![false; objects.len()];
    let mut parts = Vec::new();
    for (i, &(_, lto)) in objects.iter().enumerate() {
        if !lto || seen[i] {
            continue;
        }
        let mut members = vec![i];
        seen[i] = true;
        let mut at = 0;
        while at < members.len() {
            for &next in &edges[members[at]] {
                if !std::mem::replace(&mut seen[next], true) {
                    members.push(next);
                }
            }
            at += 1;
        }
        members.sort_unstable();
        let roots: Vec<_> = members.iter().flat_map(|&j| &objects[j].0.strong)
            .map(|name| u8::from(visible.exported || visible.names.contains(name) || native.contains(name))).collect();
        if !roots.contains(&1) {
            return None;
        }
        parts.push(Component { members, roots });
    }
    (parts.len() > 1).then_some(parts)
}

/// Settings that would otherwise be combined across components by the
/// program linker. Kept next to the object so a hit needs no IR decode.
pub type Policy = [u8; 8];

/// Only plain, strong function definitions with direct calls. In particular
/// check *declarations*, including imports optimized out of the input object.
/// All flags combined by try_merge_modules and the program optimization level
/// must agree across the split, including on hits. Debug units stay together.
pub fn policy(m: &Module, symbols: &Symbols) -> Option<Policy> {
    let d = &m.decls;
    if d.ptr_32 || d.msvc_eh || d.debug.is_some() || d.personality.is_some()
        || !d.datas.is_empty() || !d.data_aliases.is_empty() || !d.func_aliases.is_empty() || !d.undefined.is_empty()
    {
        return None;
    }
    let mut definitions: FxHashSet<_> = symbols.strong.iter().collect();
    let mut imports: FxHashSet<_> = symbols.used.iter().collect();
    for f in &d.funcs {
        if f.used || f.group().is_some() || f.name.starts_with('\x01') || is_runtime(&f.name) {
            return None;
        }
        match f.linkage {
            Linkage::Export if definitions.remove(&f.name) => {}
            Linkage::Import if imports.remove(&f.name) => {}
            _ => return None,
        }
    }
    if !definitions.is_empty() || !imports.is_empty() || m.bodies.iter().flatten().any(|b| b.eh.is_some() || b.insts.iter().any(|inst| {
        matches!(inst, InstData::CallIndirect { .. } | InstData::SymbolAddr { .. } | InstData::TlsAddr { .. })
    })) {
        return None;
    }
    let (opt, size) = level(m);
    Some([opt, size as u8, d.unwind as u8, d.no_trap_after_noreturn as u8, d.unreachable_traps as u8,
        d.commute_float_nans as u8, d.unordered_float_zeros as u8, d.probe_stack_4k as u8 | ((d.join_loads as u8) << 1)])
}
