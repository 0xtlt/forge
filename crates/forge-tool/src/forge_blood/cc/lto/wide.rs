//! Expose a costly loop call to the existing inliner. Only the body moves.
//! Data and runtime calls must still resolve to their original ELF symbols.
use super::Unit;
use forge::ir::{
    ArgPurpose, CallConv, DataDecl, DataId, DataKind, FuncDecl, FuncId, InlineHint, InstData,
    Linkage, Module, OptSize, Symbol, Type,
};
use std::collections::BTreeSet;

fn address_taken(m: &Module, id: FuncId) -> bool {
    let target = Symbol::Func(id);
    m.decls
        .datas
        .iter()
        .any(|d| d.relocs.iter().any(|r| r.target == target))
        || m.defined_funcs().any(|(_, f)| {
            f.insts
                .iter()
                .any(|i| matches!(i, InstData::SymbolAddr { sym, .. } if *sym == target))
        })
}

fn compatible(a: &FuncDecl, b: &FuncDecl) -> bool {
    a.sig == b.sig
        && a.target_features == b.target_features
        && a.nounwind
        && b.nounwind
        && a.noreturn == b.noreturn
        && a.nocapture == b.nocapture
        && a.sig.variadic_from.is_none()
}

// An always-inline hint applies to the whole module, not just the hot edge.
// Bound the total number of copies and check every caller's CPU features.
fn eligible(caller: &Module, dest: FuncId, source: &Module, id: FuncId) -> bool {
    let decl = source.decls.func(id);
    let old = caller.decls.func(dest);
    if decl.linkage != Linkage::Hidden
        || old.linkage != Linkage::Import
        || !compatible(decl, old)
        || decl.sig.call_conv != CallConv::Fast
        || decl.sig.params.iter().chain(&decl.sig.returns).any(|p| {
            p.purpose != ArgPurpose::Normal
                || !matches!(p.ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        })
        || [decl, old].iter().any(|d| {
            d.noreturn
                || d.cold
                || d.inline == InlineHint::Never
                || d.comdat.is_some()
                || d.used
                || d.drop_glue
        })
        || caller.decls.data_by_name(&decl.name).is_some()
        || address_taken(source, id)
        || address_taken(caller, dest)
    {
        return false;
    }
    let mut sites = 0;
    for (from, f) in caller.defined_funcs() {
        for (_, inst) in f.layout_insts() {
            if matches!(*f.inst(inst), InstData::Call { callee, .. } if callee == dest) {
                sites += 1;
                if sites > 4
                    || f.has_returns_twice
                    || f.eh.is_some()
                    || f.opt_size != OptSize::None
                    || f.opt_cap != 3
                    || !decl.target_features_compatible_with(caller.decls.func(from))
                {
                    return false;
                }
            }
        }
    }
    sites > 0
}

fn function(
    caller: &mut Module,
    provider: &Unit,
    dep: &FuncDecl,
    added: &mut BTreeSet<String>,
) -> Option<FuncId> {
    if !matches!(dep.linkage, Linkage::Import | Linkage::AvailableExternally)
        || !dep.nounwind
        || dep.sig.variadic_from.is_some()
        || caller.decls.data_by_name(&dep.name).is_some()
    {
        return None;
    }
    let existing = caller.decls.func_by_name(&dep.name);
    if let Some(other) = existing {
        let d = caller.decls.func(other);
        if !compatible(dep, d) || dep.inline == InlineHint::Never && d.inline != InlineHint::Never {
            return None;
        }
        // A copy in the provider may refer to a definition owned by this caller.
        if d.linkage == Linkage::Hidden {
            return Some(other);
        }
        if d.linkage != Linkage::Import {
            return None;
        }
    }
    if dep.linkage != Linkage::Import || !provider.symbols.used.contains(&dep.name) {
        return None;
    }
    added.insert(dep.name.clone());
    Some(existing.unwrap_or_else(|| {
        let other = caller.declare_func(&dep.name, dep.sig.clone(), Linkage::Import);
        caller.decls.funcs[other.index()] = dep.clone();
        other
    }))
}

// Keep source locations (including weak COMDATs) in the owner. Never copy
// the initializer, its relocations, or the choice of prevailing definition.
fn data(
    caller: &mut Module,
    provider: &Unit,
    d: &DataDecl,
    added: &mut BTreeSet<String>,
) -> Option<DataId> {
    let &(info, other) = provider.definitions.get(&d.name)?;
    if d.kind != DataKind::ReadOnly
        || !d.linkage.is_hidden()
        || d.comdat.as_deref().is_some_and(|group| group != d.name)
        || caller.decls.func_by_name(&d.name).is_some()
        || info & 15 != object::elf::STT_OBJECT
        || other & 3 != object::elf::STV_HIDDEN
    {
        return None;
    }
    added.insert(d.name.clone());
    if let Some(id) = caller.decls.data_by_name(&d.name) {
        let existing = &caller.decls.datas[id.index()];
        return (existing.kind == d.kind
            && existing.linkage == Linkage::Import
            && existing.elf_hidden)
            .then_some(id);
    }
    let id = caller.declare_data(&d.name, Linkage::Import, d.kind);
    caller.decls.datas[id.index()].elf_hidden = true;
    Some(id)
}

// Work on a private clone. A failed remap discards all partial declarations.
pub(super) fn import(caller: &mut Module, provider: &Unit, name: &str) -> Option<BTreeSet<String>> {
    let source = &provider.module;
    let id = source.decls.func_by_name(name)?;
    let dest = caller.decls.func_by_name(name)?;
    let body = source.body(id)?;
    if body.has_returns_twice
        || body.eh.is_some()
        || body.opt_size != OptSize::None
        || body.opt_cap != 3
        || body.insts.len() > 512
        || body.slots.iter().map(|s| u64::from(s.size)).sum::<u64>() > 4096
        || !eligible(caller, dest, source, id)
    {
        return None;
    }
    let mut added = BTreeSet::new();
    let mut body = body.clone();
    body.locs.clear();
    for inst in &mut body.insts {
        match inst {
            InstData::Call { callee, .. } => {
                *callee = function(caller, provider, source.decls.func(*callee), &mut added)?;
            }
            InstData::SymbolAddr {
                sym: Symbol::Data(d),
                ..
            } => {
                *d = data(caller, provider, &source.decls.datas[d.index()], &mut added)?;
            }
            InstData::SymbolAddr { .. }
            | InstData::CallIndirect { .. }
            | InstData::TlsAddr { .. }
            | InstData::VariadicStart
            | InstData::ReturnAddress
            | InstData::Invoke { .. }
            | InstData::LandingPad
            | InstData::EhTypeId { .. } => return None,
            _ => {}
        }
    }
    let mut copy = source.decls.func(id).clone();
    copy.linkage = Linkage::AvailableExternally;
    copy.inline = InlineHint::Always;
    caller.decls.funcs[dest.index()] = copy;
    caller.define_func(dest, body);
    forge::ir::verify::verify_module(caller).ok()?;
    Some(added)
}
