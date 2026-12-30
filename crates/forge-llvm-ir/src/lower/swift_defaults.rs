//! Avoid repeated virtual calls to empty hooks and methods returning nil.
//!
//! The metadata identifies a likely implementation, never the dynamic
//! class of the receiver. Compare the loaded function pointer at each
//! call and keep the original call for every override.

use forge_ir::{
    ArgPurpose, Block, CallConv, FuncId, Function, InlineHint, Inst, InstData as I, IntCC, MemFlags, Module, ModuleDecls, OptSize, Symbol, Type, Value,
};
use rustc_hash::FxHashMap;

struct Defaults<'a> {
    prefix: &'a str,
    slots: FxHashMap<i32, FuncId>,
}

struct Site {
    block: Block,
    index: usize,
    target: Value,
    method: FuncId,
}

pub(super) fn guard_defaults(m: &mut Module) {
    // The address point of a Swift class is an alias of its full
    // metadata. Read the actual offset and slots from this module.
    let mut classes = Vec::new();
    for alias in &m.decls.data_aliases {
        let Some(prefix) = alias.name.strip_suffix('N').filter(|s| s.starts_with("$s") && s.ends_with('C')) else { continue };
        let data = m.decls.data(alias.target);
        if data.name.strip_suffix("Mf") != Some(prefix) {
            continue;
        }
        let mut slots = FxHashMap::default();
        for r in &data.relocs {
            let Symbol::Func(id) = r.target else { continue };
            let Some(offset) = r.offset.checked_sub(alias.offset).and_then(|off| i32::try_from(off).ok()) else { continue };
            if !r.rel32 && r.addend == 0 && offset % 8 == 0 && m.decls.func(id).name.starts_with(prefix) && returns_zero(m, id) {
                slots.insert(offset, id);
            }
        }
        if !slots.is_empty() {
            classes.push(Defaults { prefix, slots });
        }
    }
    if classes.is_empty() {
        return;
    }
    for f in m.bodies.iter_mut().flatten() {
        if f.sigs.is_empty() || f.opt_size != OptSize::None || f.sig.call_conv != CallConv::Default || f.has_invoke() {
            continue;
        }
        let Some(class) = classes.iter().find(|class| f.name.starts_with(class.prefix)) else { continue };
        if f.sig.params.last().is_none_or(|a| a.purpose != ArgPurpose::SwiftSelf) {
            continue;
        }
        let Some(&receiver) = f.entry_block().and_then(|b| f.block_params(b).last()) else { continue };
        let mut sites = Vec::new();
        for &block in &f.layout {
            for (index, &inst) in f.block_insts(block).iter().enumerate() {
                if let Some((target, method)) = prediction(f, &m.decls, inst, receiver, class) {
                    sites.push(Site { block, index, target, method });
                }
            }
        }
        // A single call seldom recovers the cost of the comparison.
        if sites.len() >= 2 {
            specialize(f, sites);
        }
    }
}

/// A strong definition with no instructions except constructing the
/// result. Treat a void return as the empty tuple.
fn returns_zero(m: &Module, id: FuncId) -> bool {
    let d = m.decls.func(id);
    if !d.linkage.is_strong_definition()
        || !d.nounwind
        || d.inline == InlineHint::Never
        || d.sig.call_conv != CallConv::Default
        || d.sig.variadic_from.is_some()
        || d.sig.params.last().is_none_or(|a| a.purpose != ArgPurpose::SwiftSelf)
        || d.sig.returns.len() > 2
        || d.sig.returns.iter().any(|a| a.purpose != ArgPurpose::Normal || a.ty != Type::I64)
    {
        return false;
    }
    let Some(f) = m.body(id) else { return false };
    let [entry] = f.layout[..] else { return false };
    let [constants @ .., ret] = f.block_insts(entry) else { return false };
    let I::Return { args } = *f.inst(*ret) else { return false };
    constants.iter().all(|&i| matches!(f.inst(i), I::Iconst { .. })) && f.list(args).iter().all(|&v| f.iconst_value(v) == Some(0))
}

fn prediction(f: &Function, decls: &ModuleDecls, inst: Inst, receiver: Value, class: &Defaults<'_>) -> Option<(Value, FuncId)> {
    let I::CallIndirect { callee, args, sig } = *f.inst(inst) else { return None };
    if f.list(args).last() != Some(&receiver) {
        return None;
    }
    let I::Load { ty: Type::PTR, addr, offset, flags } = *f.value_inst_data(callee)? else { return None };
    let I::Load { ty: Type::PTR, addr: object, offset: 0, flags: load } = *f.value_inst_data(addr)? else { return None };
    if object != receiver || flags.contains(MemFlags::VOLATILE) || load.contains(MemFlags::VOLATILE) {
        return None;
    }
    let &id = class.slots.get(&offset)?;
    (f.sigs[sig.index()] == decls.func(id).sig).then_some((callee, id))
}

fn specialize(f: &mut Function, sites: Vec<Site>) {
    let original = f.insts.len();
    let mut replacements = FxHashMap::default();
    // Work backwards so earlier sites in the same block retain their
    // original indices. The loaded target stays before its own guard.
    for Site { block, index, target, method } in sites.into_iter().rev() {
        let slow = f.append_block();
        let join = f.append_block();
        let body = &mut f.blocks[block.index()].insts;
        let rest = body.split_off(index + 1);
        let call = body.pop().unwrap();
        f.blocks[join.index()].insts = rest;

        let results: Vec<_> = f.inst_results(call).collect();
        let mut zeros = Vec::with_capacity(results.len());
        for &old in &results {
            let param = f.append_block_param(join, Type::I64);
            replacements.insert(old, param);
            let zero = f.make_inst(I::Iconst { ty: Type::I64, imm: 0 }, &[Type::I64]);
            f.append_inst(block, zero);
            zeros.push(f.first_result(zero));
        }
        let known = f.make_inst(I::SymbolAddr { sym: Symbol::Func(method), offset: 0 }, &[Type::PTR]);
        f.append_inst(block, known);
        let check = f.make_inst(I::Icmp { cc: IntCC::Eq, args: [target, f.first_result(known)] }, &[Type::I8]);
        f.append_inst(block, check);
        let then_dest = f.block_call(join, &zeros);
        let else_dest = f.block_call(slow, &[]);
        let branch = f.make_inst(I::Brif { cond: f.first_result(check), then_dest, else_dest }, &[]);
        f.append_inst(block, branch);

        f.append_inst(slow, call);
        let dest = f.block_call(join, &results);
        let jump = f.make_inst(I::Jump { dest }, &[]);
        f.append_inst(slow, jump);
    }
    // Only the new edges out of the slow paths use the old results.
    if !replacements.is_empty() {
        for i in 0..original {
            f.map_args(Inst::new(i), |v| replacements.get(&v).copied().unwrap_or(v));
        }
    }
}
