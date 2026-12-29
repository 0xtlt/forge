//! Swift emits a lazy accessor per protocol conformance. Keep each slot
//! and its load in the accessor, but share the lookup and release store.
//! Otherwise outlining can leave one extra function per conformance.

use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::{AtomicOrdering, FuncId, Function, InlineHint, InstData as I, IntCC, Linkage, MemFlags, Module, OptSize, Signature, Symbol, Type};

pub(super) fn share_initializers(m: &mut Module) {
    let Some(lookup) = m.decls.func_by_name("swift_getWitnessTable") else { return };
    let runtime = m.decls.func(lookup);
    let sig = Signature::new(&[Type::PTR; 3], &[Type::PTR]);
    if runtime.linkage != Linkage::Import || runtime.sig != sig || !runtime.nounwind {
        return;
    }
    let accessor = Signature::new(&[], &[Type::PTR]);
    let group: Vec<_> = m
        .defined_funcs()
        .filter_map(|(id, f)| {
            let d = m.decls.func(id);
            (d.linkage.is_odr() && d.inline == InlineHint::Never && d.nounwind && f.sig == accessor && matches_accessor(f, lookup)).then_some(id)
        })
        .collect();
    let name = "\x01l_swift_initialize_witness";
    if group.len() < 2 || m.decls.func_by_name(name).is_some() || m.decls.data_by_name(name).is_some() {
        return;
    }

    let helper = m.declare_func(name, sig.clone(), Linkage::Local);
    let d = &mut m.decls.funcs[helper.index()];
    d.inline = InlineHint::Never;
    d.nounwind = true;
    let mut f = Function::new(name, sig);
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut f, &mut ssa);
    let entry = b.create_block();
    b.switch_to_block(entry);
    let desc = b.append_block_param(entry, Type::PTR);
    let metadata = b.append_block_param(entry, Type::PTR);
    let slot = b.append_block_param(entry, Type::PTR);
    let zero = b.iconst(Type::PTR, 0);
    let call = b.call(lookup, &[desc, metadata, zero], &[Type::PTR]);
    let result = b.func.first_result(call);
    b.atomic_store(AtomicOrdering::Release, result, slot);
    b.ret(&[result]);
    b.finalize();
    m.define_func(helper, f);

    for id in group {
        let f = m.bodies[id.index()].as_mut().unwrap();
        let slow = f.layout[1];
        let [desc, metadata, _, call, slot, _, jump] = *f.block_insts(slow) else { unreachable!() };
        // A symbol address can move across the lookup. No load or store
        // changes its position relative to that call.
        let args = f.make_list(&[f.first_result(desc), f.first_result(metadata), f.first_result(slot)]);
        *f.inst_mut(call) = I::Call { callee: helper, args };
        let ops = &mut f.blocks[slow.index()].insts;
        ops.clear();
        ops.extend([desc, metadata, slot, call, jump]);
        // Both paths are now frameless. Keep the tail call in the accessor.
        f.opt_size = OptSize::Size;
    }
}

fn matches_accessor(f: &Function, lookup: FuncId) -> bool {
    if f.opt_size != OptSize::None || f.opt_speed {
        return false;
    }
    let [entry, slow, done] = f.layout[..] else { return false };
    let [addr, load, nil, cmp, branch] = *f.block_insts(entry) else { return false };
    let [desc, metadata, zero, call, slot, store, jump] = *f.block_insts(slow) else { return false };
    let [ret] = *f.block_insts(done) else { return false };
    let I::SymbolAddr { sym: Symbol::Data(cache), offset: 0 } = *f.inst(addr) else { return false };
    let I::Load { ty: Type::PTR, addr: address, offset: 0, flags } = *f.inst(load) else { return false };
    let I::Icmp { cc: IntCC::Eq, args: pair } = *f.inst(cmp) else { return false };
    let I::Brif { cond, then_dest, else_dest } = *f.inst(branch) else { return false };
    let I::Call { callee, args } = *f.inst(call) else { return false };
    let I::AtomicStore { order: AtomicOrdering::Release, value, addr: ptr } = *f.inst(store) else { return false };
    let I::Jump { dest } = *f.inst(jump) else { return false };
    let I::Return { args: result } = *f.inst(ret) else { return false };
    if !matches!(f.inst(nil), I::Iconst { imm: 0, .. })
        || !matches!(f.inst(zero), I::Iconst { imm: 0, .. })
        || !matches!(f.inst(slot), I::SymbolAddr { sym: Symbol::Data(a), offset: 0 } if *a == cache)
        || ![desc, metadata].iter().all(|i| matches!(f.inst(*i), I::SymbolAddr { sym: Symbol::Data(_), .. }))
    {
        return false;
    }
    let v = |i| f.first_result(i);
    !flags.contains(MemFlags::VOLATILE)
        && address == v(addr)
        && pair == [v(load), v(nil)]
        && cond == v(cmp)
        && then_dest.block == slow
        && f.list(then_dest.args).is_empty()
        && else_dest.block == done
        && f.list(else_dest.args) == [v(load)]
        && callee == lookup
        && f.list(args) == [v(desc), v(metadata), v(zero)]
        && value == v(call)
        && ptr == v(slot)
        && dest.block == done
        && f.list(dest.args) == [v(call)]
        && f.list(result) == f.block_params(done)
}
