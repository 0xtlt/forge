//! Avoid allocating the recursive frame on the many leaves of a tree.
//! Swift class initializers return their context. A short leaf that only
//! writes fields can be inlined even when the initializer itself recurses.

use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::{ArgPurpose, BinaryOp, CallConv, FuncId, Function, InlineHint, InstData as I, IntCC, Linkage, MemFlags, MemOpKind, Module, OptSize, Type};

pub(super) fn split_initializers(m: &mut Module) {
    for index in 0..m.bodies.len() {
        let id = FuncId::new(index);
        let d = m.decls.func(id);
        if d.inline != InlineHint::None || !matches!(d.linkage, Linkage::Local | Linkage::Hidden) || !d.nounwind || d.cold {
            continue;
        }
        let Some(f) = m.body(id) else { continue };
        let next = FuncId::new(m.decls.funcs.len());
        let Some((entry, mut recursive)) = split(f, id, next) else { continue };
        let name = format!("\x01l_{}.nonleaf", f.name.trim_start_matches('\x01'));
        if m.decls.func_by_name(&name).is_some() || m.decls.data_by_name(&name).is_some() {
            continue;
        }
        let mut decl = d.clone();
        decl.name.clone_from(&name);
        decl.inline = InlineHint::Never;
        decl.linkage = Linkage::Local;
        decl.used = false;
        decl.addr_significant = false;
        recursive.name.clone_from(&name);
        let added = m.declare_func(&name, recursive.sig.clone(), Linkage::Local);
        debug_assert_eq!(added, next);
        m.decls.funcs[added.index()] = decl;
        m.define_func(added, recursive);
        m.define_func(id, entry);
    }
}

fn split(f: &Function, id: FuncId, next: FuncId) -> Option<(Function, Function)> {
    let (context, args) = f.sig.params.split_last()?;
    if context.purpose != ArgPurpose::SwiftSelf
        || args.iter().any(|a| a.purpose != ArgPurpose::Normal)
        || f.sig.variadic_from.is_some()
        || f.sig.call_conv != CallConv::Default
        || !matches!(&f.sig.returns[..], [r] if r.ty == Type::PTR && r.purpose == ArgPurpose::Normal)
        || f.opt_size != OptSize::None
        || !f.slots.is_empty()
        || f.insts.len() > 128
        || f.has_invoke()
        || f.reads_return_address()
        || f.insts.iter().filter(|i| matches!(i, I::Call { callee, .. } if *callee == id)).count() < 2
    {
        return None;
    }
    let entry = f.entry_block()?;
    if f.layout.iter().any(|&block| f.successors(block).contains(&entry)) {
        return None;
    }
    let params = f.block_params(entry);
    let (&branch, prefix) = f.block_insts(entry).split_last()?;
    let I::Brif { cond, then_dest, else_dest } = *f.inst(branch) else { return None };
    let I::Icmp { cc: IntCC::Eq, args: [depth, zero] } = *f.value_inst_data(cond)? else { return None };
    // Only this pure test moves ahead of the common prefix. Both the
    // stores and any loads feeding them still execute exactly once.
    if f.iconst_value(zero) != Some(0) || !then_dest.args.is_empty() || params.len() != f.sig.params.len() {
        return None;
    }
    let depth = params.iter().position(|&p| p == depth)?;
    let (&jump, leaf) = f.block_insts(then_dest.block).split_last()?;
    let I::Jump { dest } = *f.inst(jump) else { return None };
    let (&ret, suffix) = f.block_insts(dest.block).split_last()?;
    let I::Return { args } = *f.inst(ret) else { return None };
    if dest.args.len() != f.block_params(dest.block).len() || f.list(args) != [*params.last()?] || prefix.len() + leaf.len() + suffix.len() > 12 {
        return None;
    }

    let mut wrapper = Function::new(f.name.clone(), f.sig.clone());
    wrapper.stack_protector = f.stack_protector;
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(&mut wrapper, &mut ssa);
    let start = b.create_block();
    let fast = b.create_block();
    let slow = b.create_block();
    b.switch_to_block(start);
    let inputs = f.sig.params.iter().map(|p| b.append_block_param(start, p.ty)).collect::<Vec<_>>();
    let test = b.icmp_imm(IntCC::Eq, inputs[depth], 0);
    b.brif(test, fast, &[], slow, &[]);

    b.switch_to_block(fast);
    let mut values = vec![None; f.values.len()];
    for (&old, &new) in params.iter().zip(&inputs) {
        values[old.index()] = Some(new);
    }
    for (ops, bindings) in [(prefix, None), (leaf, None), (suffix, Some(dest))] {
        // The last field store may have been sunk to the shared return
        // block. On this path the incoming values are the leaf's.
        if let Some(edge) = bindings {
            for (&param, &arg) in f.block_params(edge.block).iter().zip(f.list(edge.args)) {
                values[param.index()] = Some(values[arg.index()]?);
            }
        }
        for &inst in ops {
            let op = *f.inst(inst);
            match op {
                I::Load { flags, .. } | I::Store { flags, .. } if !flags.contains(MemFlags::VOLATILE) => {}
                I::Iconst { .. } | I::Icmp { .. } | I::Binary { op: BinaryOp::Iadd, .. } | I::MemOp { kind: MemOpKind::Set, .. } => {}
                _ => return None,
            }
            let mut available = true;
            f.for_each_arg(inst, |v| available &= values[v.index()].is_some());
            if !available {
                return None;
            }
            let result = f.inst_results(inst).next();
            let ty = result.map(|v| f.value_type(v));
            let copy = b.ins(op, ty.as_slice());
            if let Some(&loc) = f.locs.get(inst.index()) {
                b.func.locs.resize(copy.index() + 1, 0);
                b.func.locs[copy.index()] = loc;
            }
            b.func.map_args(copy, |v| values[v.index()].unwrap());
            if let Some(old) = result {
                values[old.index()] = Some(b.func.first_result(copy));
            }
        }
    }
    b.ret(&[*inputs.last()?]);
    b.switch_to_block(slow);
    let call = b.call(next, &inputs, &[Type::PTR]);
    b.ret(&[b.func.first_result(call)]);
    b.finalize();

    // Recursive calls still name the original function, so each child
    // can take the leaf path. Only the private copy skips the test.
    let mut recursive = f.clone();
    *recursive.inst_mut(branch) = I::Jump { dest: else_dest };
    Some((wrapper, recursive))
}
