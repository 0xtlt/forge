//! Swift saves and restores the stack around short-lived generic values.
//! When the saved pointer is only a scope marker we can restore the same
//! set of dynamic slots, including on each trip around a loop.

use rustc_hash::{FxHashMap, FxHashSet};

use super::{
    CallConv, Callee, Function, Fx, GlobalRef, Inst, InstKind, LResult, LocalRef, Operand, Order, ReasonKind, TailCallKind, Type, Variable, each_operand,
    unsupported,
};

#[derive(Default)]
pub(super) struct Scopes<'a> {
    /// A save marker has an empty list. A restore releases just these slots.
    pub markers: FxHashMap<(usize, usize), Vec<Variable>>,
    pub scoped: FxHashSet<LocalRef<'a>>,
}

pub(super) fn save<'a>(inst: &Inst<'a>) -> Option<LocalRef<'a>> {
    if let InstKind::Call {
        callee: Callee::Global(GlobalRef::Named("llvm.stacksave.p0")),
        ret_ty: Type::Ptr(0),
        cconv: CallConv::C,
        tail: TailCallKind::None | TailCallKind::Tail,
        args,
        operand_bundles,
        ..
    } = &inst.kind
        && args.is_empty()
        && operand_bundles.is_empty()
    {
        return inst.dest;
    }
    None
}

fn restore<'a>(inst: &Inst<'a>) -> Option<LocalRef<'a>> {
    if let InstKind::Call {
        callee: Callee::Global(GlobalRef::Named("llvm.stackrestore.p0")),
        ret_ty: Type::Void,
        cconv: CallConv::C,
        tail: TailCallKind::None | TailCallKind::Tail,
        args,
        operand_bundles,
        ..
    } = &inst.kind
        && let [arg] = &args[..]
        && arg.ty == Type::Ptr(0)
        && let Operand::Local(token) = arg.val
        && operand_bundles.is_empty()
    {
        return Some(token);
    }
    None
}

impl<'a> Fx<'_, '_, 'a> {
    pub(super) fn swift_scopes(&self, order: &Order, saves: &FxHashSet<LocalRef<'a>>) -> LResult<Scopes<'a>> {
        let mut plan = Scopes::default();
        if saves.is_empty() {
            return Ok(plan);
        }
        // Each entry is either a save or a dynamic allocation since a save.
        // Require identical stacks on all edges, including back edges. An
        // allocation site cannot execute twice while its slot is still live.
        let mut incoming = vec![None; self.f.blocks.len()];
        incoming[0] = Some(Vec::new());
        for &bi in &order.order {
            let Some(mut stack) = incoming[bi].clone() else { return unsupported(ReasonKind::DynamicAlloca, "unknown stack state") };
            let insts = &self.f.blocks[bi].insts;
            for (i, inst) in insts.iter().enumerate() {
                if let Some(token) = save(inst) {
                    plan.markers.insert((bi, i), Vec::new());
                    stack.push(token);
                } else if let Some(token) = restore(inst) {
                    let mut release = Vec::new();
                    loop {
                        let Some(value) = stack.pop() else { return unsupported(ReasonKind::DynamicAlloca, "unmatched stackrestore") };
                        if saves.contains(&value) {
                            if value != token {
                                return unsupported(ReasonKind::DynamicAlloca, "overlapping stack saves");
                            }
                            break;
                        }
                        release.push(self.heap[&value]);
                    }
                    plan.markers.insert((bi, i), release);
                } else {
                    let mut escapes = false;
                    each_operand(&inst.kind, &mut |o| escapes |= matches!(o, Operand::Local(l) if saves.contains(l)));
                    if escapes || matches!(&inst.kind, InstKind::Call { callee: Callee::Local(l), .. } if saves.contains(l)) {
                        return unsupported(ReasonKind::DynamicAlloca, "escaped stack pointer");
                    }
                    if matches!(inst.kind, InstKind::Invoke { .. } | InstKind::CallBr { .. }) {
                        return unsupported(ReasonKind::DynamicAlloca, "exceptional stack scope");
                    }
                    if !stack.is_empty()
                        && let Some(slot) = inst.dest.filter(|d| self.heap.contains_key(d))
                    {
                        plan.scoped.insert(slot);
                        stack.push(slot);
                    }
                }
                if stack.len() > 64 {
                    return unsupported(ReasonKind::DynamicAlloca, "deep stack scopes");
                }
            }
            let Some(last) = insts.last() else { return unsupported(ReasonKind::DynamicAlloca, "empty stack scope block") };
            if !stack.is_empty() && matches!(last.kind, InstKind::Ret { .. }) {
                return unsupported(ReasonKind::DynamicAlloca, "unrestored stack pointer");
            }
            for label in self.successors(&last.kind)? {
                let next = &mut incoming[self.label(label)?];
                if let Some(known) = next {
                    if *known != stack {
                        return unsupported(ReasonKind::DynamicAlloca, "different stack scopes at merge");
                    }
                } else {
                    *next = Some(stack.clone());
                }
            }
        }
        Ok(plan)
    }
}

/// Swift can reserve a small fixed buffer after a save, or sink a
/// restore common to two branches. Put those operations back in the
/// form checked by `swift_scopes` without moving any call past a use.
pub(in crate::lower) fn normalize<'a>(f: &Function<'a>) -> Option<Function<'a>> {
    let mut out = None;
    let mut buffers = Vec::new();
    let mut room = 1024;
    for (bi, b) in f.blocks.iter().enumerate().skip(1) {
        // A save and its matching restore in this block delimit the
        // buffer on every visit. Give it its own place in the frame and
        // leave its lifetime markers and both stack operations in place.
        for (i, pair) in b.insts.windows(2).enumerate().rev() {
            let InstKind::Alloca {
                ty: Type::Array(n @ 1..=1024, elem),
                num_elements: None,
                align: None | Some(1..=16),
                inalloca: false,
                swifterror: false,
                ..
            } = &pair[1].kind
            else {
                continue;
            };
            let Some(token) = save(&pair[0]) else { continue };
            let bytes = n.next_multiple_of(16);
            if **elem == Type::Int(8) && bytes <= room && b.insts[i + 2..].iter().any(|inst| restore(inst) == Some(token)) {
                room -= bytes;
                buffers.push(out.get_or_insert_with(|| f.clone()).blocks[bi].insts.remove(i + 1));
            }
        }

        let Some(target) = b.label else { continue };
        let Some(index) = b.insts.iter().position(|i| !matches!(i.kind, InstKind::Phi { .. })) else { continue };
        if index == 0 {
            continue;
        }
        let Some(token) = restore(&b.insts[index]) else { continue };
        let Some(phi) = b.insts[..index].iter().position(|inst| inst.dest == Some(token)) else { continue };
        let InstKind::Phi { ty: Type::Ptr(0), incoming } = &b.insts[phi].kind else { continue };
        // No other consumer may see the address of a save. Only duplicate
        // the restore on edges that always reach this block.
        let mut uses = 0;
        for inst in f.blocks.iter().flat_map(|b| &b.insts) {
            each_operand(&inst.kind, &mut |op| uses += usize::from(matches!(op, Operand::Local(l) if *l == token)));
            if matches!(inst.kind, InstKind::Call { callee: Callee::Local(l), .. } if l == token) {
                uses += 1;
            }
        }
        if uses != 1 || incoming.len() < 2 {
            continue;
        }
        let mut edges = Vec::new();
        for (op, label) in incoming {
            let Some(pred) = f.blocks.iter().position(|p| p.label == Some(*label)) else { break };
            if !matches!(f.blocks[pred].insts.last().map(|i| &i.kind), Some(InstKind::Br { target: t }) if *t == target) {
                break;
            }
            edges.push((pred, op));
        }
        if edges.len() != incoming.len() {
            continue;
        }
        let blocks = &mut out.get_or_insert_with(|| f.clone()).blocks;
        let call = blocks[bi].insts.remove(index);
        blocks[bi].insts.remove(phi);
        for (pred, op) in edges {
            let insts = &mut blocks[pred].insts;
            let mut call = call.clone();
            let InstKind::Call { args, .. } = &mut call.kind else { unreachable!() };
            args[0].val = op.clone();
            insts.insert(insts.len() - 1, call);
        }
    }
    if let Some(f) = &mut out {
        f.blocks[0].insts.splice(..0, buffers);
    }
    out
}
