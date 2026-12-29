//! Swift's checked array search maintains 0 <= lo < hi <= count. Each
//! iteration takes either [lo, mid) or [mid + 1, hi). Once the entry and
//! both updates have been proved, the midpoint cannot overflow or fail
//! the subscript check, and the difference needs no signed division.

use crate::ast::{BasicBlock, BinaryOp, Callee, Constant, Function, GlobalRef, ICmpPred, Inst, InstKind as I, LocalRef, Module, Operand, Type};

fn value<'a>(i: &Inst<'a>) -> Option<Operand<'a>> {
    i.dest.map(Operand::Local)
}

fn integer(n: &'static str) -> Operand<'static> {
    Operand::Const(Constant::Int(n))
}

fn binary(i: &Inst<'_>, op: BinaryOp, a: &Operand<'_>, b: &Operand<'_>) -> bool {
    matches!(&i.kind, I::Binary { op: got, ty: Type::Int(64), lhs, rhs, .. } if *got == op && lhs == a && rhs == b)
}

fn compare(i: &Inst<'_>, pred: ICmpPred, a: &Operand<'_>, b: &Operand<'_>) -> bool {
    matches!(&i.kind, I::ICmp { pred: got, ty: Type::Int(64), lhs, rhs, .. } if *got == pred && lhs == a && rhs == b)
}

fn part(i: &Inst<'_>, pair: &Operand<'_>, index: u32) -> bool {
    matches!(&i.kind, I::ExtractValue { agg, indices, .. } if agg == pair && indices == &[index])
}

fn select(i: &Inst<'_>, yes: &Operand<'_>, no: &Operand<'_>) -> bool {
    matches!(&i.kind, I::Select { true_val, false_val, .. } if true_val == yes && false_val == no)
}

fn phi(i: &Inst<'_>, first: &Operand<'_>, pre: LocalRef<'_>, next: &Operand<'_>, back: LocalRef<'_>) -> bool {
    matches!(&i.kind, I::Phi { ty: Type::Int(64), incoming }
        if incoming.len() == 2 && incoming.iter().any(|(v, b)| v == first && *b == pre) && incoming.iter().any(|(v, b)| v == next && *b == back))
}

fn branch(i: &Inst<'_>, c: &Operand<'_>, target: LocalRef<'_>, taken: bool) -> bool {
    matches!(&i.kind, I::CondBr { cond, true_target, false_target, .. }
        if cond == c && (*true_target == target) == taken && (*false_target == target) != taken)
}

fn no_edge(b: &BasicBlock<'_>, pre: LocalRef<'_>) -> bool {
    match b.insts.last().map(|i| &i.kind) {
        Some(I::Br { target }) => *target != pre,
        Some(I::CondBr { true_target, false_target, .. }) => *true_target != pre && *false_target != pre,
        Some(I::Ret { .. } | I::Unreachable) => true,
        _ => false,
    }
}

fn bounded(m: &Module<'_>, f: &Function<'_>, start: usize) -> Option<()> {
    let [guard, pre, head, check, body] = &f.blocks[start..start + 5] else { return None };
    let [high, low, diff, half, sum, mid, overflow, test] = &head.insts[..] else { return None };
    let [valid, access] = &check.insts[..] else { return None };
    let [.., next, right, left, more, again] = &body.insts[..] else { return None };
    let [.., load, empty, enter] = &guard.insts[..] else { return None };

    // The preheader has a single incoming edge, guarded by count != 0.
    let count = value(load)?;
    let pre_label = pre.label?;
    if !matches!(load.kind, I::Load { ty: Type::Int(64), .. })
        || m.nonnegative_i64.binary_search(&load.offset).is_err()
        || !compare(empty, ICmpPred::Eq, &count, &integer("0"))
        || !branch(enter, &value(empty)?, pre_label, false)
        || !matches!(pre.insts.last()?.kind, I::Br { target } if target == head.label?)
    {
        return None;
    }

    // Instruction order depends on which bound the optimizer visited first.
    let (high, low) = if binary(diff, BinaryOp::Sub, &value(high)?, &value(low)?) { (high, low) } else { (low, high) };
    let (left, right) = if compare(more, ICmpPred::Slt, &value(left)?, &value(right)?) { (left, right) } else { (right, left) };
    let hi = value(high)?;
    let lo = value(low)?;
    let middle = value(mid)?;
    let I::Call { callee: Callee::Global(GlobalRef::Named("llvm.sadd.with.overflow.i64")), args, .. } = &sum.kind else { return None };
    if !phi(high, &count, pre_label, &value(right)?, body.label?)
        || !phi(low, &integer("0"), pre_label, &value(left)?, body.label?)
        || !binary(diff, BinaryOp::Sub, &hi, &lo)
        || !binary(half, BinaryOp::SDiv, &value(diff)?, &integer("2"))
        || args.len() != 2
        || args[0].val != value(half)?
        || args[1].val != lo
        || !part(mid, &value(sum)?, 0)
        || !part(overflow, &value(sum)?, 1)
        || !branch(test, &value(overflow)?, check.label?, false)
        || !compare(valid, ICmpPred::Ult, &middle, &count)
        || !branch(access, &value(valid)?, body.label?, true)
    {
        return None;
    }
    // Even if the selects use different conditions, both new endpoints
    // are in [0, count]. Only a strict ordering takes the back edge.
    if !binary(next, BinaryOp::Add, &middle, &integer("1"))
        || !select(right, &middle, &hi)
        || !select(left, &lo, &value(next)?)
        || !compare(more, ICmpPred::Slt, &value(left)?, &value(right)?)
        || !branch(again, &value(more)?, head.label?, true)
        || !f.blocks.iter().enumerate().all(|(i, b)| i == start || no_edge(b, pre_label))
    {
        return None;
    }
    Some(())
}

pub(super) fn simplify<'a>(m: &Module<'a>, f: &Function<'a>) -> Option<Function<'a>> {
    if m.nonnegative_i64.is_empty() {
        return None;
    }
    let mut result = None;
    for start in 0..f.blocks.len().saturating_sub(4) {
        if bounded(m, f, start).is_none() {
            continue;
        }
        let blocks = &mut result.get_or_insert_with(|| f.clone()).blocks;
        let head = &mut blocks[start + 2].insts;
        if let I::Binary { op, rhs, .. } = &mut head[3].kind {
            *op = BinaryOp::LShr;
            *rhs = integer("1");
        }
        // Keep both CFG edges until the ordinary simplifier removes dead
        // branches and their PHI operands together.
        if let I::CondBr { cond, .. } = &mut head[7].kind {
            *cond = Operand::Const(Constant::Bool(false));
        }
        if let I::CondBr { cond, .. } = &mut blocks[start + 3].insts[1].kind {
            *cond = Operand::Const(Constant::Bool(true));
        }
    }
    result
}
