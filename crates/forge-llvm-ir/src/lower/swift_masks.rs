//! Swift sometimes selects four bytes of a packed integer by splatting
//! it, applying four constant masks and reducing with OR. For an i48
//! discriminator the vector has no native lane type. Distribute AND
//! over OR before vector splitting, leaving only scalar operations.

use rustc_hash::FxHashMap;

use crate::ast::{BinaryOp, CallConv, Callee, Constant, Function, GlobalRef, Inst, InstKind as I, Operand, TailCallKind, Type};

pub(super) fn fold<'a>(f: &Function<'a>) -> Option<Function<'a>> {
    let candidate =
        |inst: &Inst<'_>| matches!(&inst.kind, I::Call { callee: Callee::Global(GlobalRef::Named(name)), .. } if name.starts_with("llvm.vector.reduce.or.v4i"));
    if !f.blocks.iter().flat_map(|b| &b.insts).any(candidate) {
        return None;
    }
    // The three intermediate names are reused below. No other user may
    // see them change type, including a phi in another block.
    let mut users = FxHashMap::default();
    for (block, b) in f.blocks.iter().enumerate() {
        for (index, inst) in b.insts.iter().enumerate() {
            super::func::each_operand(&inst.kind, &mut |op| {
                if let Operand::Local(name) = op {
                    users.entry(*name).and_modify(|v| *v = None).or_insert(Some((block, index)));
                }
            });
        }
    }
    let mut out = None;
    for (block, b) in f.blocks.iter().enumerate() {
        for (i, three) in b.insts.windows(3).enumerate() {
            let [first, second, third] = three else { unreachable!() };
            let user = |inst: &Inst<'_>| users.get(&inst.dest?).copied().flatten();
            if user(first) != Some((block, i + 1)) || user(second) != Some((block, i + 2)) {
                continue;
            }
            let Some((at, j)) = user(third) else { continue };
            if at != block || j <= i + 2 || !candidate(&b.insts[j]) {
                continue;
            }
            let Some(replacements) = reduction(first, second, third, &b.insts[j]) else { continue };
            let insts = &mut out.get_or_insert_with(|| f.clone()).blocks[block].insts;
            for (index, kind) in [i, i + 1, i + 2, j].into_iter().zip(replacements) {
                insts[index].kind = kind;
            }
        }
    }
    out
}

fn reduction<'a>(first: &Inst<'a>, second: &Inst<'a>, third: &Inst<'a>, call: &Inst<'a>) -> Option<[I<'a>; 4]> {
    let I::InsertElement {
        vec_ty,
        vec: Operand::Const(Constant::Poison | Constant::Undef),
        elem_ty,
        elem: Operand::Local(input),
        idx: Operand::Const(Constant::Int("0")),
        ..
    } = &first.kind
    else {
        return None;
    };
    let Type::Int(bits @ 8..=64) = elem_ty else { return None };
    let I::ShuffleVector {
        v1_ty,
        v1: Operand::Local(insert),
        v2_ty,
        v2: Operand::Const(Constant::Poison | Constant::Undef),
        mask_ty,
        mask: Operand::Const(Constant::ZeroInitializer),
    } = &second.kind
    else {
        return None;
    };
    let I::Binary { op: BinaryOp::And, ty, lhs: Operand::Local(splat), rhs: Operand::Const(Constant::Vector(masks)), .. } = &third.kind else { return None };
    let I::Call {
        tail: TailCallKind::None | TailCallKind::Tail,
        cconv: CallConv::C,
        ret_ty,
        callee: Callee::Global(GlobalRef::Named(name)),
        args,
        operand_bundles,
        forwards_varargs: false,
        ..
    } = &call.kind
    else {
        return None;
    };
    let [arg] = args.as_slice() else { return None };
    if !matches!(vec_ty, Type::Vector { count: 4, scalable: false, elem } if elem.as_ref() == elem_ty)
        || v1_ty != vec_ty
        || v2_ty != vec_ty
        || ty != vec_ty
        || arg.ty != *vec_ty
        || ret_ty != elem_ty
        || !matches!(mask_ty, Type::Vector { count: 4, scalable: false, elem } if **elem == Type::Int(32))
        || *insert != first.dest?
        || *splat != second.dest?
        || arg.val != Operand::Local(third.dest?)
        || !operand_bundles.is_empty()
        || *name != format!("llvm.vector.reduce.or.v4i{bits}")
        || masks.len() != 4
        || !masks.iter().all(|(t, mask)| t == elem_ty && matches!(mask, Constant::Int(_)))
    {
        return None;
    }
    let binary = |op, lhs, rhs| I::Binary { op, flags: Default::default(), ty: elem_ty.clone(), lhs, rhs };
    let mask = |i: usize| Operand::Const(masks[i].1.clone());
    Some([
        binary(BinaryOp::Or, mask(0), mask(1)),
        binary(BinaryOp::Or, mask(2), mask(3)),
        binary(BinaryOp::Or, Operand::Local(*insert), Operand::Local(*splat)),
        binary(BinaryOp::And, Operand::Local(*input), arg.val.clone()),
    ])
}
