//! Lower only a layout hint. An expectation never proves that an edge is
//! unreachable and never makes a condition a constant.
use super::{consts, ty::Sc};
use crate::ast::{Callee, Constant, GlobalRef, ICmpPred, Inst, InstKind, LocalRef, Operand, Type};

fn integer(v: &Constant<'_>, bits: u32) -> Option<u128> {
    match v {
        Constant::Int(text) => consts::parse_int(text, bits).ok(),
        Constant::Bool(value) if bits == 1 => Some(u128::from(*value)),
        Constant::ZeroInitializer => Some(0),
        _ => None,
    }
}

/// Clang places the expectation at the end of the block, often followed by
/// a comparison against zero. Match that use rather than attaching a hint
/// to the underlying SSA value, which may have other unrelated uses.
pub(super) fn rare_target<'a>(insts: &[Inst<'a>]) -> Option<LocalRef<'a>> {
    let (term, body) = insts.split_last()?;
    let InstKind::CondBr {
        cond: Operand::Local(cond),
        true_target,
        false_target,
        ..
    } = &term.kind
    else {
        return None;
    };
    let (test, before) = body.split_last()?;
    if test.dest != Some(*cond) || true_target == false_target {
        return None;
    }
    let (call, compared, eq) = match &test.kind {
        InstKind::ICmp {
            pred: pred @ (ICmpPred::Eq | ICmpPred::Ne),
            lhs,
            rhs,
            ..
        } => {
            let (local, literal) = match (lhs, rhs) {
                (Operand::Local(l), Operand::Const(k)) | (Operand::Const(k), Operand::Local(l)) => {
                    (*l, k)
                }
                _ => return None,
            };
            let call = before.last()?;
            if call.dest != Some(local) {
                return None;
            }
            (call, Some(literal), *pred == ICmpPred::Eq)
        }
        InstKind::Call { .. } => (test, None, true),
        _ => return None,
    };
    let InstKind::Call {
        callee: Callee::Global(GlobalRef::Named(name)),
        args,
        ret_ty: Type::Int(bits),
        ..
    } = &call.kind
    else {
        return None;
    };
    if !(1..=128).contains(bits) || !name.starts_with("llvm.expect.") {
        return None;
    }
    let Operand::Const(expected) = &args.get(1)?.val else {
        return None;
    };
    let expected = integer(expected, *bits)?;
    let compared = match compared {
        Some(k) => integer(k, *bits)?,
        None if *bits == 1 => 1,
        None => return None,
    };
    let mut taken = (expected == compared) == eq;
    if name.starts_with("llvm.expect.with.probability.") {
        let Operand::Const(Constant::Float(text)) = &args.get(2)?.val else {
            return None;
        };
        let probability = f64::from_bits(consts::parse_float(text, Sc::Double).ok()?);
        if !(0.0..=1.0).contains(&probability) || probability == 0.5 {
            return None;
        }
        if probability < 0.5 {
            // Knowing x is probably not A says nothing about x == B
            // unless A and B exhaust the possible values.
            if expected != compared && *bits != 1 {
                return None;
            }
            taken = !taken;
        }
    } else if !name.starts_with("llvm.expect.i") {
        return None;
    }
    Some(if taken { *false_target } else { *true_target })
}
