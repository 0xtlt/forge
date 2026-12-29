//! Compose wrapping integer chains before the forward walk turns powers
//! of two into shifts or splits a long chain into shorter, shared pieces.

use super::{const128, fold};
use crate::util::{const_data, iconst_of, make1, mask, vconst_data, vconst_of};
use BinaryOp::{Iadd, Imul, Isub};
use forge_ir::*;
use smallvec::SmallVec;

/// Only visit blocks containing a product of a sum or difference.
pub(super) fn candidate(f: &Function, args: [Value; 2]) -> bool {
    let [a, b] = args;
    let sum =
        |v| matches!(f.value_inst_data(v), Some(InstData::Binary { op: Iadd | Isub, .. } | InstData::VBinary { op: Iadd | Isub, .. }));
    (sum(a) && constant(f, b).is_some()) || (sum(b) && constant(f, a).is_some())
}

fn constant(f: &Function, v: Value) -> Option<u128> {
    match *f.value_inst_data(v)? {
        InstData::Iconst { .. } => iconst_of(f, v).map(|(_, k)| k),
        InstData::Binary { op: BinaryOp::Bor | BinaryOp::Ishl, .. } | InstData::Unary { op: UnaryOp::Uext, .. }
            if f.value_type(v) == Type::I128 =>
        {
            const128(f, v, 0)
        }
        InstData::Vconst { .. } => vconst_of(f, v),
        InstData::Splat { shape, arg } if shape.bits() == 128 && !shape.is_float() => Some(fold::vsplat(shape, iconst_of(f, arg)?.1)),
        _ => None,
    }
}

struct Chain {
    inner: SmallVec<[Inst; 10]>,
    base: Value,
    shape: Option<VecShape>,
    factor: InstData,
    offset: InstData,
    subtract: bool,
}

fn chain(f: &Function, root: Inst, uses: &[u32], blocks: &[Block]) -> Option<Chain> {
    let shape = match *f.inst(root) {
        InstData::Binary { op: Iadd | Isub | Imul, .. } => None,
        InstData::VBinary { op: Iadd | Isub | Imul, shape, .. } if shape.bits() == 128 && !shape.is_float() => Some(shape),
        _ => return None,
    };
    let result = f.first_result(root);
    if f.resolve(result) != result || uses[result.index()] == 0 {
        return None;
    }
    let ty = f.value_type(result);
    if shape.is_none() && !ty.is_int() {
        return None;
    }
    let eval = |op, a, b| match shape {
        Some(s) => fold::vbinary(op, s, a, b),
        None => fold::binary(op, ty, a, b),
    };
    let one = shape.map_or(1, |s| fold::vsplat(s, 1));
    let (mut scale, mut bias) = (one, 0);
    let mut inner = SmallVec::new();
    let mut base = result;
    let mut scaled_offset = false;
    let mut has_mul = false;
    let mut cost = 0;
    let mut private_constants = 0;
    // At each step the root is scale * base + bias, modulo the lane width.
    // Bound the walk even on long chains rejected by the cost checks.
    for _ in 0..32 {
        let Some(i) = f.value_inst(base) else { break };
        if i != root && (uses[base.index()] != 1 || blocks[i.index()] != blocks[root.index()]) {
            break;
        }
        let (op, [a, b]) = match *f.inst(i) {
            InstData::Binary { op: op @ (Iadd | Isub | Imul), args } if shape.is_none() => (op, args),
            InstData::VBinary { op: op @ (Iadd | Isub | Imul), shape: s, args } if Some(s) == shape => (op, args),
            _ => break,
        };
        let (x, cv, k) = match (constant(f, a), constant(f, b)) {
            (None, Some(k)) => (a, b, k),
            (Some(k), None) => (b, a, k),
            _ => break,
        };
        if op == Imul {
            scale = eval(Imul, scale, k)?;
            has_mul |= k != one && k != 0;
            cost += usize::from(k != one && k != 0);
        } else {
            // k - x adds scale*k to the bias and reverses the scale.
            let sub = op == Isub && cv == b;
            bias = eval(if sub { Isub } else { Iadd }, bias, eval(Imul, scale, k)?)?;
            if op == Isub && cv == a {
                scale = eval(Isub, 0, scale)?;
            }
            scaled_offset |= has_mul && k != 0;
            cost += usize::from(k != 0 || (op == Isub && cv == a));
        }
        private_constants += usize::from(uses[f.resolve(cv).index()] == 1);
        if i != root {
            inner.push(i);
        }
        base = f.resolve(x);
    }
    // Keep address offsets available to the ordinary addressing folds.
    if !scaled_offset
        || matches!(
            f.value_inst_data(base),
            Some(
                InstData::SymbolAddr { .. }
                    | InstData::StackAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Unary { op: UnaryOp::NonNull, .. }
            )
        )
    {
        return None;
    }
    // A reflected power of two is bias - (x << n), not a general multiply.
    let subtract = shape.is_none() && !scale.is_power_of_two() && scale & fold::signed_min_bits(ty) != 0;
    if subtract {
        scale = mask(ty, scale.wrapping_neg());
    }
    // Never just distribute (x + b) * c. Require fewer arithmetic ops,
    // also accounting for constants which remain live elsewhere.
    let ops = usize::from(scale != 0 && scale != one) + usize::from(scale != 0 && (bias != 0 || subtract));
    if ops >= cost || 2 * ops > cost + private_constants {
        return None;
    }
    // In particular, don't expand an i128 constant into shifts and ors.
    let data = |k| if shape.is_some() { Some(vconst_data(k)) } else { const_data(ty, k) };
    Some(Chain { inner, base, shape, factor: data(scale)?, offset: data(bias)?, subtract })
}

pub(super) fn run(f: &mut Function, candidates: &[Block], uses: &[u32], blocks: &mut [Block]) -> bool {
    let mut changed = false;
    let mut out = Vec::new();
    for &b in candidates {
        // Start at the last use, consuming the longest profitable chain once.
        // Leave the result in place, so its users and source location survive.
        let mut old = std::mem::take(&mut f.blocks[b.index()].insts);
        out.clear();
        for (pos, &i) in old.iter().enumerate().rev() {
            if blocks[i.index()] == Block::INVALID {
                continue;
            }
            let Some(Chain { inner, base, shape, factor, offset, subtract }) = chain(f, i, uses, blocks) else {
                if !out.is_empty() {
                    out.push(i);
                }
                continue;
            };
            if out.is_empty() {
                out.extend(old[pos + 1..].iter().rev());
            }
            for j in inner {
                blocks[j.index()] = Block::INVALID;
            }
            let binary = |op, args| match shape {
                Some(shape) => InstData::VBinary { op, shape, args },
                None => InstData::Binary { op, args },
            };
            let ty = f.value_type(base);
            let (a, k) = make1(f, factor, ty);
            let (m, product) = make1(f, binary(Imul, [base, k]), ty);
            let (d, c) = make1(f, offset, ty);
            *f.inst_mut(i) = if subtract { binary(Isub, [c, product]) } else { binary(Iadd, [product, c]) };
            out.extend([i, d, m, a]);
        }
        if !out.is_empty() {
            out.reverse();
            std::mem::swap(&mut old, &mut out);
            changed = true;
        }
        f.blocks[b.index()].insts = old;
    }
    changed
}
