//! Independent integer lanes in AArch64 Swift loops. Exposing the
//! reductions of a shuffled word lets the loop vectorizer process
//! several words at once. For a broadcast followed by a multiply, an
//! integer shift and add or subtract can shorten the dependency chain.

use crate::ast::{BasicBlock, BinaryOp, Constant, Function, Inst, InstKind, LocalRef, Operand, Type};

fn words(ty: &Type<'_>) -> bool {
    matches!(ty, Type::Vector { count: 4, scalable: false, elem } if **elem == Type::Int(32))
}

fn literals<'a>(value: &Operand<'a>) -> Option<[&'a str; 4]> {
    match value {
        Operand::Const(Constant::Vector(items)) if items.len() == 4 => {
            let mut out = ["0"; 4];
            for (lane, item) in out.iter_mut().zip(items) {
                let (Type::Int(32), Constant::Int(n)) = item else {
                    return None;
                };
                *lane = n;
            }
            Some(out)
        }
        Operand::Const(Constant::Splat { elem_ty: Type::Int(32), elem }) => match **elem {
            Constant::Int(n) => Some([n; 4]),
            _ => None,
        },
        Operand::Const(Constant::ZeroInitializer) => Some(["0"; 4]),
        _ => None,
    }
}

struct Join<'a> {
    start: LocalRef<'a>,
    seeds: [&'a str; 4],
    product: LocalRef<'a>,
}

fn join<'a>(label: LocalRef<'a>, phi: &Inst<'a>) -> Option<Join<'a>> {
    let InstKind::Phi { ty, incoming } = &phi.kind else {
        return None;
    };
    if !words(ty) || incoming.len() != 2 {
        return None;
    }
    let head = usize::from(incoming[0].1 == label);
    let (seed, start) = &incoming[head];
    let (Operand::Local(product), tail) = &incoming[1 - head] else {
        return None;
    };
    if *start == label || *tail != label {
        return None;
    }
    Some(Join { start: *start, seeds: literals(seed)?, product: *product })
}

#[derive(Clone, Copy)]
struct Lane<'a> {
    input: LocalRef<'a>,
    projection: Option<(BinaryOp, &'a str)>,
}

struct Recurrence<'a> {
    factors: Option<[&'a str; 4]>,
    lanes: [Lane<'a>; 4],
    op: BinaryOp,
    head: Join<'a>,
}

fn constant_at<'a>(value: &Operand<'a>, i: usize) -> Option<&'a str> {
    match value {
        Operand::Const(Constant::Vector(items)) if items.len() == 4 => match items.get(i)? {
            (Type::Int(32), Constant::Int(n)) => Some(*n),
            _ => None,
        },
        Operand::Const(Constant::ZeroInitializer) => Some("0"),
        _ => None,
    }
}

fn definition<'b, 'a>(block: &'b BasicBlock<'a>, name: LocalRef<'a>) -> Option<&'b InstKind<'a>> {
    block.insts.iter().find(|i| i.dest == Some(name)).map(|i| &i.kind)
}

/// Follow only the selected element. Unused elements of a shuffle can
/// contain poison or shifts beyond the word size. Keep the search bounded
/// and stop at any operation other than an insertion, a shuffle, or one
/// constant mask or logical right shift.
fn lane<'a>(block: &BasicBlock<'a>, mut value: LocalRef<'a>, mut i: usize) -> Option<Lane<'a>> {
    let mut projection = None;
    for _ in 0..12 {
        let source = match definition(block, value)? {
            InstKind::InsertElement { vec, vec_ty, elem_ty: Type::Int(32), elem: Operand::Local(input), idx: Operand::Const(Constant::Int(index)), .. }
                if words(vec_ty) =>
            {
                let index = index.parse::<usize>().ok()?;
                if index >= 4 {
                    return None;
                }
                if index == i {
                    return Some(Lane { input: *input, projection });
                }
                vec
            }
            InstKind::ShuffleVector { v1, v2, v1_ty, v2_ty, mask_ty, mask } if words(v1_ty) && words(v2_ty) && words(mask_ty) => {
                let index = constant_at(mask, i)?.parse::<usize>().ok()?;
                if index >= 8 {
                    return None;
                }
                i = index % 4;
                if index < 4 { v1 } else { v2 }
            }
            InstKind::Binary { op: op @ (BinaryOp::And | BinaryOp::LShr), flags, ty, lhs, rhs } if words(ty) && projection.is_none() && !flags.exact => {
                let n = constant_at(rhs, i)?;
                if *op == BinaryOp::LShr && n.parse::<u32>().ok()? >= 32 {
                    return None;
                }
                projection = Some((*op, n));
                lhs
            }
            _ => return None,
        };
        let Operand::Local(previous) = source else { return None };
        value = *previous;
    }
    None
}

/// Only a loop with a constant seed and a single back edge. A broadcast
/// must use one scalar for all lanes and cheap factors. An unscaled sum
/// must recover all four inputs from scalar projections.
fn recurrence<'a>(block: &BasicBlock<'a>, phi: &Inst<'a>) -> Option<Recurrence<'a>> {
    let head = join(block.label?, phi)?;
    let product = definition(block, head.product)?;
    let (mix, factors) = match product {
        InstKind::Binary { op: BinaryOp::Mul, flags, ty, lhs: Operand::Local(mix), rhs } if words(ty) && !flags.nsw && !flags.nuw => {
            let factors = literals(rhs)?;
            for factor in factors {
                let n = factor.parse::<u32>().ok()?;
                if n < 3 || !((n - 1).is_power_of_two() || n.wrapping_add(1).is_power_of_two()) {
                    return None;
                }
            }
            (definition(block, *mix)?, Some(factors))
        }
        _ => (product, None),
    };
    let InstKind::Binary { op, flags, ty, lhs: Operand::Local(a), rhs: Operand::Local(b) } = mix else { return None };
    if !words(ty) || !matches!(op, BinaryOp::Xor | BinaryOp::Add) || flags.nsw || flags.nuw {
        return None;
    }
    let input = if Some(*a) == phi.dest {
        *b
    } else if Some(*b) == phi.dest {
        *a
    } else {
        return None;
    };
    let lanes = [lane(block, input, 0)?, lane(block, input, 1)?, lane(block, input, 2)?, lane(block, input, 3)?];
    if factors.is_some() {
        if lanes.iter().any(|v| v.input != lanes[0].input || v.projection.is_some()) {
            return None;
        }
    } else if *op != BinaryOp::Add || lanes.iter().any(|v| v.projection.is_none()) {
        return None;
    }
    Some(Recurrence { factors, lanes, op: *op, head })
}

fn fresh<'a>(f: &Function<'a>) -> Option<u32> {
    let params = f.params.iter().filter_map(|p| p.name);
    let blocks = f.blocks.iter().filter_map(|b| b.label);
    let values = f.blocks.iter().flat_map(|b| &b.insts).filter_map(|i| i.dest);
    let last = params
        .chain(blocks)
        .chain(values)
        .filter_map(|name| match name {
            LocalRef::Numbered(n) => Some(n),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    last.checked_add(26)?;
    Some(last + 1)
}

fn pack<'a>(original: &Inst<'a>, lanes: [LocalRef<'a>; 4], name: &mut impl FnMut() -> LocalRef<'a>) -> Vec<Inst<'a>> {
    let mut result = Vec::new();
    let mut vector = Operand::Const(Constant::Poison);
    for (i, element) in lanes.into_iter().enumerate() {
        let dest = if i == 3 { original.dest.unwrap() } else { name() };
        let kind = InstKind::InsertElement {
            vec_ty: Type::Vector { count: 4, scalable: false, elem: Box::new(Type::Int(32)) },
            vec: vector,
            elem_ty: Type::Int(32),
            elem: Operand::Local(element),
            idx_ty: Type::Int(32),
            idx: Operand::Const(Constant::Int(["0", "1", "2", "3"][i])),
        };
        result.push(Inst { dest: Some(dest), kind, dbg: original.dbg, offset: original.offset });
        vector = Operand::Local(dest);
    }
    result
}

fn scalar_phis<'a>(original: &Inst<'a>, join: &Join<'a>, label: LocalRef<'a>, values: [LocalRef<'a>; 4], dests: [LocalRef<'a>; 4]) -> Vec<Inst<'a>> {
    let mut result = Vec::new();
    for ((seed, value), dest) in join.seeds.into_iter().zip(values).zip(dests) {
        let incoming = vec![(Operand::Const(Constant::Int(seed)), join.start), (Operand::Local(value), label)];
        let kind = InstKind::Phi { ty: Type::Int(32), incoming };
        result.push(Inst { dest: Some(dest), kind, dbg: original.dbg, offset: original.offset });
    }
    result
}

fn phis<'b, 'a>(block: &'b BasicBlock<'a>) -> impl Iterator<Item = (usize, &'b Inst<'a>)> {
    block.insts.iter().take_while(|i| matches!(i.kind, InstKind::Phi { .. })).enumerate()
}

/// Split both the loop-carried value and the exit phi so that packing
/// the result stays out of the hot loop. Preserve the vector product for
/// any other uses. If there are none, dead code elimination removes it.
pub(super) fn scalarize<'a>(f: &Function<'a>) -> Option<Function<'a>> {
    for (index, block) in f.blocks.iter().enumerate() {
        let Some((phi, r)) = phis(block).find_map(|(_, phi)| Some((phi, recurrence(block, phi)?))) else { continue };
        let label = block.label?;
        let exit = f.blocks.iter().enumerate().filter(|(i, _)| *i != index).find_map(|(i, b)| {
            phis(b).find_map(|(j, dest)| {
                let edge = join(label, dest)?;
                (edge.product == r.head.product && dest.dest.is_some()).then_some((i, j, edge))
            })
        });
        let Some((exit, pos, edge)) = exit else { continue };
        let mut next = fresh(f)?;
        let mut name = || {
            let id = LocalRef::Numbered(next);
            next += 1;
            id
        };
        let acc = std::array::from_fn(|_| name());
        let scaled = std::array::from_fn(|_| name());
        let result = std::array::from_fn(|_| name());
        let mut out = f.clone();
        let body = &mut out.blocks[index].insts;
        let update = body.iter().position(|i| i.dest == Some(r.head.product))?;
        let product = &body[update];
        let mut steps = Vec::new();
        for i in 0..4 {
            let binary = |dest, op, lhs, rhs| Inst {
                dest: Some(dest),
                dbg: product.dbg,
                offset: product.offset,
                kind: InstKind::Binary { op, flags: Default::default(), ty: Type::Int(32), lhs: Operand::Local(lhs), rhs },
            };
            let Lane { mut input, projection } = r.lanes[i];
            if let Some((op, n)) = projection {
                let projected = name();
                steps.push(binary(projected, op, input, Operand::Const(Constant::Int(n))));
                input = projected;
            }
            let mixed = if r.factors.is_some() { name() } else { scaled[i] };
            steps.push(binary(mixed, r.op, acc[i], Operand::Local(input)));
            if let Some(factors) = r.factors {
                steps.push(binary(scaled[i], BinaryOp::Mul, mixed, Operand::Const(Constant::Int(factors[i]))));
            }
        }
        steps.extend(pack(product, scaled, &mut name));
        body.splice(update..=update, steps);
        body.splice(0..0, scalar_phis(phi, &r.head, label, scaled, acc));
        let original = &f.blocks[exit].insts[pos];
        let after = phis(&f.blocks[exit]).count();
        let body = &mut out.blocks[exit].insts;
        body.splice(after..after, pack(original, result, &mut name));
        body.splice(pos..=pos, scalar_phis(original, &edge, label, scaled, result));
        return Some(out);
    }
    split_sums(f)
}

fn wrapping_add<'a>(block: &BasicBlock<'a>, name: LocalRef<'a>) -> Option<[LocalRef<'a>; 2]> {
    let InstKind::Binary { op: BinaryOp::Add, flags, ty, lhs: Operand::Local(x), rhs: Operand::Local(y) } = definition(block, name)? else { return None };
    (words(ty) && !flags.nsw && !flags.nuw).then_some([*x, *y])
}

fn terms<'a>(block: &BasicBlock<'a>, phi: &Inst<'a>, update: LocalRef<'a>) -> Option<[LocalRef<'a>; 2]> {
    let [a, b] = wrapping_add(block, update)?;
    for (inner, y) in [(a, b), (b, a)] {
        let Some([l, r]) = wrapping_add(block, inner) else { continue };
        let x = if Some(l) == phi.dest {
            r
        } else if Some(r) == phi.dest {
            l
        } else {
            continue;
        };
        for (shift, mul) in [(x, y), (y, x)] {
            if let Some(InstKind::Binary { op: BinaryOp::LShr, rhs, .. }) = definition(block, shift)
                && let Some(lanes) = literals(rhs)
                && lanes.iter().all(|n| *n == lanes[0])
                && matches!(lanes[0].parse::<u32>(), Ok(1..32))
                && matches!(definition(block, mul), Some(InstKind::Binary { op: BinaryOp::Mul, .. }))
            {
                return Some([shift, mul]);
            }
        }
    }
    None
}

/// NEON can fold both the shift and the multiplication into their own
/// accumulations. For wrapping arithmetic, the sum of those accumulators
/// is the original recurrence at every iteration. Leave the old phi and
/// partial sum available for any other uses and let DCE discard them.
fn split_sums<'a>(f: &Function<'a>) -> Option<Function<'a>> {
    for (index, block) in f.blocks.iter().enumerate() {
        let Some(label) = block.label else { continue };
        let mut sums = phis(block)
            .filter_map(|(_, phi)| {
                let head = join(label, phi)?;
                Some((phi, head.product, terms(block, phi, head.product)?))
            })
            .peekable();
        if sums.peek().is_none() {
            continue;
        }
        let mut out = f.clone();
        let body = &mut out.blocks[index].insts;
        let mut next = fresh(f)?;
        let mut name = || {
            let id = LocalRef::Numbered(next);
            next += 1;
            id
        };
        // Introduce at most eight vector accumulators per loop.
        let mut carries = Vec::new();
        for (phi, update, values) in sums.take(4) {
            let pos = body.iter().position(|i| i.dest == Some(update))?;
            let mut add = body[pos].clone();
            let mut steps = Vec::new();
            let sums = [name(), name()];
            for i in 0..2 {
                let mut carry = phi.clone();
                carry.dest = Some(name());
                let InstKind::Phi { incoming, .. } = &mut carry.kind else { return None };
                for (value, pred) in incoming {
                    if *pred == label {
                        *value = Operand::Local(sums[i]);
                    } else if i == 1 {
                        *value = Operand::Const(Constant::ZeroInitializer);
                    }
                }
                let mut step = add.clone();
                step.dest = Some(sums[i]);
                let InstKind::Binary { lhs, rhs, .. } = &mut step.kind else { return None };
                *lhs = Operand::Local(values[i]);
                *rhs = Operand::Local(carry.dest?);
                steps.push(step);
                carries.push(carry);
            }
            let InstKind::Binary { lhs, rhs, .. } = &mut add.kind else { return None };
            *lhs = Operand::Local(sums[0]);
            *rhs = Operand::Local(sums[1]);
            steps.push(add);
            body.splice(pos..=pos, steps);
        }
        body.splice(0..0, carries);
        return Some(out);
    }
    None
}
