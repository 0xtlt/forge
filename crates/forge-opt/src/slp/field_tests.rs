//! Pack branches testing the same bit field of consecutive words. An AND of
//! equality tests (or OR of inequalities) need not narrow or pack each field:
//! OR the XOR differences, mask once and test for zero. On x86 the masked
//! reduction lowers to ptest. Match before split_tests separates the leaves.

use super::*;

const MAX: usize = 8;
type Leaves = SmallVec<[[Value; 2]; MAX]>;

fn collect(f: &Function, v: Value, op: BinaryOp, cc: IntCC, out: &mut Leaves, budget: &mut usize) -> Option<()> {
    *budget = budget.checked_sub(1)?;
    match *f.value_inst_data(v)? {
        InstData::Binary { op: bin, args: [a, b] } if bin == op => {
            collect(f, a, op, cc, out, budget)?;
            collect(f, b, op, cc, out, budget)?;
        }
        InstData::Icmp { cc: cmp, args } if cmp == cc => out.push(args.map(|a| f.resolve(a))),
        _ => return None,
    }
    Some(())
}

struct Pack {
    addr: Value,
    offset: i32,
    flags: MemFlags,
    shape: VecShape,
    count: usize,
    key: Value,
    shift: u32,
    cc: IntCC,
}

fn extract(f: &Function, field: Value) -> Option<(Value, u32)> {
    let InstData::Unary { op: UnaryOp::Trunc, arg, .. } = *f.value_inst_data(field)? else { return None };
    let InstData::Binary { op: BinaryOp::Ushr, args: [word, amount] } = *f.value_inst_data(arg)? else { return None };
    let shift = u32::try_from(iconst_of(f, amount)?.1).ok()?;
    // Shifting the key back into place must not drop any of its bits.
    (shift <= f.value_type(word).bits() - f.value_type(field).bits()).then_some((f.resolve(word), shift))
}

fn candidate(f: &Function, b: Block, uses: &mut Option<Vec<u32>>) -> Option<Pack> {
    let [body @ .., root, term] = f.block_insts(b) else { return None };
    if body.len() < 4 * 4 {
        return None;
    }
    let InstData::Brif { cond, .. } = *f.inst(*term) else { return None };
    if f.value_inst(cond) != Some(*root) {
        return None;
    }
    let InstData::Binary { op, .. } = *f.inst(*root) else { return None };
    let cc = match op {
        BinaryOp::Band => IntCC::Eq,
        BinaryOp::Bor => IntCC::Ne,
        _ => return None,
    };
    let mut leaves = Leaves::new();
    let mut budget = 2 * MAX - 1;
    collect(f, cond, op, cc, &mut leaves, &mut budget)?;
    if !matches!(leaves.len(), 4 | 8) {
        return None;
    }
    let key = leaves[0].into_iter().find(|v| leaves[1].contains(v))?;
    let mut words = SmallVec::<[(i32, Inst); MAX]>::new();
    let mut common = None;
    let mut flags = MemFlags::NOTRAP;
    for [x, y] in leaves {
        let field = if x == key { y } else if y == key { x } else { return None };
        let (word, shift) = extract(f, field)?;
        let load = f.value_inst(word)?;
        let InstData::Load { ty, addr, offset, flags: fl } = *f.inst(load) else { return None };
        if !matches!(ty, Type::I32 | Type::I64) || !fl.contains(MemFlags::NOTRAP) || fl.contains(MemFlags::VOLATILE) {
            return None;
        }
        let spec = (ty, f.resolve(addr), shift);
        if *common.get_or_insert(spec) != spec {
            return None;
        }
        flags = if words.is_empty() { fl } else { flags.common(fl) };
        words.push((offset, load));
    }
    let (ty, addr, shift) = common?;
    let shape = VecShape::from_lane(ty)?;
    let count = words.len() / shape.lanes() as usize;
    if count < 2 || !count.is_power_of_two() {
        return None;
    }
    words.sort_unstable_by_key(|&(off, _)| off);
    let offset = words[0].0;
    for (k, &(off, _)) in words.iter().enumerate() {
        if offset.checked_add(k as i32 * ty.bytes() as i32)? != off {
            return None;
        }
    }
    // Sink only local, single-use loads from a straight-line suffix with
    // no writes, traps, calls, fences or volatile accesses. No over-read:
    // each 16-byte load replaces a complete tile at the same base.
    let mut found = 0;
    for &i in body.iter().rev() {
        match *f.inst(i) {
            InstData::Load { flags, .. } if flags.contains(MemFlags::NOTRAP) && !flags.contains(MemFlags::VOLATILE) => {
                if words.iter().any(|&(_, l)| l == i) {
                    found += 1;
                    if found == words.len() {
                        break;
                    }
                }
            }
            ref data if data.is_pure() => {}
            _ => return None,
        }
    }
    if found != words.len() {
        return None;
    }
    let uses = uses.get_or_insert_with(|| f.use_counts());
    if words.iter().any(|&(_, i)| uses[f.first_result(i).index()] != 1) {
        return None;
    }
    Some(Pack { addr, offset, flags: flags.widened(), shape, count, key, shift, cc })
}

fn emit_test(f: &mut Function, b: Block, pack: Pack) {
    let Pack { addr, offset, flags, shape, count, key, shift, cc } = pack;
    let ty = shape.lane_ty();
    let mask = crate::fold::vsplat(shape, u128::from(f.value_type(key).mask()) << shift);
    // A key taken from the same field already has a word in the right
    // position. Other bits are ignored by the final mask. Reusing it lets
    // the normal SLP hoister move the splat outside a scan loop.
    let source = extract(f, key).filter(|&(word, n)| n == shift && f.value_type(word) == ty);
    let mut ins = SmallVec::<[Inst; 20]>::new();
    let mut push = |data, ty| {
        let (i, v) = make1(f, data, ty);
        ins.push(i);
        v
    };
    let aligned = if let Some((word, _)) = source {
        word
    } else {
        let wide = push(InstData::Unary { op: UnaryOp::Uext, ty, arg: key }, ty);
        let amount = push(InstData::Iconst { ty, imm: i64::from(shift) }, ty);
        push(InstData::Binary { op: BinaryOp::Ishl, args: [wide, amount] }, ty)
    };
    let expected = push(InstData::Splat { shape, arg: aligned }, Type::V128);
    let mut diffs = SmallVec::<[Value; 4]>::new();
    for k in 0..count {
        let offset = offset + 16 * k as i32;
        let word = push(InstData::Load { ty: Type::V128, addr, offset, flags }, Type::V128);
        diffs.push(push(InstData::VBinary { op: BinaryOp::Bxor, shape, args: [word, expected] }, Type::V128));
    }
    while diffs.len() > 1 {
        let half = diffs.len() / 2;
        for i in 0..half {
            let args = [diffs[2 * i], diffs[2 * i + 1]];
            diffs[i] = push(InstData::VBinary { op: BinaryOp::Bor, shape, args }, Type::V128);
        }
        diffs.truncate(half);
    }
    let mask = push(vconst_data(mask), Type::V128);
    let arg = push(InstData::VBinary { op: BinaryOp::Band, shape, args: [diffs[0], mask] }, Type::V128);
    let any = push(InstData::VReduce { op: BinaryOp::Umax, shape: VecShape::I8x16, arg }, Type::I8);
    let zero = push(InstData::Iconst { ty: Type::I8, imm: 0 }, Type::I8);
    let at = f.block_insts(b).len() - 2;
    let root = f.block_insts(b)[at];
    *f.inst_mut(root) = InstData::Icmp { cc, args: [any, zero] };
    f.blocks[b.index()].insts.splice(at..at, ins);
}

pub(super) fn pack(f: &mut Function, touched: &mut SmallVec<[Block; 4]>) -> bool {
    let mut uses = None;
    let mut changed = false;
    for idx in 0..f.layout.len() {
        let b = f.layout[idx];
        if let Some(pack) = candidate(f, b, &mut uses) {
            emit_test(f, b, pack);
            if !touched.contains(&b) {
                touched.push(b);
            }
            changed = true;
        }
    }
    changed
}
