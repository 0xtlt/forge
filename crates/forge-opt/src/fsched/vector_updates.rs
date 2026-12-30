//! Expose adjacent vector loads to the AArch64 pair combiner. A small
//! unrolled loop often has several independent load, update, store triples.
//! Keep the order within each class, including the arithmetic operations.
use forge_ir::*;

fn aligned(flags: MemFlags) -> bool {
    flags.contains(MemFlags::ALIGN16) && !flags.contains(MemFlags::VOLATILE)
}

fn update(f: &Function, decls: &ModuleDecls, triple: &[Inst]) -> Option<(Value, i32, Value)> {
    let &[read, op, write] = triple else {
        return None;
    };
    let InstData::Load {
        ty: Type::V128,
        addr,
        offset,
        flags,
    } = *f.inst(read)
    else {
        return None;
    };
    if !aligned(flags) || offset % 16 != 0 {
        return None;
    }
    let InstData::Store {
        value,
        addr: base,
        offset: dest,
        flags,
    } = *f.inst(write)
    else {
        return None;
    };
    if addr != base
        || offset != dest
        || !aligned(flags)
        || f.num_results(op) != 1
        || value != f.first_result(op)
        || f.value_type(value) != Type::V128
    {
        return None;
    }
    let [lhs, rhs] = match *f.inst(op) {
        InstData::VBinary { op, shape, args } if shape.lane_ty().is_int() && !op.can_trap() => args,
        InstData::Call { callee, args }
            if !decls.may_unwind(callee)
                && decls.func(callee).linkage == Linkage::Import
                && a64_intrinsic::is_pure(&decls.func(callee).name) =>
        {
            let &[x, y] = f.list(args) else { return None };
            [x, y]
        }
        _ => return None,
    };
    (lhs == f.first_result(read) && f.value_type(rhs) == Type::V128).then_some((addr, offset, rhs))
}

pub(super) fn run(f: &mut Function, decls: &ModuleDecls) -> bool {
    if !decls.aarch64 {
        return false;
    }
    let mut changed = false;
    for &b in &f.layout {
        let ops = &f.blocks[b.index()].insts;
        if !(7..=32).contains(&ops.len()) {
            continue;
        }
        let Some(InstData::Brif {
            then_dest,
            else_dest,
            ..
        }) = f.terminator(b).map(|t| f.inst(t))
        else {
            continue;
        };
        if then_dest.block != b && else_dest.block != b {
            continue;
        }
        let Some((addr, base, rhs)) = update(f, decls, &ops[..3]) else {
            continue;
        };
        // Same address value and distinct, consecutive 16-byte intervals.
        // No accesses or barriers other than those in these exact triples.
        let mut count = 1;
        for triple in ops[3..].as_chunks::<3>().0.iter().take(3) {
            let Some(off) = base.checked_add(16 * count) else {
                break;
            };
            if update(f, decls, triple) != Some((addr, off, rhs)) {
                break;
            }
            count += 1;
        }
        let count = match count {
            4 => 4,
            2 | 3 => 2,
            _ => continue,
        };
        let mut group = [ops[0]; 12];
        for i in 0..count {
            group[i] = ops[3 * i];
            group[count + i] = ops[3 * i + 1];
            group[2 * count + i] = ops[3 * i + 2];
        }
        f.blocks[b.index()].insts[..count * 3].copy_from_slice(&group[..count * 3]);
        changed = true;
    }
    changed
}
