//! AArch64 scalar memory operands take a scaled register or a displacement,
//! never both. For large fields indexed in a loop, move just the fixed
//! part of the address into its predecessor. The scaled add can then be
//! folded into the access. Do this after address canonicalization.
use crate::util::{analyses_loops, inst_blocks, make1, may_have_loops, use_counts};
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

fn indexed(f: &Function, i: Inst) -> Option<(Inst, Value, Value, i32)> {
    let (ty, addr, off) = match *f.inst(i) {
        InstData::Load {
            ty, addr, offset, ..
        } => (ty, addr, offset),
        InstData::Store {
            value,
            addr,
            offset,
            ..
        } => (f.value_type(value), addr, offset),
        _ => return None,
    };
    // A single add-immediate makes the bias, but it does not fit in the
    // scaled 12-bit displacement of this particular access.
    if off <= 0
        || off % 4096 != 0
        || off / 4096 > 4095
        || !ty.is_int()
        || !matches!(ty.bytes(), 2 | 4 | 8)
        || off as u32 <= 4095 * ty.bytes()
    {
        return None;
    }
    let add = f.value_inst(f.resolve(addr))?;
    let InstData::Binary {
        op: BinaryOp::Iadd,
        args: [a, b],
    } = *f.inst(add)
    else {
        return None;
    };
    for (base, index) in [(a, b), (b, a)] {
        if let Some((_, scale)) = super::scaled(f, index)
            && f.iconst_value(f.resolve(scale)) == Some(i64::from(ty.bytes().ilog2()))
        {
            return Some((add, f.resolve(base), f.resolve(index), off));
        }
    }
    None
}

pub(super) fn run(f: &mut Function) -> bool {
    if f.ptr_32 || f.opt_size != OptSize::None || !may_have_loops(f) {
        return false;
    }
    let mut groups = FxHashMap::<_, SmallVec<[Inst; 2]>>::default();
    let mut order = Vec::new();
    for (_, i) in f.layout_insts() {
        if let Some(key) = indexed(f, i) {
            let group = groups.entry(key).or_default();
            if group.is_empty() {
                order.push(key);
            }
            group.push(i);
        }
    }
    if order.is_empty() {
        return false;
    }
    let analyses = analyses_loops(f);
    let (dt, li) = (analyses.dt(), analyses.li());
    let homes = inst_blocks(f);
    let uses = use_counts(f);
    let mut biased = FxHashMap::default();
    let mut budget = vec![2u8; li.loops.len()];
    for key @ (add, base, index, off) in order {
        let accesses = &groups[&key];
        // Changing the address add itself is legal only when all its uses
        // access the same field. Never move or duplicate the memory ops.
        if accesses.len() != uses[f.first_result(add).index()] as usize {
            continue;
        }
        let Some(k) = li.block_loop[homes[add.index()].index()] else {
            continue;
        };
        let l = &li.loops[k as usize];
        if l.blocks.len() > 16 || f.blocks[l.header.index()].cold {
            continue;
        }
        let Some(ph) = dt.idom(l.header) else {
            continue;
        };
        if !analyses.cfg.preds(l.header).contains(&ph)
            || !matches!(
                f.terminator(ph).map(|t| f.inst(t)),
                Some(InstData::Jump { .. } | InstData::Brif { .. })
            )
        {
            continue;
        }
        let def = match f.value_def(base) {
            ValueDef::Param(b, _) => b,
            ValueDef::Result(i, _) => homes[i.index()],
            ValueDef::Alias(_) => continue,
        };
        if !def.is_valid() || !dt.dominates(def, ph) {
            continue;
        }
        let adjusted = if let Some(&v) = biased.get(&(ph, base, off)) {
            v
        } else {
            // Keep at most two additional bases live per loop.
            if budget[k as usize] == 0 {
                continue;
            }
            budget[k as usize] -= 1;
            let (c, bias) = make1(
                f,
                InstData::Iconst {
                    ty: Type::I64,
                    imm: i64::from(off),
                },
                Type::I64,
            );
            let (a, v) = make1(
                f,
                InstData::Binary {
                    op: BinaryOp::Iadd,
                    args: [base, bias],
                },
                Type::I64,
            );
            f.copy_loc(add, a);
            let ins = &mut f.blocks[ph.index()].insts;
            let at = ins.len() - 1;
            ins.splice(at..at, [c, a]);
            biased.insert((ph, base, off), v);
            v
        };
        *f.inst_mut(add) = InstData::Binary {
            op: BinaryOp::Iadd,
            args: [adjusted, index],
        };
        for &i in accesses {
            match f.inst_mut(i) {
                InstData::Load { offset, .. } | InstData::Store { offset, .. } => *offset = 0,
                _ => unreachable!(),
            }
        }
    }
    !biased.is_empty()
}
