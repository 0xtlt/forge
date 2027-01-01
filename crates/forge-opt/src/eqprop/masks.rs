//! Reuse a tag byte after its high bits were proved clear by a branch.
//! The same rule applies to larger integers and unsigned range guards.
use crate::util::{analyses_dom, iconst_of};
use forge_ir::*;
use smallvec::SmallVec;

/// Does taking this edge prove that `x & keep` equals `x`?
fn proves(f: &Function, cond: Value, taken: bool, x: Value, keep: u128) -> bool {
    let Some(test) = f.value_inst_data(f.resolve(cond)) else {
        return false;
    };
    let (a, b) = match *test {
        InstData::Binary { args, .. } | InstData::Icmp { args, .. } => (args[0], args[1]),
        _ => return false,
    };
    let left = f.resolve(a) == x;
    let k = if left {
        b
    } else if f.resolve(b) == x {
        a
    } else {
        return false;
    };
    let Some((ty, n)) = iconst_of(f, k) else {
        return false;
    };
    let width = f.value_type(x).bits();
    // A bound must cover every possible bit below the highest set one.
    let low = keep.trailing_ones();
    match *test {
        InstData::Binary {
            op: BinaryOp::Ushr, ..
        } => left && !taken && n < u128::from(width) && n <= u128::from(low),
        InstData::Binary {
            op: BinaryOp::Band, ..
        } => !taken && (keep | n) == crate::util::mask(ty, u128::MAX),
        InstData::Icmp { cc, .. } => {
            let cc = if left { cc } else { cc.swap() };
            let limit = match (cc, taken) {
                (IntCC::Ult, true) | (IntCC::Uge, false) => n.checked_sub(1),
                (IntCC::Ule, true) | (IntCC::Ugt, false) => Some(n),
                _ => None,
            };
            limit.is_some_and(|k| u128::BITS - k.leading_zeros() <= low)
        }
        _ => false,
    }
}

pub(super) fn run(f: &mut Function) -> bool {
    let mut masks = SmallVec::<[_; 4]>::new();
    for (b, i) in f.layout_insts() {
        let InstData::Binary {
            op: BinaryOp::Band,
            args: [a, c],
        } = *f.inst(i)
        else {
            continue;
        };
        let (x, keep) = match (iconst_of(f, a), iconst_of(f, c)) {
            (Some((_, k)), None) => (c, k),
            (None, Some((_, k))) => (a, k),
            _ => continue,
        };
        if f.value_type(x).is_int() && Some(b) != f.entry_block() {
            masks.push((b, i, f.resolve(x), keep));
            if masks.len() == 64 {
                break;
            }
        }
    }
    if masks.is_empty() {
        return false;
    }
    let info = analyses_dom(f);
    let mut changed = false;
    for (b, i, x, keep) in masks {
        let mut arm = b;
        for _ in 0..8 {
            let Some(p) = info.dt().idom(arm) else { break };
            if info.cfg.preds(arm) == [p]
                && let Some(&InstData::Brif {
                    cond,
                    then_dest,
                    else_dest,
                }) = f.terminator(p).map(|t| f.inst(t))
                && then_dest.block != else_dest.block
                && proves(f, cond, then_dest.block == arm, x, keep)
            {
                f.replace_uses(f.first_result(i), x);
                f.blocks[b.index()].insts.retain(|&j| j != i);
                changed = true;
                break;
            }
            arm = p;
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}
