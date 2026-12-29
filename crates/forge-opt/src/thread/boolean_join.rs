//! An inverted short-circuit comparison often arrives as a byte parameter
//! followed by XOR with one. Swapping the two outgoing edges exposes a
//! plain branch tail that the incoming comparisons can branch to directly.
use super::*;

pub(super) fn invert(f: &mut Function) -> bool {
    let entry = f.entry_block();
    let mut candidates = SmallVec::<[_; 4]>::new();
    for &b in &f.layout {
        if Some(b) != entry
            && let &[xor, term] = f.block_insts(b)
            && let &[p] = f.block_params(b)
            && f.value_type(p) == Type::I8
            && let InstData::Binary {
                op: BinaryOp::Bxor,
                args: [x, y],
            } = *f.inst(xor)
            && let InstData::Brif {
                cond,
                then_dest,
                else_dest,
            } = *f.inst(term)
            && f.resolve(cond) == f.first_result(xor)
            && then_dest.block != b
            && else_dest.block != b
            && ((f.resolve(x) == p && iconst_of(f, y) == Some((Type::I8, 1)))
                || (f.resolve(y) == p && iconst_of(f, x) == Some((Type::I8, 1))))
        {
            candidates.push((b, p, xor, term, then_dest, else_dest));
        }
    }
    if candidates.is_empty() {
        return false;
    }
    let incoming = incoming_edges(f);
    let uses = use_counts(f);
    // Swapping one branch changes its edge indices. Prove every incoming
    // value before applying any swaps, including chains of adjacent joins.
    candidates.retain(|candidate| {
        let (b, p, xor, ..) = *candidate;
        let edges = &incoming[b.index()];
        uses[f.first_result(xor).index()] == 1
            && uses[p.index()] == 1
            && !edges.is_empty()
            && edges.iter().all(|&(i, k)| {
                if !matches!(f.inst(i), InstData::Jump { .. } | InstData::Brif { .. }) {
                    return false;
                }
                let &[v] = f.list(edge(f, i, k as usize).args) else {
                    return false;
                };
                matches!(
                    f.value_inst_data(f.resolve(v)),
                    Some(InstData::Icmp { .. } | InstData::Fcmp { .. })
                ) || matches!(iconst_of(f, v), Some((_, 0 | 1)))
            })
    });
    let changed = !candidates.is_empty();
    for (b, p, _, term, then_dest, else_dest) in candidates {
        f.blocks[b.index()].insts.remove(0);
        *f.inst_mut(term) = InstData::Brif {
            cond: p,
            then_dest: else_dest,
            else_dest: then_dest,
        };
    }
    changed
}
