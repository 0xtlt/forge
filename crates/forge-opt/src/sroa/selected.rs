//! A reference selected by an inlined min/max may be loaded immediately
//! at the join. Load on each incoming edge instead, so that scalar
//! replacement can promote each slot independently. Only the original
//! address is read on a given path.

use crate::util::{make1, pipe_fast_mark_cfg_dirty, use_counts};
use forge_ir::analysis::Cfg;
use forge_ir::*;

fn slot(f: &Function, edge: BlockCall, offset: i32, ty: Type) -> Option<Value> {
    let &[v] = f.list(edge.args) else { return None };
    let v = f.resolve(v);
    let InstData::StackAddr { slot, offset: base } = *f.value_inst_data(v)? else {
        return None;
    };
    let start = i64::from(base) + i64::from(offset);
    let end = start + i64::from(ty.bytes());
    (start >= 0 && end <= i64::from(f.slots[slot.index()].size)).then_some(v)
}

pub(super) fn split(f: &mut Function) -> bool {
    if !f.pgo_block_counts.is_empty() || f.opt_size != OptSize::None {
        return false;
    }
    let mut analysis = None;
    let mut changed = 0;
    for k in 0..f.layout.len() {
        let b = f.layout[k];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Brif {
            cond,
            then_dest,
            else_dest,
        } = *f.inst(t)
        else {
            continue;
        };
        let join = then_dest.block;
        if join != else_dest.block || join == b || Some(join) == f.entry_block() {
            continue;
        }
        let &[p] = f.block_params(join) else { continue };
        let Some(&read) = f.block_insts(join).first() else {
            continue;
        };
        let InstData::Load {
            ty,
            flags,
            addr,
            offset,
        } = *f.inst(read)
        else {
            continue;
        };
        if flags.contains(MemFlags::VOLATILE) || f.resolve(addr) != p || !ty.is_int() {
            continue;
        }
        let (Some(a), Some(d)) = (
            slot(f, then_dest, offset, ty),
            slot(f, else_dest, offset, ty),
        ) else {
            continue;
        };
        if a == d {
            continue;
        }
        let (cfg, uses) = analysis.get_or_insert_with(|| (Cfg::compute(f), use_counts(f)));
        if cfg.preds(join).iter().any(|&from| from != b) || uses[p.index()] != 1 {
            continue;
        }
        let [then_dest, else_dest] = [a, d].map(|addr| {
            let arm = f.append_block();
            f.blocks[arm.index()].cold = f.blocks[join.index()].cold;
            let (i, value) = make1(
                f,
                InstData::Load {
                    ty,
                    flags,
                    addr,
                    offset,
                },
                ty,
            );
            f.append_inst(arm, i);
            let dest = f.block_call(join, &[value]);
            let j = f.make_inst(InstData::Jump { dest }, &[]);
            f.append_inst(arm, j);
            f.block_call(arm, &[])
        });
        f.insts[t.index()] = InstData::Brif {
            cond,
            then_dest,
            else_dest,
        };
        f.blocks[join.index()].params.clear();
        let replacement = f.append_block_param(join, ty);
        f.replace_uses(f.first_result(read), replacement);
        f.blocks[join.index()].insts.remove(0);
        changed += 1;
        if changed == 8 {
            break;
        }
    }
    if changed == 0 {
        return false;
    }
    f.resolve_all_aliases();
    pipe_fast_mark_cfg_dirty();
    true
}
