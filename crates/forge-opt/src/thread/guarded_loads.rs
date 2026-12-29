//! Duplicating a correlated join can leave a guard and its successor
//! reading the same field. Forward the tested value only when a short
//! detour is the sole other way in and cannot have changed memory.
use forge_ir::{analysis::Cfg, *};
use smallvec::SmallVec;

fn transparent(data: &InstData) -> bool {
    match data {
        InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
        InstData::TlsAddr { .. } | InstData::VariadicStart => false,
        _ => data.is_pure(),
    }
}

fn detour(f: &Function, cfg: &Cfg, head: Block, join: Block) -> bool {
    if head == join || Some(join) == f.entry_block() {
        return false;
    }
    let &[a, b] = cfg.preds(join) else {
        return false;
    };
    let mut arm = if a == head {
        b
    } else if b == head {
        a
    } else {
        return false;
    };
    for _ in 0..3 {
        if arm == join || arm == head || Some(arm) == f.entry_block() {
            return false;
        }
        let &[pred] = cfg.preds(arm) else {
            return false;
        };
        let Some((&term, body)) = f.blocks[arm.index()].insts.split_last() else {
            return false;
        };
        if !matches!(f.inst(term), InstData::Brif { .. } | InstData::Jump { .. })
            || body.len() > 12
            || !body.iter().all(|&i| transparent(f.inst(i)))
        {
            return false;
        }
        if pred == head {
            return true;
        }
        arm = pred;
    }
    false
}

fn tested_load(f: &Function, head: Block, cond: Value) -> Option<Inst> {
    let test = f.value_inst(f.resolve(cond))?;
    let args = match *f.inst(test) {
        InstData::Icmp { args, .. } => args,
        InstData::Load { .. } => [cond; 2],
        _ => return None,
    };
    let (_, body) = f.blocks[head.index()].insts.split_last()?;
    for &i in body.iter().rev().take(8) {
        let data = f.inst(i);
        if !transparent(data) {
            break;
        }
        if let InstData::Load { ty, .. } = data
            && ty.is_int()
            && ty.bytes() <= 8
            && args.iter().any(|&a| f.resolve(a) == f.first_result(i))
        {
            return Some(i);
        }
    }
    None
}

pub(super) fn run(f: &mut Function) -> bool {
    let mut cfg = None;
    let mut dom = None;
    let mut edits = SmallVec::<[_; 4]>::new();
    for &head in &f.layout {
        let Some(InstData::Brif {
            cond,
            then_dest,
            else_dest,
        }) = f.terminator(head).map(|t| f.inst(t))
        else {
            continue;
        };
        if then_dest.block == else_dest.block {
            continue;
        }
        let Some(old) = tested_load(f, head, *cond) else {
            continue;
        };
        for join in [then_dest.block, else_dest.block] {
            for &i in f.blocks[join.index()].insts.iter().take(8) {
                if !transparent(f.inst(i)) {
                    break;
                }
                if head == join || f.inst(old) != f.inst(i) {
                    continue;
                }
                // This pass has already changed edges. Use the current CFG
                // and exclude isolated cycles without an entry path.
                let graph = cfg.get_or_insert_with(|| Cfg::compute(f));
                if detour(f, graph, head, join)
                    && dom
                        .get_or_insert_with(|| forge_ir::analysis::DomTree::compute(f, graph))
                        .idom(join)
                        == Some(head)
                {
                    edits.push((join, i, f.first_result(old)));
                }
                break;
            }
        }
        if edits.len() >= 32 {
            break;
        }
    }
    if edits.is_empty() {
        return false;
    }
    for (b, i, replacement) in edits {
        f.replace_uses(f.first_result(i), f.resolve(replacement));
        f.blocks[b.index()].insts.retain(|&j| j != i);
    }
    f.resolve_all_aliases();
    true
}
