//! Reuse a conditional value when both arms match an earlier diamond.
//! A tagged union can hold a short length in its tag or a full length
//! in a separate field. Reuse the joined value without speculating the
//! load from the inactive representation.

use super::*;
use forge_ir::analysis::{Cfg, DomTree};

#[derive(Clone, Copy)]
struct Choice {
    head: Block,
    cond: Value,
    arms: [Block; 2],
    join: Block,
}

fn choice(f: &Function, head: Block) -> Option<Choice> {
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(f.terminator(head)?)
    else {
        return None;
    };
    if !then_dest.args.is_empty()
        || !else_dest.args.is_empty()
        || then_dest.block == else_dest.block
    {
        return None;
    }
    let arms = [then_dest.block, else_dest.block];
    let mut join = None;
    let mut load = false;
    for b in arms {
        let (&last, body) = f.block_insts(b).split_last()?;
        if body.len() > 4 {
            return None;
        }
        let InstData::Jump { dest } = *f.inst(last) else {
            return None;
        };
        if f.list(dest.args).len() != 1
            || join.is_some_and(|j| j != dest.block)
            || dest.block == head
            || arms.contains(&dest.block)
        {
            return None;
        }
        join = Some(dest.block);
        for &i in body {
            match f.inst(i) {
                InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE) => load = true,
                d @ (InstData::Iconst { .. }
                | InstData::Unary { .. }
                | InstData::Binary { .. }
                | InstData::Icmp { .. }
                | InstData::Select { .. })
                    if speculatable_pure(d) => {}
                _ => return None,
            }
        }
    }
    load.then_some(Choice {
        head,
        cond: f.resolve(cond),
        arms,
        join: join?,
    })
}

fn same_arm(f: &Function, a: Block, b: Block) -> bool {
    let x = f.block_insts(a);
    let y = f.block_insts(b);
    if x.len() != y.len() {
        return false;
    }
    for (i, (&u, &v)) in x.iter().zip(y).enumerate() {
        let map = |w| {
            let w = f.resolve(w);
            y[..i]
                .iter()
                .position(|&n| f.first_result(n) == w)
                .map_or(w, |j| f.first_result(x[j]))
        };
        let mut earlier = *f.inst(u);
        let mut later = *f.inst(v);
        if let (InstData::Jump { dest: first }, InstData::Jump { dest: second }) = (earlier, later)
        {
            return f.resolve(f.list(first.args)[0]) == map(f.list(second.args)[0]);
        }
        crate::inline::remap_fixed(&mut earlier, |w| f.resolve(w));
        crate::inline::remap_fixed(&mut later, map);
        if earlier != later {
            return false;
        }
    }
    false
}

// Walk every path backwards to the first join. Neither the old tag
// nor a matching load address can be used across an unchecked backedge.
fn clean(
    f: &Function,
    cx: &PassCtx,
    cfg: &Cfg,
    dt: &DomTree,
    from: Block,
    to: Block,
    budget: &mut usize,
) -> bool {
    if !dt.dominates(from, to) {
        return false;
    }
    let mut todo: SmallVec<[Block; 16]> = smallvec::smallvec![to];
    let mut seen: SmallVec<[Block; 16]> = SmallVec::new();
    while let Some(b) = todo.pop() {
        if seen.contains(&b) {
            continue;
        }
        if seen.len() >= 24 {
            return false;
        }
        seen.push(b);
        for &i in f.block_insts(b) {
            let Some(left) = budget.checked_sub(1) else {
                return false;
            };
            *budget = left;
            let d = f.inst(i);
            if crate::fnattr::inst_clobbers(cx, d)
                || matches!(
                    d,
                    InstData::Lifetime { .. }
                        | InstData::AtomicLoad { .. }
                        | InstData::Invoke { .. }
                )
                || matches!(d,InstData::Load{flags,..} if flags.contains(MemFlags::VOLATILE))
            {
                return false;
            }
        }
        if b == from {
            continue;
        }
        for &p in cfg.preds(b) {
            if !dt.is_reachable(p)
                || dt.rpo_index[p.index()] >= dt.rpo_index[b.index()]
                || todo.len() >= 32
            {
                return false;
            }
            todo.push(p);
        }
    }
    true
}

pub(super) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.layout.len() < 7 || cx.level < crate::OptLevel::O2 {
        return false;
    }
    let mut candidates: SmallVec<[Choice; 4]> = f
        .layout
        .iter()
        .filter_map(|&b| choice(f, b))
        .take(48)
        .collect();
    if candidates.len() < 2 {
        return false;
    }
    let ana = analyses_dom(f);
    let cfg = &ana.cfg;
    let dt = ana.dt();
    candidates.retain(|p| {
        dt.is_reachable(p.head)
            && cfg.preds(p.join).len() == 2
            && p.arms.iter().all(|&b| cfg.preds(b) == [p.head])
    });
    candidates.sort_unstable_by_key(|p| dt.rpo_index[p.head.index()]);
    let mut budget = 512 + f.layout.len();
    let mut changed = false;
    for (i, current) in candidates.iter().enumerate() {
        for prev in &candidates[..i] {
            if current.cond != prev.cond
                || !prev
                    .arms
                    .iter()
                    .zip(current.arms)
                    .all(|(&x, y)| same_arm(f, x, y))
                || !clean(f, cx, cfg, dt, prev.join, current.head, &mut budget)
            {
                continue;
            }
            let term = f.terminator(current.head).unwrap();
            let val = f.block_params(prev.join)[0];
            let dest = f.block_call(current.join, &[val]);
            f.insts[term.index()] = InstData::Jump { dest };
            changed = true;
            break;
        }
    }
    if changed {
        remove_unreachable_blocks(f);
    }
    changed
}
