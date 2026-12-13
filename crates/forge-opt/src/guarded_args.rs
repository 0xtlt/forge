//! Stop carrying an old payload around a loop when a join clears its tag.
//!
//! ```text
//! header(tag, a, b):
//!     ... brif tag, inspect, ...
//! inspect:
//!     ... brif more, refill, join(0, a)
//! refill:
//!     ... jump join(next_tag, next_payload)
//! join(t, p):
//!     ... jump header(t, p, p)
//! ```
//!
//! When both a and b are inspected only under the nonzero guard, the
//! empty edge may pass b instead of a. This can leave a dead and lets b
//! stay in its register. DCE removes the unused parameter and its inputs.
use crate::PassCtx;
use crate::util::{analyses_dom, edge, edge_mut, incoming_edges, use_counts};
use forge_ir::analysis::DomTree;
use forge_ir::*;

// Bound the number of use scans even in functions with many nested loops.
const MAX_CHECKS: usize = 32;

/// With a zero tag at the header, no path can reach a use before a fresh
/// execution of the header. The one exception is a backedge forwarding
/// the parameter to itself together with the unchanged tag. In that case
/// the same argument applies to the next iteration.
fn guarded(f: &Function, dt: &DomTree, header: Block, guard: Block, tag: usize, k: usize) -> bool {
    let v = f.block_params(header)[k];
    let flag = f.block_params(header)[tag];
    if f.resolve(v) != v {
        return false;
    }
    for &b in &dt.rpo {
        if !dt.dominates(header, b) || dt.dominates(guard, b) {
            continue;
        }
        for &i in f.block_insts(b) {
            let mut uses = 0;
            f.for_each_arg(i, |a| uses += usize::from(f.resolve(a) == v));
            if uses == 0 {
                continue;
            }
            f.for_each_dest(i, |d| {
                if d.block == header && f.resolve(f.list(d.args)[tag]) == flag && f.resolve(f.list(d.args)[k]) == v {
                    uses -= 1;
                }
            });
            if uses != 0 {
                return false;
            }
        }
    }
    true
}

pub fn run(f: &mut Function, _: &PassCtx) -> bool {
    let mut candidates = Vec::new();
    for &b in &f.layout {
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) else { continue };
        let ValueDef::Param(h, tag) = f.value_def(cond) else { continue };
        if then_dest.block == else_dest.block || h == then_dest.block || Some(h) == f.entry_block() || f.block_params(h).len() < 2 {
            continue;
        }
        candidates.push((h, tag as usize, then_dest.block));
    }
    if candidates.is_empty() {
        return false;
    }
    // Quick precheck before computing dominance, incoming edges, and use counts:
    // at least one block `join != h` must end in `Jump` to a candidate `(h, tag)`
    // passing one of `join`'s own parameters as `tag`.
    let has_join_edge = f.layout.iter().any(|&b| {
        let Some(t) = f.terminator(b) else { return false };
        let InstData::Jump { dest } = *f.inst(t) else { return false };
        candidates.iter().any(|&(h, tag, _)| {
            dest.block == h
                && b != h
                && matches!(f.value_def(f.list(dest.args)[tag]), ValueDef::Param(join, _) if join == b)
        })
    });
    if !has_join_edge {
        return false;
    }
    let ana = analyses_dom(f);
    let dt = ana.dt();
    let incoming = incoming_edges(f);
    let mut counts = use_counts(f);
    let mut changed = false;
    let mut budget = MAX_CHECKS;
    for (h, tag, guard) in candidates {
        // Only the true edge can enter the guarded region. The header
        // defines the tested value afresh on every trip around the loop.
        if incoming[guard.index()].len() != 1 || !dt.is_reachable(guard) || !dt.dominates(h, guard) {
            continue;
        }
        for &(j, _) in &incoming[h.index()] {
            let InstData::Jump { dest } = *f.inst(j) else { continue };
            let ValueDef::Param(join, ti) = f.value_def(f.list(dest.args)[tag]) else { continue };
            if join == h || f.terminator(join) != Some(j) || !dt.is_reachable(join) || !dt.dominates(guard, join) {
                continue;
            }
            for &(t, e) in &incoming[join.index()] {
                if !matches!(f.inst(t), InstData::Brif { .. } | InstData::Jump { .. }) {
                    continue;
                }
                let args = edge(f, t, e as usize).args;
                let zero = f.resolve(f.list(args)[ti as usize]);
                if f.iconst_value(zero) != Some(0) {
                    continue;
                }
                for p in 0..args.len() {
                    let old = f.resolve(f.list(args)[p]);
                    if p == ti as usize || f.value_type(old) != f.value_type(zero) || f.iconst_value(old).is_some() {
                        continue;
                    }
                    // Every use of this join parameter must be a guarded
                    // header input. An extra use, even in the join, rules it out.
                    let payload = f.block_params(join)[p];
                    let mut forwarded = 0;
                    let mut fill = zero;
                    for (k, &a) in f.list(dest.args).iter().enumerate() {
                        if f.resolve(a) != payload {
                            continue;
                        }
                        if budget == 0 {
                            return changed;
                        }
                        budget -= 1;
                        if !guarded(f, dt, h, guard, tag, k) {
                            forwarded = 0;
                            break;
                        }
                        // The header strictly dominates the join, so this
                        // parameter is available at every incoming edge.
                        let candidate = f.block_params(h)[k];
                        if candidate != old {
                            fill = candidate;
                        }
                        forwarded += 1;
                    }
                    if forwarded > 0 && forwarded == counts[payload.index()] {
                        // A value list can be shared by multiple branches.
                        let mut new = f.list(edge(f, t, e as usize).args).to_vec();
                        new[p] = fill;
                        edge_mut(f, t, e as usize).args = f.make_list(&new);
                        counts[old.index()] -= 1;
                        counts[fill.index()] += 1;
                        changed = true;
                    }
                }
            }
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    // The first trip after a refill may keep the payload and consume
    // the pending work. Clearing the tag discards both payload copies.
    const WALK: &str = r#"
func @walk(i64, i64, i64) -> i64 export {
block0(start: i64, pending: i64, input: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  jump block1(start, zero, input, pending, zero)
block1(tag: i64, old: i64, value: i64, work: i64, sum: i64):
  brif work, block2, block3
block2:
  jump block1(tag, zero, value, zero, sum)
block3:
  brif tag, block4, block7
block4:
  added = iadd sum, value
  more = icmp ugt value, one
  brif more, block5, block6(zero, old)
block5:
  next = isub value, one
  jump block6(one, next)
block6(t: i64, payload: i64):
  jump block1(t, payload, payload, one, added)
block7:
  return sum
}
"#;

    fn transform(source: &str, expected: bool) -> (Module, Module, FuncId) {
        let before = parse_module(source).unwrap();
        verify_module(&before).unwrap();
        let id = before.decls.func_by_name("walk").unwrap();
        let mut after = before.clone();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
        let f = after.bodies[id.index()].as_mut().unwrap();
        assert_eq!(run(f, &cx), expected, "{source}");
        if expected {
            crate::dce::dce(f);
        }
        verify_module(&after).unwrap();
        (before, after, id)
    }

    #[test]
    fn discards_stale_copy_on_the_empty_edge() {
        let (before, after, id) = transform(WALK, true);
        let f = after.body(id).unwrap();
        assert_eq!(f.block_params(f.layout[1]).len(), 4);
        for tag in [0, 1, 2, u64::MAX] {
            for pending in [0, 1] {
                for input in 0..=8 {
                    let args = [Val::u64(tag), Val::u64(pending), Val::u64(input)];
                    let orig = run_outcome(&before, id, &args, 1000);
                    assert!(orig.result.is_ok(), "{:?}", orig.result);
                    check_refines(&orig, &run_outcome(&after, id, &args, 1000)).unwrap();
                }
            }
        }
    }

    #[test]
    fn keeps_payload_if_any_copy_is_observable() {
        for (from, to) in [
            ("return sum", "return value"),
            ("return sum", "return old"),
            ("brif work,", "brif value,"),
            ("one, added)", "one, payload)"),
            ("block1(tag, zero, value,", "block1(one, zero, value,"),
            ("block1(tag, zero, value,", "block1(tag, value, zero,"),
            ("block6(zero, old)", "block6(one, old)"),
            ("brif work, block2,", "brif work, block4,"),
            ("brif tag, block4, block7", "brif tag, block4, block4"),
        ] {
            transform(&WALK.replace(from, to), false);
        }
    }
}
