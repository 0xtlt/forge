//! Loops with several entries get one header.
//!
//! ```text
//! a:  brif c, x, y                a:  brif c, x', y
//! y:  ...; jump h                 x': ...; jump h
//! x:  ...; jump h           =>    y:  ...; jump h
//! h:  brif d, x, out              x:  ...; jump h
//!                                 h:  brif d, x, out
//! ```
//! A `goto` into the middle of a loop (or a threaded jump) makes a cycle
//! that no block of it dominates. No pass takes that for a loop: nothing
//! moves out of it, its blocks are laid out apart, and the register
//! allocator does not know that its values are used again and again. What
//! runs from the entries to one block of the cycle is copied for the ways in,
//! and that block becomes the header of an ordinary loop.

use forge_ir::analysis::LoopInfo;
use forge_ir::*;
use rustc_hash::FxHashSet;
use smallvec::SmallVec;

use crate::util::{analyses_dom, analyses_loops, edge, edge_mut, inst_blocks, num_edges};
use crate::{OptLevel, PassCtx};

/// Blocks of a cycle that is looked at.
const MAX_CYCLE: usize = 256;
/// Instructions copied in one function, without the constants.
const MAX_COPIED: usize = 96;
/// Blocks gone over in one function: all of them each time it is analysed
/// again, and those around each cycle that is looked for.
const MAX_VISITED: usize = 1 << 20;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.opt_size != OptSize::None || !matches!(cx.level, OptLevel::O2 | OptLevel::O3) {
        return false;
    }
    let mut left = MAX_COPIED;
    let mut visits = MAX_VISITED;
    let mut changed = false;
    while let Some(p) = find(f, left, &mut visits) {
        left -= p.size;
        let copies = crate::tagsplit::clone_blocks(f, &p.copied);
        for (from, term) in p.ways_in {
            debug_assert!(!p.copied.contains(&from));
            for k in 0..num_edges(f, term) {
                if let Some(&to) = copies.get(&edge(f, term, k).block) {
                    edge_mut(f, term, k).block = to;
                }
            }
        }
        changed = true;
    }
    changed
}

struct Plan {
    /// The blocks from the entries of the cycle to its header to be.
    copied: Vec<Block>,
    size: usize,
    /// The branches into the cycle, with their blocks.
    ways_in: Vec<(Block, Inst)>,
}

/// The first cycle with several entries of which at most `limit` instructions
/// need a copy. Takes the blocks it goes over off `visits`, and gives up when
/// none are left.
fn find(f: &Function, limit: usize, visits: &mut usize) -> Option<Plan> {
    *visits = visits.checked_sub(f.blocks.len())?;
    let ana = analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let back = |b: Block, s: Block| dt.rpo_index[s.index()] <= dt.rpo_index[b.index()] && !dt.dominates(s, b);
    if !dt.rpo.iter().any(|&b| cfg.succs(b).iter().any(|&s| back(b, s))) {
        return None;
    }
    let ana = analyses_loops(f);
    let li = ana.li();
    // The blocks that read each value.
    let homes = inst_blocks(f);
    let mut readers = vec![SmallVec::<[Block; 2]>::new(); f.values.len()];
    for (i, &home) in homes.iter().enumerate() {
        if home.is_valid() {
            f.for_each_arg(Inst::new(i), |v| {
                let r = &mut readers[f.resolve(v).index()];
                if r.last() != Some(&home) {
                    r.push(home);
                }
            });
        }
    }
    let size = |b: Block| {
        1 + f.block_insts(b).iter().filter(|&&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Jump { .. })).count()
    };
    let n = f.blocks.len();
    let mut seen = BitSet::new(n);
    // Clear only the entries touched by a search. Clearing whole-function
    // bitmaps for every small cycle or candidate header can dominate a walk.
    let mut scratch = [BitSet::new(n), BitSet::new(n)];
    // The blocks of the cycles that are too large, with the loop around them:
    // each of these blocks is on the same cycle in that loop.
    let mut large = FxHashSet::default();
    for &b in &dt.rpo {
        for &s in cfg.succs(b) {
            if !back(b, s) || seen.contains(s.index()) {
                continue;
            }
            let around = loop_around(li, b, s);
            if large.contains(&(around, s)) {
                continue;
            }
            let cycle = cycle(cfg, li, around, s, &mut scratch, visits)?;
            if cycle.len() > MAX_CYCLE {
                large.extend(cycle.into_iter().map(|b| (around, b)));
                continue;
            }
            let [inside, reached] = &mut scratch;
            for &b in &cycle {
                inside.insert(b.index());
                seen.insert(b.index());
            }
            let from_outside = |b: &Block| cfg.preds(*b).iter().any(|p| dt.is_reachable(*p) && !inside.contains(p.index()));
            let entries: Vec<Block> = cycle.iter().copied().filter(from_outside).collect();
            let mut best: Option<(Vec<Block>, usize)> = None;
            for &header in &cycle {
                let most = best.as_ref().map_or(limit, |b| b.1 - 1);
                // All that runs from the entries before the header.
                let mut blocks: Vec<Block> = Vec::new();
                let mut total = 0;
                let mut next = 0;
                let add = |b: Block, blocks: &mut Vec<Block>, reached: &mut BitSet| {
                    if b != header && inside.contains(b.index()) && reached.insert(b.index()) {
                        blocks.push(b);
                    }
                };
                for &e in &entries {
                    add(e, &mut blocks, reached);
                }
                while next < blocks.len() && total <= most {
                    total += size(blocks[next]);
                    for &s in cfg.succs(blocks[next]) {
                        add(s, &mut blocks, reached);
                    }
                    next += 1;
                }
                // Values reach the rest of the function as block arguments only.
                let stays = |v: Value| readers[v.index()].iter().all(|b| reached.contains(b.index()));
                let valid = total <= most
                    && blocks.iter().all(|&b| {
                        f.block_params(b).iter().all(|&v| stays(v)) && f.block_insts(b).iter().all(|&i| f.inst_results(i).all(stays))
                    });
                for &b in &blocks {
                    reached.remove(b.index());
                }
                if valid {
                    best = Some((blocks, total));
                }
            }
            let Some((copied, size)) = best else {
                for b in cycle {
                    inside.remove(b.index());
                }
                continue;
            };
            let ways_in = dt
                .rpo
                .iter()
                .filter(|b| !inside.contains(b.index()) && cfg.succs(**b).iter().any(|s| copied.contains(s)))
                .filter_map(|&b| Some((b, f.terminator(b)?)))
                .collect();
            return Some(Plan { copied, size, ways_in });
        }
    }
    None
}

/// The innermost loop around both blocks.
fn loop_around(li: &LoopInfo, b: Block, s: Block) -> Option<u32> {
    let [mut x, mut y] = [b, s].map(|b| li.block_loop[b.index()]);
    let depth = |l: Option<u32>| l.map_or(0, |l| li.loops[l as usize].depth);
    while x != y {
        let deeper = if depth(x) >= depth(y) { &mut x } else { &mut y };
        *deeper = deeper.and_then(|l| li.loops[l as usize].parent);
    }
    x
}

/// The blocks on a cycle through `s` that stays in the loop `around`, without
/// its header; `None` when that goes over more than `visits` blocks.
fn cycle(cfg: &analysis::Cfg, li: &LoopInfo, around: Option<u32>, s: Block, scratch: &mut [BitSet; 2], visits: &mut usize) -> Option<Vec<Block>> {
    let [region, seen] = scratch;
    let outer = around.map(|l| &li.loops[l as usize]);
    if let Some(l) = outer {
        // Many independent cycles may share one large enclosing loop.
        // Charge its scan before building the membership set.
        *visits = visits.checked_sub(l.blocks.len())?;
        for b in l.blocks.iter().filter(|&&b| b != l.header) {
            region.insert(b.index());
        }
    }
    let mut walk = |backward: bool, seen: &mut BitSet| {
        *visits = visits.checked_sub(1)?;
        let mut blocks = vec![s];
        seen.insert(s.index());
        let mut next = 0;
        while next < blocks.len() {
            let b = blocks[next];
            let edges = if backward { cfg.preds(b) } else { cfg.succs(b) };
            for &t in edges {
                if (outer.is_none() || region.contains(t.index())) && seen.insert(t.index()) {
                    *visits = visits.checked_sub(1)?;
                    blocks.push(t);
                }
            }
            next += 1;
        }
        Some(blocks)
    };
    let mut blocks = walk(false, seen)?;
    for b in &blocks {
        seen.remove(b.index());
    }
    let reaches = walk(true, seen)?;
    blocks.retain(|b| seen.contains(b.index()));
    for b in reaches {
        seen.remove(b.index());
    }
    if let Some(l) = outer {
        for b in &l.blocks {
            region.remove(b.index());
        }
    }
    Some(blocks)
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    /// Runs the pass on `f`: the module before and after, whether it changed.
    fn apply(src: &str, level: OptLevel, size: OptSize) -> (Module, Module, bool) {
        let old = parse_module(src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&old).unwrap();
        let mut new = old.clone();
        let decls = old.decls.clone();
        let f = new.bodies.iter_mut().flatten().next().unwrap();
        f.opt_size = size;
        let before = f.to_string();
        let cx = PassCtx { decls: &decls, level, attrs: None };
        let changed = run(f, &cx);
        assert_eq!(changed, f.to_string() != before);
        assert!(!run(f, &cx), "changed on its second run\n{f}");
        verify_module(&new).unwrap_or_else(|e| panic!("{e}\n{new}"));
        (old, new, changed)
    }

    /// Edges that go back to a block that does not dominate them.
    fn side_entries(m: &Module) -> usize {
        let f = m.bodies.iter().flatten().next().unwrap();
        let ana = analyses_dom(f);
        let (cfg, dt) = (&ana.cfg, ana.dt());
        let back = |b: Block, s: Block| dt.rpo_index[s.index()] <= dt.rpo_index[b.index()] && !dt.dominates(s, b);
        dt.rpo.iter().map(|&b| cfg.succs(b).iter().filter(|&&s| back(b, s)).count()).sum()
    }

    fn same(old: &Module, new: &Module) {
        for x in 0..4 {
            for n in 1..12 {
                let args = [Val::i64(x), Val::i64(n)];
                let (a, b) = (Interpreter::new(old).call("f", &args), Interpreter::new(new).call("f", &args));
                assert_eq!(a.unwrap(), b.unwrap(), "{args:?}\n{new}");
            }
        }
    }

    /// A function whose block `k` counts `n` down, adds itself to `s` and goes
    /// to one of `edges[k]`, or out at 0. `x` selects one of `entries`; with
    /// `outer`, the way out enters the cycle again while a second count lasts.
    fn graph(entries: &[usize], edges: &[&[usize]], work: usize, outer: bool) -> String {
        let mut s = String::from("func @f(i64, i64) -> i64 export {\nblock0(x: i64, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  k = iconst.i64 31\n  turns = iconst.i64 3\n  jump block100(n, zero, turns)\n");
        s += "block100(m: i64, t: i64, o: i64):\n  jump block200\n";
        for (i, e) in entries.iter().enumerate() {
            if i + 1 < entries.len() {
                s += &format!("block{}:\n  c{i} = iconst.i64 {i}\n  e{i} = icmp eq x, c{i}\n  brif e{i}, block{}(m, t), block{}\n", 200 + i, e + 1, 201 + i);
            } else {
                s += &format!("block{}:\n  jump block{}(m, t)\n", 200 + i, e + 1);
            }
        }
        for (k, to) in edges.iter().enumerate() {
            let b = k + 1;
            s += &format!("block{b}(n{b}: i64, s{b}: i64):\n  i{b} = iconst.i64 {b}\n  p{b} = imul s{b}, k\n  q{b}_0 = iadd p{b}, i{b}\n");
            for w in 0..work {
                s += &format!("  q{b}_{} = bxor q{b}_{w}, n{b}\n", w + 1);
            }
            s += &format!("  d{b} = isub n{b}, one\n  brif d{b}, block{}, block300(q{b}_{work})\nblock{}:\n", 400 + b, 400 + b);
            match to {
                [a] => s += &format!("  jump block{}(d{b}, q{b}_{work})\n", a + 1),
                [a, z] => {
                    s += &format!("  h{b} = band q{b}_{work}, one\n  brif h{b}, block{}(d{b}, q{b}_{work}), block{}(d{b}, q{b}_{work})\n", a + 1, z + 1);
                }
                _ => unreachable!(),
            }
        }
        s += "block300(r: i64):\n";
        s += if outer { "  l = isub o, one\n  brif l, block100(n, r, l), block301\nblock301:\n  return r\n}\n" } else { "  return r\n}\n" };
        s
    }

    #[test]
    fn a_loop_entered_in_several_places_gets_one_header() {
        let two: &[&[usize]] = &[&[1], &[0]];
        let three: &[&[usize]] = &[&[1], &[2], &[0]];
        let forked: &[&[usize]] = &[&[1, 2], &[3], &[3], &[0]];
        let nested: &[&[usize]] = &[&[1], &[2, 1], &[3, 1], &[0]];
        for (entries, edges) in [(&[0, 1][..], two), (&[0, 2], three), (&[2, 1, 0], three), (&[0, 3], forked), (&[1, 2], forked), (&[0, 2], nested), (&[1, 3], nested)] {
            for outer in [false, true] {
                let src = graph(entries, edges, 1, outer);
                let (old, new, changed) = apply(&src, OptLevel::O2, OptSize::None);
                assert!(side_entries(&old) != 0 && changed, "{src}");
                assert_eq!(side_entries(&new), 0, "{new}");
                same(&old, &new);
            }
        }
    }

    #[test]
    fn a_loop_with_one_entry_stays() {
        for edges in [&[&[1][..], &[0]][..], &[&[1, 0], &[1, 0]]] {
            assert!(!apply(&graph(&[0], edges, 1, true), OptLevel::O3, OptSize::None).2);
        }
    }

    /// The copy is of the shorter way to a header, and only within the budget.
    #[test]
    fn little_is_copied() {
        let size = |m: &Module| m.bodies.iter().flatten().next().unwrap().layout_insts().count();
        let edges: &[&[usize]] = &[&[1], &[2], &[0]];
        // From block 1 round to block 0 is two blocks, the other way one.
        let (old, new, _) = apply(&graph(&[0, 1], edges, 10, false), OptLevel::O2, OptSize::None);
        let one_block = 10 + 7;
        assert!(size(&new) - size(&old) <= one_block, "{new}");
        assert!(!apply(&graph(&[0, 1], edges, MAX_COPIED, false), OptLevel::O2, OptSize::None).2);
    }

    /// A ring of blocks that each go on or 15 blocks back, entered at every
    /// tenth one: no block is on every way to the cycle, and nearly every way
    /// back is another edge into it. With `inner`, one block of the ring is a
    /// loop around a cycle of two blocks with two entries.
    fn ring(blocks: usize, inner: bool) -> String {
        let mut s = String::from(
            "func @f(i64, i64) -> i64 export {\n  ss0 = slot 16 align 8\nblock0(x: i64, n: i64):\n  p = stack_addr ss0\n  one = iconst.i64 1\n  k = iconst.i64 31\n  \
             store n, p\n  store x, p+8\n  jump block100000\n",
        );
        for e in 0..blocks / 10 {
            let next = if (e + 1) * 10 < blocks { 100_001 + e } else { 100_000 };
            s += &format!("block{}:\n  c{e} = iconst.i64 {e}\n  e{e} = icmp eq x, c{e}\n  brif e{e}, block{}, block{next}\n", 100_000 + e, 1 + e * 10);
        }
        // Counts down, changes the sum, and goes out or to one of two blocks.
        let mut block = |b: usize, yes: usize, no: usize| {
            s += &format!(
                "block{b}:\n  n{b} = load.i64 p\n  d{b} = isub n{b}, one\n  store d{b}, p\n  s{b} = load.i64 p+8\n  m{b} = imul s{b}, k\n  i{b} = iconst.i64 {b}\n  \
                 q{b} = iadd m{b}, i{b}\n  store q{b}, p+8\n  brif d{b}, block{}, block300000\nblock{}:\n  h{b} = band q{b}, one\n  brif h{b}, block{yes}, block{no}\n",
                b + 200_000,
                b + 200_000
            );
        };
        for b in 1..=blocks {
            let on = if b == blocks { 1 } else { b + 1 };
            let back = if b > 15 { b - 15 } else { b + blocks - 15 };
            let on = if inner && b == 42 { 50_000 } else { on };
            block(b, on, back);
        }
        if inner {
            block(50_000, 50_001, 50_002);
            block(50_001, 50_002, 50_000);
            block(50_002, 50_001, 43);
        }
        s + "block300000:\n  r = load.i64 p+8\n  return r\n}\n"
    }

    /// What `find` returns with this many visits, and how many it took.
    fn found(m: &Module, visits: usize) -> (Option<Plan>, usize) {
        let mut left = visits;
        let p = find(m.bodies.iter().flatten().next().unwrap(), MAX_COPIED, &mut left);
        (p, visits - left)
    }

    /// A cycle that is too large is gone over once, not for each of the edges
    /// that go back in it, and does not hide the one in a loop inside it.
    #[test]
    fn a_large_cycle_is_visited_once() {
        let (old, new, changed) = apply(&ring(MAX_CYCLE + 44, false), OptLevel::O2, OptSize::None);
        assert!(!changed && side_entries(&old) > 250, "{}", side_entries(&old));
        let blocks = new.bodies.iter().flatten().next().unwrap().blocks.len();
        let (none, visits) = found(&old, MAX_VISITED);
        assert!(none.is_none() && visits <= 3 * blocks, "{visits} visits of {blocks} blocks");

        let (old, new, changed) = apply(&ring(MAX_CYCLE + 44, true), OptLevel::O2, OptSize::None);
        assert!(changed);
        assert_eq!(side_entries(&old), side_entries(&new) + 1);
        same(&old, &new);
    }

    #[test]
    fn enclosing_loop_is_charged_before_each_independent_cycle() {
        // Every pair has two entries, both too expensive to duplicate.
        // The large outer loop must be counted even for a four-block walk.
        let entries: Vec<usize> = (0..32).collect();
        let next: Vec<_> = entries.iter().map(|&i| [i ^ 1]).collect();
        let edges: Vec<&[usize]> = next.iter().map(|edge| edge.as_slice()).collect();
        let src = graph(&entries, &edges, MAX_COPIED, true);
        let m = parse_module(&src).unwrap();
        verify_module(&m).unwrap();
        let f = m.bodies.iter().flatten().next().unwrap();
        let a = analyses_loops(f);
        let outer = a.li().loops.iter().map(|l| l.blocks.len()).max().unwrap();
        let n = f.blocks.len();
        let (none, visits) = found(&m, MAX_VISITED);
        assert!(none.is_none() && visits >= n + 16 * outer, "{visits} for {outer}");
        assert_eq!(found(&m, n + outer - 1).1, n);
        assert_eq!(found(&m, n + outer + 1).1, n + outer + 1);
    }

    #[test]
    fn visits_are_limited() {
        let m = parse_module(&graph(&[0, 1], &[&[1], &[0]], 1, false)).unwrap();
        let (some, visits) = found(&m, MAX_VISITED);
        assert!(some.is_some());
        assert!(found(&m, visits).0.is_some());
        for fewer in [visits - 1, visits / 2, 1, 0] {
            assert!(found(&m, fewer).0.is_none(), "{fewer} of {visits}");
        }
    }

    #[test]
    fn only_for_speed() {
        let src = graph(&[0, 1], &[&[1], &[0]], 1, false);
        for (level, size) in [(OptLevel::O1, OptSize::None), (OptLevel::O2, OptSize::Size), (OptLevel::O3, OptSize::MinSize)] {
            assert!(!apply(&src, level, size).2);
        }
    }

    /// Code past the loop reads a value of a block that would be copied: the
    /// other block is copied, and nothing if that has one as well.
    #[test]
    fn values_read_past_the_loop_keep_their_block() {
        let src = |second: &str| {
            format!(
                "func @f(i64, i64) -> i64 export {{\nblock0(x: i64, n: i64):\n  one = iconst.i64 1\n  zero = iconst.i64 0\n  brif x, block1(n), block2(n)\n\
                 block1(a: i64):\n  b = isub a, one\n  c = imul b, b\n  brif b, block2(b), block4(b)\nblock4(u: i64):\n  brif x, block5, block3(zero)\nblock5:\n  jump block3({second})\n\
                 block2(d: i64):\n  e = isub d, one\n  g = imul e, n\n  brif e, block1(e), block6\nblock6:\n  jump block3(g)\nblock3(r: i64):\n  return r\n}}\n"
            )
        };
        // `g` of block 2 is read in block 6, so block 1 has to go in front.
        let (old, new, changed) = apply(&src("u"), OptLevel::O2, OptSize::None);
        assert!(changed && side_entries(&new) == 0, "{new}");
        same(&old, &new);
        assert_eq!(new.to_string().matches("imul").count(), 3, "{new}");
        let muls_by_n = |m: &Module| m.to_string().matches(", v1\n").count();
        assert_eq!(muls_by_n(&old), muls_by_n(&new), "{new}");
        // With `c` of block 1 in block 5 as well, or its param, neither may.
        for second in ["c", "a"] {
            assert!(!apply(&src(second), OptLevel::O2, OptSize::None).2, "{second}");
        }
    }
}
