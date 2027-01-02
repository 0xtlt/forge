//! Control-flow analyses shared by the optimizer and the code generators:
//! predecessor lists, reverse post-order, dominator tree, natural loops.

use smallvec::SmallVec;

use crate::entity::*;
use crate::function::Function;
use crate::inst::{InstData, SwitchData};

/// Predecessor/successor lists for the blocks in the layout.
///
/// Stored as flat arrays (one allocation per direction instead of one small
/// vector per block): computing a `Cfg` is the most frequent analysis of
/// the optimizer.
#[derive(Clone, Debug, Default)]
pub struct Cfg {
    /// `(start, len)` into `succ_data` per block.
    succ_range: Vec<(u32, u32)>,
    succ_data: Vec<Block>,
    /// `pred_data[pred_start[b]..pred_start[b + 1]]` are the predecessors of `b`.
    pred_start: Vec<u32>,
    pred_data: Vec<Block>,
}

impl Cfg {
    pub fn compute(f: &Function) -> Cfg {
        Self::compute_in(f, Cfg::default())
    }

    /// [`Cfg::compute`] in the vectors of `old` (a graph that is no longer
    /// needed): an analysis cache recomputes one after every change.
    pub fn compute_in(f: &Function, old: Cfg) -> Cfg {
        let n = f.blocks.len();
        let Cfg { mut succ_range, mut succ_data, mut pred_start, mut pred_data } = old;
        succ_range.clear();
        succ_range.resize(n, (0u32, 0u32));
        succ_data.clear();
        succ_data.reserve(f.layout.len() * 2);
        // Counts at `s + 2`, so that after the prefix sum `pred_start[s + 1]`
        // is the fill cursor of `s` and ends up as the start of `s + 1`.
        pred_start.clear();
        pred_start.resize(n + 2, 0u32);
        for &b in &f.layout {
            // The range itself records whether we appended any edges.
            // Repeated exit blocks do not contribute to the fill below.
            if succ_range[b.index()].1 != 0 {
                continue;
            }
            let start = succ_data.len();
            match Destinations::of(f, b) {
                Destinations::None => {}
                Destinations::One(s) => succ_data.push(s),
                Destinations::Two(a, b) => succ_data.extend([a, b]),
                Destinations::Switch(t) if t.cases.len() < LARGE_SWITCH => {
                    for s in switch_targets(t) {
                        if !succ_data[start..].contains(&s) {
                            succ_data.push(s);
                        }
                    }
                }
                Destinations::Switch(t) => {
                    BlockMarks::with(n, |marks| succ_data.extend(switch_targets(t).filter(|&s| marks.insert(s))));
                }
            }
            for &s in &succ_data[start..] {
                pred_start[s.index() + 2] += 1;
            }
            succ_range[b.index()] = (start as u32, (succ_data.len() - start) as u32);
        }
        for i in 1..n + 2 {
            pred_start[i] += pred_start[i - 1];
        }
        pred_data.clear();
        pred_data.resize(succ_data.len(), Block::INVALID);
        // Same order as the successor lists were built in: layout order.
        let mut done = 0usize;
        for &b in &f.layout {
            let (start, len) = succ_range[b.index()];
            // Keep each nonempty range once in layout order. A repeated
            // exit can have a later start, so it must not advance the cursor.
            if len == 0 || (start as usize) < done {
                continue;
            }
            done = start as usize + len as usize;
            for &s in &succ_data[start as usize..done] {
                let at = &mut pred_start[s.index() + 1];
                pred_data[*at as usize] = b;
                *at += 1;
            }
        }
        Cfg { succ_range, succ_data, pred_start, pred_data }
    }
    /// Is this exactly what [`Cfg::compute`] returns for `f` now (the same
    /// successor and predecessor lists for every block)? One walk over the
    /// terminators, without building a new `Cfg`: what an analysis cache asks before
    /// it hands out a `Cfg` computed earlier. Large switches use thread-local
    /// destination-mark scratch, which can grow during this check.
    pub fn is_current(&self, f: &Function) -> bool {
        if self.succ_range.len() != f.blocks.len() {
            return false;
        }
        // The successor lists were appended in layout order: the ranges of
        // the layout blocks must tile `succ_data` in that order again.
        let mut pos = 0usize;
        for &b in &f.layout {
            let (start, len) = self.succ_range[b.index()];
            if start as usize != pos {
                return false;
            }
            let end = pos + len as usize;
            let expected = &self.succ_data[pos..end];
            let same = match Destinations::of(f, b) {
                Destinations::None => expected.is_empty(),
                Destinations::One(s) => expected == [s],
                Destinations::Two(a, b) => expected == [a, b],
                Destinations::Switch(t) if t.cases.len() >= LARGE_SWITCH => BlockMarks::with(f.blocks.len(), |marks| {
                    switch_targets(t).filter(|&s| marks.insert(s)).eq(expected.iter().copied())
                }),
                Destinations::Switch(t) => {
                    let mut matched = 0;
                    for s in switch_targets(t) {
                        if expected.get(matched) == Some(&s) {
                            matched += 1;
                        } else if !expected[..matched].contains(&s) {
                            return false;
                        }
                    }
                    matched == expected.len()
                }
            };
            if !same {
                return false;
            }
            pos = end;
        }
        pos == self.succ_data.len()
    }
    #[inline]
    pub fn preds(&self, b: Block) -> &[Block] {
        &self.pred_data[self.pred_start[b.index()] as usize..self.pred_start[b.index() + 1] as usize]
    }
    #[inline]
    pub fn succs(&self, b: Block) -> &[Block] {
        let (start, len) = self.succ_range[b.index()];
        &self.succ_data[start as usize..(start + len) as usize]
    }
}

/// Common terminators have at most two distinct destinations. Only a
/// switch needs to search earlier destinations to eliminate duplicates.
enum Destinations<'a> {
    None,
    One(Block),
    Two(Block, Block),
    Switch(&'a SwitchData),
}

impl<'a> Destinations<'a> {
    #[inline]
    fn of(f: &'a Function, b: Block) -> Self {
        let Some(&last) = f.block_insts(b).last() else { return Self::None };
        match &f.insts[last.index()] {
            InstData::Jump { dest } => Self::One(dest.block),
            InstData::Brif { then_dest: a, else_dest: b, .. }
            | InstData::Invoke { normal: a, unwind: b, .. } => {
                if a.block == b.block { Self::One(a.block) } else { Self::Two(a.block, b.block) }
            }
            InstData::Switch { table, .. } => Self::Switch(&f.switches[table.index()]),
            _ => Self::None,
        }
    }
}

fn switch_targets(t: &SwitchData) -> impl Iterator<Item = Block> + '_ {
    t.cases.iter().map(|(_, bc)| bc.block).chain(std::iter::once(t.default.block))
}

/// A switch with this many cases is searched for duplicate destinations
/// with [`BlockMarks`] instead of by scanning the earlier ones.
const LARGE_SWITCH: usize = 24;

/// A set of blocks that empties in constant time: a block is in it when
/// its stamp is the current generation.
#[derive(Default)]
struct BlockMarks {
    stamps: Vec<u32>,
    generation: u32,
}

impl BlockMarks {
    /// Calls `g` with an empty set for blocks below `n`, in storage that
    /// the thread keeps.
    fn with<T>(n: usize, g: impl FnOnce(&mut BlockMarks) -> T) -> T {
        thread_local!(static MARKS: std::cell::RefCell<BlockMarks> = std::cell::RefCell::default());
        MARKS.with_borrow_mut(|marks| {
            marks.reset(n);
            g(marks)
        })
    }

    fn reset(&mut self, n: usize) {
        if self.stamps.len() < n {
            self.stamps.resize(n, 0);
        }
        self.generation = self.generation.checked_add(1).unwrap_or_else(|| {
            self.stamps.fill(0);
            1
        });
    }

    /// Was `b` not in the set?
    #[inline]
    fn insert(&mut self, b: Block) -> bool {
        std::mem::replace(&mut self.stamps[b.index()], self.generation) != self.generation
    }
}

/// Per-block lists stored flat; indexing by block index gives the list.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BlockLists {
    start: Vec<u32>,
    data: Vec<Block>,
}

impl std::ops::Index<usize> for BlockLists {
    type Output = [Block];
    #[inline]
    fn index(&self, i: usize) -> &[Block] {
        &self.data[self.start[i] as usize..self.start[i + 1] as usize]
    }
}

/// Reverse post-order of the blocks reachable from the entry.
pub fn reverse_postorder(f: &Function, cfg: &Cfg) -> Vec<Block> {
    reverse_postorder_in(f, cfg, Vec::new())
}

/// [`reverse_postorder`] in the vector `post` (its contents are dropped).
pub fn reverse_postorder_in(f: &Function, cfg: &Cfg, mut post: Vec<Block>) -> Vec<Block> {
    post.clear();
    let Some(entry) = f.entry_block() else { return post };
    let mut visited = BitSet::new(f.blocks.len());
    post.reserve(f.layout.len());
    // Keep the active cursor in registers. Pending cursors fit in a
    // pair of u32s since Cfg already stores successor counts as u32.
    let mut stack: SmallVec<[(Block, u32); 32]> = SmallVec::new();
    let (mut b, mut next) = (entry, 0u32);
    visited.insert(entry.index());
    'visit: loop {
        let successors = cfg.succs(b);
        while let Some(&child) = successors.get(next as usize) {
            next += 1;
            if visited.insert(child.index()) {
                stack.push((b, next));
                (b, next) = (child, 0);
                continue 'visit;
            }
        }
        post.push(b);
        let Some(parent) = stack.pop() else { break };
        (b, next) = parent;
    }
    post.reverse();
    post
}

/// Dominator tree (Cooper, Harvey & Kennedy, "A Simple, Fast Dominance Algorithm").
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DomTree {
    /// Immediate dominator; `INVALID` for the entry and unreachable blocks.
    pub idom: Vec<Block>,
    /// RPO index per block; `u32::MAX` if unreachable.
    pub rpo_index: Vec<u32>,
    pub rpo: Vec<Block>,
    /// Dominator-tree children (`children[b.index()]`, in RPO).
    pub children: BlockLists,
    /// Pre/post DFS numbers on the dominator tree for O(1) `dominates`.
    pre: Vec<u32>,
    post: Vec<u32>,
    // Reachable edges whose target is no later than their source in
    // reverse post-order, grouped by target. Loop discovery only needs
    // to check these edges for dominance.
    retreating: Vec<(u32, u32)>,
}

impl DomTree {
    pub fn compute(f: &Function, cfg: &Cfg) -> DomTree {
        Self::compute_in(f, cfg, DomTree::default())
    }

    /// [`DomTree::compute`] in the vectors of `old` (a tree that is no
    /// longer needed).
    pub fn compute_in(f: &Function, cfg: &Cfg, old: DomTree) -> DomTree {
        Self::compute_with(f, cfg, None, old)
    }

    /// [`DomTree::compute_in`] given `rpo`, the [`reverse_postorder`] of
    /// `f` and `cfg` already at hand: it is copied instead of walked again.
    pub fn compute_in_from_rpo(f: &Function, cfg: &Cfg, rpo: &[Block], old: DomTree) -> DomTree {
        Self::compute_with(f, cfg, Some(rpo), old)
    }

    fn compute_with(f: &Function, cfg: &Cfg, known_rpo: Option<&[Block]>, old: DomTree) -> DomTree {
        let n = f.blocks.len();
        let DomTree { mut idom, mut rpo_index, mut rpo, children: BlockLists { mut start, mut data }, mut pre, mut post, mut retreating } = old;
        retreating.clear();
        let rpo = match known_rpo {
            Some(known) => {
                rpo.clear();
                rpo.extend_from_slice(known);
                rpo
            }
            None => reverse_postorder_in(f, cfg, rpo),
        };
        rpo_index.clear();
        rpo_index.resize(n, u32::MAX);
        for (i, &b) in rpo.iter().enumerate() {
            rpo_index[b.index()] = i as u32;
        }
        idom.clear();
        idom.resize(n, Block::INVALID);
        post.clear();
        post.resize(n, 0u32);
        if rpo.is_empty() {
            pre.clear();
            pre.resize(n, 0);
            start.clear();
            start.resize(n + 1, 0u32);
            data.clear();
            return DomTree { idom, rpo_index, rpo, children: BlockLists { start, data }, pre, post, retreating };
        }
        let entry = rpo[0];
        // The fixpoint runs on RPO numbers (`doms[i]` is the RPO number of
        // the immediate dominator of `rpo[i]`): the walks up the tree then
        // compare the numbers they follow, without a table lookup per step.
        const UNDEF: u32 = u32::MAX;
        // Reuse the DFS-number buffer until the immediate dominators are known.
        pre.clear();
        pre.resize(n, UNDEF);
        let doms = &mut pre[..rpo.len()];
        doms[0] = 0;
        let intersect = |doms: &[u32], mut a: u32, mut b: u32| {
            while a != b {
                while a > b {
                    a = doms[a as usize];
                }
                while b > a {
                    b = doms[b as usize];
                }
            }
            a
        };
        // The first pass has the complete set of incoming edges except
        // for retreating edges. Record those for both the fixed-point
        // check and natural loop discovery, including edges to the entry.
        for &p in cfg.preds(entry) {
            let pn = rpo_index[p.index()];
            if pn != UNDEF {
                retreating.push((0, pn));
            }
        }
        for (i, &b) in rpo.iter().enumerate().skip(1) {
            let preds = cfg.preds(b);
            // The sole predecessor of a reachable non-entry block is
            // reachable, precedes it in RPO and is its final idom.
            if let &[p] = preds {
                doms[i] = rpo_index[p.index()];
                continue;
            }
            let mut parent = UNDEF;
            for &p in preds {
                let pn = rpo_index[p.index()];
                if pn < i as u32 {
                    parent = if parent == UNDEF { pn } else { intersect(doms, parent, pn) };
                } else if pn != UNDEF {
                    retreating.push((i as u32, pn));
                }
            }
            doms[i] = parent;
        }
        // If every omitted edge leaves the candidate parent unchanged,
        // this is already the fixed point. Otherwise propagate the new
        // intersections using the ordinary iterative algorithm.
        let mut changed = retreating.iter().any(|&(i, p)| {
            let parent = doms[i as usize];
            parent != 0 && p != i && intersect(doms, parent, p) != parent
        });
        while changed {
            changed = false;
            for (i, &b) in rpo.iter().enumerate().skip(1) {
                let preds = cfg.preds(b);
                if preds.len() < 2 {
                    continue;
                }
                let mut parent = doms[i];
                for &p in preds {
                    let pn = rpo_index[p.index()];
                    if pn != UNDEF {
                        parent = intersect(doms, parent, pn);
                    }
                }
                if parent != doms[i] {
                    doms[i] = parent;
                    changed = true;
                }
            }
        }
        // A dominator precedes its children in RPO. Count both the children
        // of each parent and the DFS events in its subtrees, bottom up.
        start.clear();
        start.resize(n + 2, 0u32);
        for (i, &b) in rpo.iter().enumerate().skip(1).rev() {
            let parent = rpo[doms[i] as usize];
            idom[b.index()] = parent;
            start[parent.index() + 2] += 1;
            post[parent.index()] += post[b.index()] + 2;
        }
        pre.fill(0);
        for i in 1..n + 2 {
            start[i] += start[i - 1];
        }
        data.clear();
        data.resize(rpo.len() - 1, Block::INVALID);
        // Insert siblings in RPO and assign the same pre/post numbers as a
        // DFS in that order. Once a block has its entry number, post[block]
        // is the next free event for its children, finally its exit number.
        post[entry.index()] = 1;
        for &b in &rpo[1..] {
            let parent = idom[b.index()].index();
            let at = &mut start[parent + 1];
            data[*at as usize] = b;
            *at += 1;

            let enter = post[parent];
            post[parent] += post[b.index()] + 2;
            pre[b.index()] = enter;
            post[b.index()] = enter + 1;
        }
        start.pop();
        let children = BlockLists { start, data };
        DomTree { idom, rpo_index, rpo, children, pre, post, retreating }
    }

    #[inline]
    pub fn is_reachable(&self, b: Block) -> bool {
        self.rpo_index[b.index()] != u32::MAX
    }

    /// A CFG is reducible if every retreating edge in DFS reverse
    /// post-order returns to a block that dominates its source.
    pub fn is_reducible(&self) -> bool {
        self.retreating.iter().all(|&(to, from)| self.dominates(self.rpo[to as usize], self.rpo[from as usize]))
    }

    #[inline]
    pub fn idom(&self, b: Block) -> Option<Block> {
        let d = self.idom[b.index()];
        d.is_valid().then_some(d)
    }

    /// Orders the blocks by a preorder walk of the dominator tree, in which
    /// the blocks one dominates follow it without a gap. The numbers
    /// themselves have gaps. Zero for the entry and unreachable blocks.
    #[inline]
    pub fn preorder(&self, b: Block) -> u32 {
        self.pre[b.index()]
    }

    /// True if `a` dominates `b` (reflexive). Unreachable blocks are
    /// dominated by everything.
    #[inline]
    pub fn dominates(&self, a: Block, b: Block) -> bool {
        if !self.is_reachable(b) {
            return true;
        }
        if !self.is_reachable(a) {
            return false;
        }
        self.pre[a.index()] <= self.pre[b.index()] && self.post[b.index()] <= self.post[a.index()]
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Loop {
    pub header: Block,
    /// Blocks in the loop body (including the header and nested loops).
    pub blocks: Vec<Block>,
    pub parent: Option<u32>,
    pub depth: u32,
}

/// Natural loops discovered from back edges.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LoopInfo {
    pub loops: Vec<Loop>,
    /// Innermost loop containing each block.
    pub block_loop: Vec<Option<u32>>,
}

impl LoopInfo {
    pub fn compute(f: &Function, cfg: &Cfg, dt: &DomTree) -> LoopInfo {
        let n = f.blocks.len();
        let mut loops: Vec<Loop> = Vec::new();
        let mut visited = None;
        let mut work: SmallVec<[Block; 16]> = SmallVec::new();
        // Headers in RPO order -> outer loops discovered before inner ones.
        for edges in dt.retreating.chunk_by(|x, y| x.0 == y.0) {
            let h = dt.rpo[edges[0].0 as usize];
            for &(_, pn) in edges {
                let p = dt.rpo[pn as usize];
                if dt.dominates(h, p) {
                    work.push(p);
                }
            }
            if work.is_empty() {
                continue;
            }
            let in_loop = visited.get_or_insert_with(|| BitSet::new(n));
            in_loop.insert(h.index());
            let mut blocks = Vec::with_capacity(8);
            blocks.push(h);
            while let Some(b) = work.pop() {
                if in_loop.insert(b.index()) {
                    blocks.push(b);
                    for &p in cfg.preds(b) {
                        if dt.is_reachable(p) {
                            work.push(p);
                        }
                    }
                }
            }
            for &b in &blocks {
                in_loop.remove(b.index());
            }
            loops.push(Loop { header: h, blocks, parent: None, depth: 1 });
        }
        // A containing loop dominates the inner header, so it precedes it
        // in RPO. At each header, the smallest enclosing loop is known.
        let mut block_loop: Vec<Option<u32>> = vec![None; n];
        for li in 0..loops.len() {
            let parent = block_loop[loops[li].header.index()];
            loops[li].parent = parent;
            if let Some(p) = parent {
                loops[li].depth = loops[p as usize].depth + 1;
            }
            for &b in &loops[li].blocks {
                let cur = block_loop[b.index()];
                if cur.is_none_or(|c| loops[c as usize].blocks.len() > loops[li].blocks.len()) {
                    block_loop[b.index()] = Some(li as u32);
                }
            }
        }
        LoopInfo { loops, block_loop }
    }

    pub fn loop_depth(&self, b: Block) -> u32 {
        self.block_loop[b.index()].map_or(0, |l| self.loops[l as usize].depth)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BlockCall, InstData, Signature, SwitchData, Type, ValueList};

    #[test]
    fn cache_compares_ordered_distinct_destinations() {
        let mut f = Function::default();
        let entry = f.append_block();
        let a = BlockCall { block: f.append_block(), args: ValueList::EMPTY };
        let b = BlockCall { block: f.append_block(), args: ValueList::EMPTY };
        f.switches.push(SwitchData { cases: vec![(0, a), (1, a), (2, b)], default: a });
        let cond = f.append_block_param(entry, crate::Type::I32);
        let terms = [
            InstData::Return { args: ValueList::EMPTY },
            InstData::Jump { dest: a },
            InstData::Brif { cond, then_dest: a, else_dest: a },
            InstData::Brif { cond, then_dest: b, else_dest: a },
            InstData::Invoke { normal: a, unwind: b, action: crate::ACTION_CLEANUP },
            InstData::Switch { arg: cond, table: SwitchRef(0) },
        ];
        let t = f.make_inst(terms[0], &[]);
        f.append_inst(entry, t);
        for old in terms {
            f.insts[t.index()] = old;
            let cfg = Cfg::compute(&f);
            for new in terms {
                f.insts[t.index()] = new;
                let mut expected = Vec::new();
                f.for_each_dest(t, |bc| {
                    if !expected.contains(&bc.block) {
                        expected.push(bc.block);
                    }
                });
                assert_eq!(cfg.is_current(&f), cfg.succs(entry) == expected, "{old:?} -> {new:?}");
            }
        }
    }

    #[test]
    fn large_switches_keep_the_first_occurrence_of_each_destination() {
        let mut seed = 7u32;
        for cases in (LARGE_SWITCH - 2..LARGE_SWITCH + 3).chain([100, 3000]) {
            for distinct in [1, 2, 5, 40, 2000] {
                let mut f = Function::default();
                let entry = f.append_block();
                let cond = f.append_block_param(entry, crate::Type::I32);
                let blocks: Vec<Block> = (0..distinct).map(|_| f.append_block()).collect();
                let mut dest = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    BlockCall { block: blocks[(seed >> 8) as usize % distinct], args: ValueList::EMPTY }
                };
                let data = SwitchData { cases: (0..cases as u64).map(|k| (k, dest())).collect(), default: dest() };
                let mut expected = Vec::new();
                for b in switch_targets(&data) {
                    if !expected.contains(&b) {
                        expected.push(b);
                    }
                }
                f.switches.push(data);
                let t = f.make_inst(InstData::Switch { arg: cond, table: SwitchRef(0) }, &[]);
                f.append_inst(entry, t);
                let cfg = Cfg::compute(&f);
                assert_eq!(cfg.succs(entry), expected);
                for &b in &blocks {
                    assert_eq!(cfg.preds(b).len(), usize::from(expected.contains(&b)));
                }
                assert!(cfg.is_current(&f));
                // The same destinations in another order, one less, one more.
                let last = f.switches[0].cases.len() - 1;
                f.switches[0].cases.swap(0, last);
                let order: Vec<_> = switch_targets(&f.switches[0]).fold(Vec::new(), |mut v, b| {
                    if !v.contains(&b) { v.push(b); }
                    v
                });
                assert_eq!(cfg.is_current(&f), order == expected);
                f.switches[0].cases.swap(0, last);
                assert!(cfg.is_current(&f));
                let extra = f.append_block();
                f.switches[0].default.block = extra;
                let fewer = Cfg::compute(&f);
                assert_eq!(fewer.succs(entry).last(), Some(&extra));
                assert!(!cfg.is_current(&f));
            }
        }
    }

    #[test]
    fn duplicate_layout_blocks_keep_later_predecessors() {
        // `d` returns (no successors) and is listed twice: the second
        // listing used to overwrite its recorded range with one starting
        // past the successor pool, so the predecessor fill skipped `x` and
        // the dominator tree then indexed an undefined dominator.
        let mut f = Function::default();
        let a = f.append_block();
        let d = f.append_block();
        let x = f.append_block();
        let z = f.append_block();
        let t = f.make_inst(InstData::Jump { dest: BlockCall { block: x, args: ValueList::EMPTY } }, &[]);
        f.append_inst(a, t);
        let t = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(d, t);
        let t = f.make_inst(InstData::Jump { dest: BlockCall { block: z, args: ValueList::EMPTY } }, &[]);
        f.append_inst(x, t);
        let t = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(z, t);
        f.layout = vec![a, d, x, z, d];
        let cfg = Cfg::compute(&f);
        assert_eq!(cfg.preds(x), &[a]);
        assert_eq!(cfg.preds(z), &[x]);
        let dt = DomTree::compute(&f, &cfg);
        assert!(dt.dominates(a, z) && dt.dominates(x, z));
    }

    #[test]
    fn repeated_branches_and_exits_preserve_predecessor_order() {
        let mut f = Function::new("repeated_layout", Signature::default());
        let a = f.append_block();
        let b = f.append_block();
        let c = f.append_block();
        let exit = f.append_block();
        for from in [a, b, c] {
            let t = f.make_inst(InstData::Jump { dest: BlockCall { block: exit, args: ValueList::EMPTY } }, &[]);
            f.append_inst(from, t);
        }
        let ret = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(exit, ret);
        let mut cfg = Cfg::default();
        for order in [vec![a, exit, b, a, exit, c, b], vec![exit, c, b, c, a, exit], vec![c, b, a, exit]] {
            f.layout = order;
            cfg = Cfg::compute_in(&f, cfg);
            let mut expected = Vec::new();
            for &from in &f.layout {
                if from != exit && !expected.contains(&from) {
                    expected.push(from);
                }
            }
            assert_eq!(cfg.preds(exit), expected);
            assert!(cfg.succs(exit).is_empty());
            for &from in &expected {
                assert_eq!(cfg.succs(from), [exit]);
                assert!(cfg.preds(from).is_empty());
            }
        }
        assert!(cfg.is_current(&f));
    }

    #[test]
    fn reverse_postorder_keeps_depth_first_order_past_inline_capacity() {
        let mut f = Function::new("long_ladder", Signature::default());
        let blocks: Vec<_> = (0..256).map(|_| f.append_block()).collect();
        let iconst = f.make_inst(InstData::Iconst { ty: Type::I8, imm: 1 }, &[Type::I8]);
        f.append_inst(blocks[0], iconst);
        let cond = f.first_result(iconst);
        let dest = |block| BlockCall { block, args: ValueList::EMPTY };
        for i in 0..blocks.len() - 1 {
            let term = f.make_inst(InstData::Brif {
                cond,
                then_dest: dest(blocks[i + 1]),
                else_dest: dest(blocks[i / 2]),
            }, &[]);
            f.append_inst(blocks[i], term);
        }
        let ret = f.make_inst(InstData::Return { args: ValueList::EMPTY }, &[]);
        f.append_inst(*blocks.last().unwrap(), ret);
        let cfg = Cfg::compute(&f);
        let rpo = reverse_postorder_in(&f, &cfg, vec![Block::INVALID; blocks.len() * 2]);
        assert_eq!(rpo, blocks);
    }

    #[test]
    fn block_marks_forget_earlier_generations() {
        let mut marks = BlockMarks { generation: u32::MAX - 1, ..Default::default() };
        for n in [3, 3, 8, 2] {
            marks.reset(n);
            for b in 0..n as u32 {
                assert!(marks.insert(Block(b)) && !marks.insert(Block(b)));
            }
        }
        assert_eq!(marks.generation, 3);
    }

    #[test]
    fn loop_nesting_matches_membership() {
        // Include cycles with several entries/latches and unreachable blocks.
        let mut seed = 12345u32;
        let mut nested = false;
        for _ in 0..256 {
            let mut f = Function::default();
            let blocks: [Block; 12] = std::array::from_fn(|_| f.append_block());
            let cond = f.append_block_param(blocks[0], crate::Type::I32);
            for (i, &b) in blocks.iter().enumerate() {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let dest = |k| BlockCall { block: blocks[k], args: ValueList::EMPTY };
                let then_dest = dest(1 + (i.min(10) + (seed as usize >> 30)) % 11);
                let else_dest = dest(1 + (seed as usize >> 16) % 11);
                let term = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
                f.append_inst(b, term);
            }
            let cfg = Cfg::compute(&f);
            let dt = DomTree::compute(&f, &cfg);
            // A tree built on a known block order, in the vectors of another
            // tree, is the one computed from scratch.
            let rpo = reverse_postorder(&f, &cfg);
            assert_eq!(DomTree::compute_in_from_rpo(&f, &cfg, &rpo, dt.clone()), dt);
            let info = LoopInfo::compute(&f, &cfg, &dt);
            // Check the definition directly, including irreducible cycles:
            // a block dominates exactly those blocks that become unreachable
            // when removing it (and blocks that were unreachable already).
            for &cut in &blocks {
                let mut seen = [false; 12];
                let mut stack = vec![blocks[0]];
                while let Some(b) = stack.pop() {
                    if b != cut && !std::mem::replace(&mut seen[b.index()], true) {
                        stack.extend_from_slice(cfg.succs(b));
                    }
                }
                for &b in &blocks {
                    assert_eq!(dt.dominates(cut, b), !seen[b.index()]);
                }
            }
            // Scanning every edge must agree with the recorded candidates
            // both on reducibility and on the ordered set of loop headers.
            assert_eq!(dt.is_reducible(), rpo.iter().all(|&b| {
                cfg.succs(b).iter().all(|&s| dt.rpo_index[s.index()] > dt.rpo_index[b.index()] || dt.dominates(s, b))
            }));
            let headers = rpo.iter().copied().filter(|&b| {
                cfg.preds(b).iter().any(|&p| dt.is_reachable(p) && dt.dominates(b, p))
            });
            assert!(headers.eq(info.loops.iter().map(|l| l.header)));
            for (i, l) in info.loops.iter().enumerate() {
                let parent = info.loops.iter().enumerate()
                    .filter(|(j, outer)| *j != i && outer.blocks.contains(&l.header))
                    .min_by_key(|(_, outer)| outer.blocks.len()).map(|(j, _)| j as u32);
                assert_eq!(l.parent, parent);
                assert_eq!(l.depth, parent.map_or(1, |p| info.loops[p as usize].depth + 1));
                nested |= parent.is_some();
            }
            for &b in &blocks {
                let deepest = info.loops.iter().enumerate().filter(|(_, l)| l.blocks.contains(&b))
                    .min_by_key(|(_, l)| std::cmp::Reverse(l.depth)).map(|(i, _)| i as u32);
                assert_eq!(info.block_loop[b.index()], deepest);
            }
        }
        assert!(nested);
    }

    #[test]
    fn entry_loop_is_cleared_on_tree_reuse() {
        let mut f = Function::default();
        let entry = f.append_block();
        let back = f.make_inst(InstData::Jump { dest: BlockCall { block: entry, args: ValueList::EMPTY } }, &[]);
        f.append_inst(entry, back);
        let cfg = Cfg::compute(&f);
        let dt = DomTree::compute(&f, &cfg);
        let info = LoopInfo::compute(&f, &cfg, &dt);
        assert_eq!(info.loops.len(), 1);
        assert_eq!(info.loops[0].blocks, [entry]);

        f.insts[back.index()] = InstData::Return { args: ValueList::EMPTY };
        let cfg = Cfg::compute(&f);
        let dt = DomTree::compute_in(&f, &cfg, dt);
        assert_eq!(dt, DomTree::compute(&f, &cfg));
        assert!(LoopInfo::compute(&f, &cfg, &dt).loops.is_empty());
    }

    #[test]
    fn dom_intervals_match_ordered_dfs() {
        let m = crate::parse::parse_module(r#"
func @f(i32) -> i32 export {
block0(v0: i32):
  brif v0, block1, block2
block1:
  brif v0, block3, block4
block2:
  jump block4
block3:
  brif v0, block1, block5
block4:
  jump block5
block5:
  return v0
block6:
  jump block4
}
"#).unwrap();
        let (_, f) = m.defined_funcs().next().unwrap();
        let dt = DomTree::compute(f, &Cfg::compute(f));
        fn walk(dt: &DomTree, b: Block, next: &mut u32) {
            assert_eq!(dt.pre[b.index()], *next);
            *next += 1;
            for &c in &dt.children[b.index()] {
                walk(dt, c, next);
            }
            assert_eq!(dt.post[b.index()], *next);
            *next += 1;
        }
        let mut next = 0;
        walk(&dt, dt.rpo[0], &mut next);
        assert_eq!(next as usize, dt.rpo.len() * 2);
    }
}
