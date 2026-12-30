//! The edge block of an inner loop's exit goes right after the loop.
//!
//! The way out of an inner loop back to a loop around it often carries
//! values: the lowering gives that edge a block of its own, which after
//! register allocation holds the moves and a jump. Such exit blocks are
//! placed after everything else (`plan_emission` of `lower.rs`), as if they
//! left the hot code. When they go back to a loop that still runs, every
//! turn of that loop takes two jumps to get there:
//!
//! ```text
//!     I:  ...                    I:  ...
//!         cmp r8, r12                cmp r8, r12
//!         jne I                      jne I
//!         jmp E              =>  E:  mov rdx, r9
//!         ...                        jmp H
//!     E:  mov rdx, r9                ...
//!         jmp H
//! ```
//!
//! Only the order of the emitted blocks changes: the instructions, the
//! allocator's edits (indexed by instruction) and the block ids stay. The
//! emitter then inverts the branch where it has to and leaves out the jump
//! to the next block. Other branches to `E` still go to `E`.
//!
//! `P`, `E` and `H` qualify when (each checked below):
//! - `P` is a hot block at the bottom of an inner loop, and ends in a
//!   two-way branch to `E` and to a block of that loop;
//! - `E` is an auxiliary block of one or two copies from register to
//!   register and a jump (no reload), and no landing pad, return point of
//!   an `invoke` or jump-table target;
//! - `H` is a hot block of a loop around the one `P` is in;
//! - no block falls into another one today that would stop doing so: `P`
//!   into either of its successors, `E` into `H`, the block before `E` into
//!   `E`;
//! - the hot blocks of the inner loop stay together: a block of that loop
//!   behind `P` is one that only cold blocks go to (where a buffer that has
//!   just grown is read again).
//!
//! `FORGE_X86_NO_EDGE_PLACE=1` turns it off.

use forge_codegen::{Edit, Loc};

use super::{NONE, edge_hoist, elided_copy};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::is_ra_preg;

/// An edge block holds at most this many copies.
const MAX_COPIES: usize = 2;

/// `FORGE_X86_NO_EDGE_PLACE=1`: exit blocks stay at the end.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_EDGE_PLACE").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// The block at `li` is only copies from register to register and a jump: the
/// block (raw id) it jumps to.
fn copies_and_jump(lc: &LowerCtx, edits: &[Edit], li: usize) -> Option<u32> {
    let mb = &lc.mblocks[li];
    let (last, body) = lc.insts[mb.start as usize..mb.end as usize].split_last()?;
    let MInst::Jump { target } = *last else { return None };
    if !body.iter().all(elided_copy) {
        return None;
    }
    let first = edits.partition_point(|e| e.gap < mb.start);
    let copies = &edits[first..first + edits[first..].partition_point(|e| e.gap < mb.end)];
    let reg = |l: Loc| matches!(l, Loc::Reg(p) if is_ra_preg(p));
    ((1..=MAX_COPIES).contains(&copies.len()) && copies.iter().all(|e| reg(e.from) && reg(e.to))).then_some(target)
}

/// Reorders `live`, the blocks in the order they are emitted (by index in
/// `mblocks`, the entry first). `forward` is the branch forwarding,
/// `tails_from` the first id of the blocks `tail_merge` made (or `NONE`).
/// Returns the number of blocks moved.
pub(super) fn place(lc: &LowerCtx, forward: &[u32], edits: &[Edit], tails_from: u32, live: &mut Vec<usize>) -> u32 {
    let main = lc.order_block.len() as u32;
    if live.len() < 4 || lc.loop_parent.is_empty() || lc.num_mblock_ids == main || edits.is_empty() {
        return 0;
    }
    let nb = lc.mblocks.len();
    let n = lc.num_mblock_ids as usize;
    let id = |li: usize| lc.mblocks[li].id;
    let mut index_of = vec![NONE; n];
    let mut next = vec![NONE; nb];
    let mut prev = vec![NONE; nb];
    for &li in live.iter() {
        // (A block listed twice would be emitted twice.)
        if std::mem::replace(&mut index_of[id(li) as usize], li as u32) != NONE {
            return 0;
        }
    }
    for w in live.windows(2) {
        (next[w[0]], prev[w[1]]) = (w[1] as u32, w[0] as u32);
    }
    let block_at = |id: u32| index_of.get(id as usize).copied().filter(|&li| li != NONE).map(|li| li as usize);
    let last = |li: usize| {
        let mb = &lc.mblocks[li];
        (mb.end > mb.start).then(|| lc.insts[mb.end as usize - 1])
    };
    // Blocks entered by something else than a branch. The return point of
    // an `invoke` stays after its call.
    let mut pinned = vec![false; n];
    for &t in &lc.jt_targets {
        pinned[forward[t as usize] as usize] = true;
    }
    for mi in &lc.insts {
        if let MInst::Invoke { normal, pad, .. } = *mi {
            pinned[forward[normal as usize] as usize] = true;
            pinned[forward[pad as usize] as usize] = true;
        }
    }
    let loop_of = |li: usize| lc.loop_of.get(lc.mblocks[li].ir_block as usize).copied().unwrap_or(NONE);
    let parent = |l: u32| lc.loop_parent.get(l as usize).copied().unwrap_or(NONE);
    // `l` is `k` or a loop around it.
    let holds = |l: u32, mut k: u32| {
        while k != NONE && k != l {
            k = parent(k);
        }
        k == l
    };
    let depth = |mut l: u32| {
        let mut d = 0u32;
        while l != NONE {
            (l, d) = (parent(l), d + 1);
        }
        d
    };
    // Where block `li` is or, for an auxiliary block, goes.
    let way = |li: usize| match last(li) {
        Some(MInst::Jump { target }) if id(li) >= main => block_at(forward[target as usize]).unwrap_or(li),
        _ => li,
    };
    let hot = |li: usize| !lc.mblocks[li].cold && !lc.mblocks[li].sunk;
    // Executions of a block, where the profile says.
    let count = |li: usize| lc.pgo_block_counts.get(lc.mblocks[li].ir_block as usize).copied();
    let mut succs = Vec::new();
    // The end of block `li` is known, and it never goes to block `t`.
    let mut never_to = |li: usize, t: u32| {
        last(li).is_some_and(|mi| edge_hoist::succs(&mi, &lc.jt_targets, &mut succs).is_some())
            && !succs.iter().any(|&s| forward[s as usize] == t)
    };
    // A jump to block `t` right before block `then` is a copy of the test in
    // `t` that falls into `then` (`Emitter::entry_test`).
    let copies_test = |t: usize, then: u32| {
        let mb = &lc.mblocks[t];
        then != NONE
            && mb.end - mb.start == 2
            && matches!(last(t), Some(MInst::CondBr { taken, not_taken, .. })
                if [taken, not_taken].iter().any(|&s| forward[s as usize] == id(then as usize)))
    };
    // The blocks a hot block goes to, all of them if one is unknown.
    let mut warm = vec![false; n];
    let mut to = Vec::new();
    for &li in live.iter().filter(|&&li| hot(li)) {
        if last(li).is_some_and(|mi| edge_hoist::succs(&mi, &lc.jt_targets, &mut to).is_some()) {
            to.iter().for_each(|&s| warm[forward[s as usize] as usize] = true);
        } else {
            warm.fill(true);
            break;
        }
    }
    // For each block to move: the block it goes after, and how good that
    // place is (executions, loop depth). The first of equal ones stays.
    let mut place_of: Vec<(usize, usize, (u64, u32))> = Vec::new();
    let mut slot_of = vec![NONE; nb];
    for &p in live.iter() {
        let l = loop_of(p);
        if p == live[0] || l == NONE || parent(l) == NONE || !hot(p) || count(p) == Some(0) {
            continue;
        }
        let Some(MInst::CondBr { taken, not_taken, .. }) = last(p) else { continue };
        let (t, f) = (forward[taken as usize], forward[not_taken as usize]);
        let (Some(ti), Some(fi)) = (block_at(t), block_at(f)) else { continue };
        // The side that stays in the loop, and the edge block on the other.
        let stays = |li: usize| holds(l, loop_of(way(li)));
        let e = match (stays(ti), stays(fi)) {
            (true, false) => fi,
            (false, true) => ti,
            _ => continue,
        };
        let eb = &lc.mblocks[e];
        if eb.id < main || eb.id >= tails_from || eb.shared_tail || pinned[eb.id as usize] || !hot(e) || e == live[0] {
            continue;
        }
        let Some(target) = copies_and_jump(lc, edits, e) else { continue };
        let Some(h) = block_at(forward[target as usize]) else { continue };
        let outer = loop_of(h);
        // Back to a loop around this one that still runs.
        if id(h) >= main || !hot(h) || h == live[0] || outer == NONE || outer == l || !holds(outer, l) || count(h) == Some(0) {
            continue;
        }
        // The emitter takes the first block of a loop it meets for the
        // loop's header: an edge block out of a loop that does not hold `P`
        // stays behind that loop.
        if !holds(loop_of(e), l) && loop_of(e) != NONE {
            continue;
        }
        // Nothing that falls into the next block stops doing so, the hot part
        // of the loop stays in one piece.
        let (after, x, then) = (next[p], prev[e], next[e]);
        if after != NONE {
            let (li, to) = (after as usize, id(after as usize));
            if [t, f].contains(&to) || (warm[to as usize] && holds(l, loop_of(li))) {
                continue;
            }
        }
        if then == h as u32 || copies_test(h, then) || x == NONE || !never_to(x as usize, eb.id) {
            continue;
        }
        if let Some(MInst::Jump { target }) = last(x as usize)
            && block_at(forward[target as usize]).is_none_or(|t| copies_test(t, e as u32))
        {
            continue;
        }
        let good = (count(p).unwrap_or(0), depth(l));
        if slot_of[e] == NONE {
            slot_of[e] = place_of.len() as u32;
            place_of.push((e, p, good));
        } else {
            let best = &mut place_of[slot_of[e] as usize];
            if good > best.2 {
                *best = (e, p, good);
            }
        }
    }
    if place_of.is_empty() {
        return 0;
    }
    // Each block that moves has one new place, and each place (a branch out
    // of a loop has one edge block) one block: one pass over the order.
    let mut after = vec![NONE; nb];
    for &(e, p, _) in &place_of {
        after[p] = e as u32;
    }
    let mut order = Vec::with_capacity(live.len());
    for &li in live.iter() {
        if slot_of[li] != NONE {
            continue;
        }
        order.push(li);
        if after[li] != NONE {
            order.push(after[li] as usize);
        }
    }
    let mut seen = vec![false; nb];
    let once = order.iter().all(|&li| !std::mem::replace(&mut seen[li], true));
    if order.len() != live.len() || order[0] != live[0] || !once {
        debug_assert!(false, "edge blocks lost their place");
        return 0;
    }
    *live = order;
    place_of.len() as u32
}

#[cfg(test)]
mod tests {
    use super::super::{EmitCtx, compute_forwarding};
    use super::*;
    use crate::lower::MBlock;
    use crate::regs::*;
    use forge_codegen::{PReg, Reg, RegClass};

    fn r(p: PReg) -> Reg {
        Reg::preg(p)
    }

    fn cmp(n: PReg, m: PReg) -> MInst {
        MInst::Cmp { sz: Sz::Q, rn: r(n), rm: r(m) }
    }

    fn add(d: PReg, m: PReg) -> MInst {
        MInst::Alu { op: AluOp::Add, sz: Sz::Q, flags: false, rd: r(d), rn: r(d), rm: r(m) }
    }

    fn br(taken: u32, not_taken: u32) -> MInst {
        MInst::CondBr { cc: Cc::E, taken, not_taken }
    }

    fn jump(target: u32) -> MInst {
        MInst::Jump { target }
    }

    const RET: MInst = MInst::Ret { info: 0 };

    /// Main blocks `blocks[..main]`, then auxiliary ones, each with the IR
    /// block it belongs to. `loops`: the innermost loop of each main block
    /// and the parent of each loop. Emitted in the order of `live`.
    struct Case {
        lc: LowerCtx,
        edits: Vec<Edit>,
        live: Vec<usize>,
    }

    impl Case {
        fn new(main: &[&[MInst]], aux: &[(u32, &[MInst])], loop_of: &[u32], loop_parent: &[u32], live: &[usize]) -> Case {
            let mut lc = LowerCtx::default();
            let owners = (0..main.len() as u32).chain(aux.iter().map(|a| a.0));
            let insts = main.iter().copied().chain(aux.iter().map(|a| a.1));
            for (id, (ir_block, insts)) in owners.zip(insts).enumerate() {
                let start = lc.insts.len() as u32;
                lc.insts.extend_from_slice(insts);
                lc.mblocks.push(MBlock { id: id as u32, ir_block, start, end: lc.insts.len() as u32, ..Default::default() });
            }
            lc.num_mblock_ids = lc.mblocks.len() as u32;
            lc.order_block = (0..main.len() as u32).collect();
            lc.emit_seq = live.iter().map(|&li| li as u32).collect();
            lc.loop_of = loop_of.to_vec();
            lc.loop_parent = loop_parent.to_vec();
            Case { lc, edits: Vec::new(), live: live.to_vec() }
        }

        /// `to = from` right before the last instruction of block `li`.
        fn copy(mut self, li: usize, from: PReg, to: PReg) -> Case {
            self.edit(li, Loc::Reg(from), Loc::Reg(to));
            self
        }

        fn edit(&mut self, li: usize, from: Loc, to: Loc) {
            let gap = self.lc.mblocks[li].end - 1;
            let at = self.edits.partition_point(|e| e.gap <= gap);
            self.edits.insert(at, Edit { gap, from, to, class: RegClass::Int });
        }

        /// Places the edge blocks of what the forwarding leaves. The order
        /// of the emitted blocks, if one moved. Nothing else changes.
        fn place(&self) -> Option<Vec<usize>> {
            let mut ec = EmitCtx::default();
            ec.ra_out.edits = self.edits.clone();
            ec.tails_from = NONE;
            compute_forwarding(&self.lc, &mut ec);
            let before: Vec<usize> =
                self.live.iter().copied().filter(|&li| li == 0 || ec.forward[self.lc.mblocks[li].id as usize] == self.lc.mblocks[li].id).collect();
            let mut live = before.clone();
            let moved = place(&self.lc, &ec.forward, &self.edits, NONE, &mut live);
            assert_eq!(live[0], before[0]);
            let sorted = |v: &[usize]| {
                let mut v = v.to_vec();
                v.sort_unstable();
                v
            };
            assert_eq!(sorted(&live), sorted(&before));
            assert_eq!(moved > 0, live != before);
            // Every place is as good once taken: nothing moves again.
            assert_eq!(place(&self.lc, &ec.forward, &self.edits, NONE, &mut live.clone()), 0);
            (moved > 0).then_some(live)
        }
    }

    /// 0: jmp 1
    /// 1 (the outer loop): add; cmp; je 4, 2
    /// 2 (the inner loop): add; cmp; je 5, 2
    /// 3: ret (elsewhere)    4: add; ret
    /// 5 (edge of 2): jmp 1
    fn nest() -> Case {
        Case::new(
            &[
                &[jump(1)],
                &[add(RAX, RDX), cmp(RDI, RSI), br(4, 2)],
                &[add(RCX, RDX), cmp(R8, R12), br(5, 2)],
                &[RET],
                &[add(RAX, RDX), RET],
            ],
            &[(2, &[jump(1)])],
            &[NONE, 0, 1, NONE, NONE],
            &[NONE, 0],
            &[0, 1, 2, 3, 4, 5],
        )
    }

    const E: usize = 5;

    #[test]
    fn the_way_back_to_the_outer_loop_follows_the_inner_one() {
        assert_eq!(nest().copy(E, R9, RDX).place().unwrap(), [0, 1, 2, E, 3, 4]);
        assert_eq!(nest().copy(E, R9, RDX).copy(E, R10, RBX).place().unwrap(), [0, 1, 2, E, 3, 4]);
        // Either arm of the branch may be the loop.
        let mut c = nest().copy(E, R9, RDX);
        let at = c.lc.mblocks[2].end as usize - 1;
        c.lc.insts[at] = br(2, 5);
        assert_eq!(c.place().unwrap(), [0, 1, 2, E, 3, 4]);
    }

    #[test]
    fn the_order_of_the_instructions_and_the_edits_stays() {
        let c = nest().copy(E, R9, RDX);
        let (insts, edits, seq) = (c.lc.insts.clone(), c.edits.clone(), c.lc.emit_seq.clone());
        assert!(c.place().is_some());
        assert_eq!((insts, edits, seq), (c.lc.insts, c.edits, c.lc.emit_seq));
    }

    #[test]
    fn a_coalesced_edge_has_no_block_to_move() {
        // Without moves the forwarding skips the block.
        assert_eq!(nest().place(), None);
    }

    #[test]
    fn one_or_two_copies_between_registers_only() {
        let three = nest().copy(E, R9, RDX).copy(E, R10, RBX).copy(E, RAX, RCX);
        assert_eq!(three.place(), None);
        // A reload alone.
        let mut c = nest();
        c.edit(E, Loc::Stack(0), Loc::Reg(RBX));
        assert_eq!(c.place(), None);
        // Next to a copy.
        for (from, to) in [
            (Loc::Stack(0), Loc::Reg(RBX)),
            (Loc::Reg(R9), Loc::Stack(0)),
            (Loc::Stack(0), Loc::Stack(1)),
            (Loc::Stack(0), Loc::Scratch),
            (Loc::Remat(0), Loc::Reg(RDX)),
            (Loc::Reg(R9), Loc::Scratch),
            (Loc::Scratch, Loc::Reg(RDX)),
            (Loc::Reg(R11), Loc::Reg(RDX)),
        ] {
            let mut c = nest().copy(E, R9, RDX);
            c.edit(E, from, to);
            assert_eq!(c.place(), None, "{from:?} {to:?}");
        }
        // Something else than copies in the block.
        let mut c = nest().copy(E, R9, RDX);
        let at = c.lc.insts.len() as u32;
        c.lc.insts.extend([add(RAX, RDX), jump(1)]);
        (c.lc.mblocks[E].start, c.lc.mblocks[E].end) = (at, at + 2);
        c.edits[0].gap = at + 1;
        assert_eq!(c.place(), None);
    }

    /// [`nest`] with an empty row: 1 goes to 2 or, around it, to 1 through
    /// the same copy (the edge block 6, which the forwarding merges with 5).
    ///
    /// 1: add; cmp; je 4, 3    3: cmp; je 6, 2
    fn rows() -> Case {
        Case::new(
            &[
                &[jump(1)],
                &[add(RAX, RDX), cmp(RDI, RSI), br(4, 3)],
                &[add(RCX, RDX), cmp(R8, R12), br(5, 2)],
                &[cmp(R8, R12), br(6, 2)],
                &[add(RAX, RDX), RET],
            ],
            &[(2, &[jump(1)]), (3, &[jump(1)])],
            &[NONE, 0, 1, 0, NONE],
            &[NONE, 0],
            &[0, 1, 3, 2, 4, 5, 6],
        )
    }

    #[test]
    fn a_copy_two_branches_share_goes_behind_the_loop() {
        let c = rows().copy(5, R9, RDX).copy(6, R9, RDX);
        let order = c.place().unwrap();
        // One of the two is left, whichever the forwarding keeps.
        assert!(order == [0, 1, 3, 2, 5, 4] || order == [0, 1, 3, 2, 6, 4], "{order:?}");
    }

    #[test]
    fn different_copies_to_one_block_stay_apart() {
        // The one of the loop moves, the other one is no way out of a loop.
        let c = rows().copy(5, R9, RDX).copy(6, R10, RDX);
        assert_eq!(c.place().unwrap(), [0, 1, 3, 2, 5, 4, 6]);
    }

    #[test]
    fn a_branch_that_falls_into_a_side_keeps_it() {
        // The loop of two blocks, the test first: it falls into the body.
        let c = |live: &[usize]| {
            Case::new(
                &[
                    &[jump(1)],
                    &[add(RAX, RDX), cmp(RDI, RSI), br(4, 2)],
                    &[add(RCX, RDX), cmp(R8, R12), br(5, 3)],
                    &[add(RCX, RDX), jump(2)],
                    &[add(RAX, RDX), RET],
                ],
                &[(2, &[jump(1)])],
                &[NONE, 0, 1, 1, NONE],
                &[NONE, 0],
                live,
            )
            .copy(E, R9, RDX)
        };
        assert_eq!(c(&[0, 1, 2, 3, 4, E]).place(), None);
        // The test last, behind the body: the block goes between it and 4.
        assert_eq!(c(&[0, 1, 3, 2, 4, E]).place().unwrap(), [0, 1, 3, 2, E, 4]);
        // Already behind the test.
        assert_eq!(c(&[0, 1, 3, 2, E, 4]).place(), None);
    }

    #[test]
    fn only_what_cold_blocks_go_to_is_separated_from_the_loop() {
        // 2 (the inner loop): je 6, 3    3: je 7, 2 (the way back)
        // 4 (behind it): jmp 3           6: call; jmp 4
        let c = || {
            Case::new(
                &[
                    &[jump(1)],
                    &[add(RAX, RDX), cmp(RDI, RSI), br(5, 2)],
                    &[add(RCX, RDX), cmp(RCX, R12), br(6, 3)],
                    &[add(RCX, RDX), cmp(R8, R12), br(7, 2)],
                    &[add(RCX, RDX), jump(3)],
                    &[add(RAX, RDX), RET],
                    &[add(R10, RDX), jump(4)],
                ],
                &[(3, &[jump(1)])],
                &[NONE, 0, 1, 1, 1, NONE, 1],
                &[NONE, 0],
                &[0, 1, 2, 3, 4, 5, 6, 7],
            )
            .copy(7, R9, RDX)
        };
        // 4 is as hot as the rest of the loop.
        assert_eq!(c().place(), None);
        let mut rare = c();
        rare.lc.mblocks[6].cold = true;
        assert_eq!(rare.place().unwrap(), [0, 1, 2, 3, 7, 4, 5, 6]);
        // A hot block goes there too.
        let at = rare.lc.mblocks[1].end as usize - 1;
        rare.lc.insts[at] = br(4, 2);
        assert_eq!(rare.place(), None);
        // As does one whose end is not known.
        let mut unknown = c();
        unknown.lc.mblocks[6].cold = true;
        let at = unknown.lc.mblocks[5].end as usize - 1;
        unknown.lc.insts[at] = add(RAX, RDX);
        assert_eq!(unknown.place(), None);
    }

    #[test]
    fn a_block_that_falls_into_its_target_or_is_fallen_into_stays() {
        // Right before the outer loop.
        let mut c = nest().copy(E, R9, RDX);
        c.live = vec![0, E, 1, 2, 3, 4];
        assert_eq!(c.place(), None);
        // The block before it goes there too (from a loop that is not the
        // one of the branch).
        let c = Case::new(
            &[
                &[jump(1)],
                &[add(RAX, RDX), cmp(RDI, RSI), br(4, 2)],
                &[add(RCX, RDX), cmp(R8, R12), br(5, 2)],
                &[add(RAX, RDX), jump(5)],
                &[add(RAX, RDX), RET],
            ],
            &[(2, &[jump(1)])],
            &[NONE, 0, 1, 0, NONE],
            &[NONE, 0],
            &[0, 1, 2, 4, 3, E],
        );
        assert_eq!(c.copy(E, R9, RDX).place(), None);
    }

    #[test]
    fn a_test_copied_into_the_jump_to_it_stays_next_to_its_way() {
        // 1 is only a test, and the edge block stands before 3, one of its
        // sides: the jump to 1 is a copy of the test that falls into 3.
        let c = |live: &[usize]| {
            Case::new(
                &[&[jump(1)], &[cmp(RDI, RSI), br(3, 2)], &[add(RCX, RDX), cmp(R8, R12), br(5, 2)], &[add(RAX, RDX), RET], &[RET]],
                &[(2, &[jump(1)])],
                &[NONE, 0, 1, NONE, NONE],
                &[NONE, 0],
                live,
            )
            .copy(E, R9, RDX)
        };
        assert_eq!(c(&[0, 1, 2, 4, E, 3]).place(), None);
        assert_eq!(c(&[0, 1, 2, 3, 4, E]).place().unwrap(), [0, 1, 2, E, 3, 4]);
    }

    #[test]
    fn only_hot_blocks_of_a_loop_around() {
        // Any of the three blocks is cold, or out of line.
        for li in [1, 2, E] {
            let mut c = nest().copy(E, R9, RDX);
            c.lc.mblocks[li].cold = true;
            assert_eq!(c.place(), None, "{li}");
            let mut c = nest().copy(E, R9, RDX);
            c.lc.mblocks[li].sunk = true;
            assert_eq!(c.place(), None, "{li}");
        }
        // The profile never saw the block.
        for (count, moves) in [([1, 8, 0, 1, 1], false), ([1, 0, 8, 1, 1], false), ([1, 8, 90, 0, 1], true)] {
            let mut c = nest().copy(E, R9, RDX);
            c.lc.pgo_block_counts = count.to_vec();
            assert_eq!(c.place().is_some(), moves, "{count:?}");
        }
        // Out of the whole nest, to block 4.
        let mut c = nest().copy(E, R9, RDX);
        let at = c.lc.mblocks[E].start as usize;
        c.lc.insts[at] = jump(4);
        assert_eq!(c.place(), None);
        // A loop without one around it, and two loops side by side.
        let mut c = nest().copy(E, R9, RDX);
        (c.lc.loop_of, c.lc.loop_parent) = (vec![NONE, NONE, 0, NONE, NONE], vec![NONE]);
        assert_eq!(c.place(), None);
        let mut c = nest().copy(E, R9, RDX);
        (c.lc.loop_of, c.lc.loop_parent) = (vec![NONE, 0, 1, NONE, NONE], vec![NONE, NONE]);
        assert_eq!(c.place(), None);
    }

    /// Loops 0 > 1 > 2 with the headers 1, 2 and 3, and the edge block of
    /// the innermost one going to `target`.
    fn three_deep(target: u32) -> Case {
        Case::new(
            &[
                &[jump(1)],
                &[add(RAX, RDX), cmp(RDI, RSI), br(4, 2)],
                &[add(RAX, RCX), cmp(RDI, RDX), br(1, 3)],
                &[add(RCX, RDX), cmp(R8, R12), br(5, 3)],
                &[add(RAX, RDX), RET],
            ],
            &[(3, &[jump(target)])],
            &[NONE, 0, 1, 2, NONE],
            &[NONE, 0, 1],
            &[0, 1, 2, 3, 4, E],
        )
        .copy(E, R9, RDX)
    }

    #[test]
    fn nested_loops_go_back_to_any_loop_around() {
        assert_eq!(three_deep(2).place().unwrap(), [0, 1, 2, 3, E, 4]);
        assert_eq!(three_deep(1).place().unwrap(), [0, 1, 2, 3, E, 4]);
    }

    /// Two inner loops, 2 and 3, share the edge block of `owner`; 3 is one
    /// loop deeper (4 goes back to it: je 3, 1).
    fn two_inner(loop_of: &[u32], loop_parent: &[u32]) -> Case {
        Case::new(
            &[
                &[jump(1)],
                &[add(RAX, RDX), cmp(RDI, RSI), br(5, 2)],
                &[add(RCX, RDX), cmp(R8, R12), br(6, 2)],
                &[add(RCX, RDX), cmp(R8, R12), br(6, 3)],
                &[add(RAX, RDX), cmp(RDI, RDX), br(3, 1)],
                &[add(RAX, RDX), RET],
            ],
            &[(1, &[jump(1)])],
            loop_of,
            loop_parent,
            &[0, 1, 2, 4, 3, 5, 6],
        )
        .copy(6, R9, RDX)
    }

    #[test]
    fn the_deepest_loop_or_the_one_that_runs_most_gets_the_copy() {
        let mut c = two_inner(&[NONE, 0, 1, 3, 2, NONE], &[NONE, 0, 0, 2]);
        assert_eq!(c.place().unwrap(), [0, 1, 2, 4, 3, 6, 5]);
        // The profile decides first.
        c.lc.pgo_block_counts = vec![1, 10, 900, 80, 10, 1];
        assert_eq!(c.place().unwrap(), [0, 1, 2, 6, 4, 3, 5]);
        c.lc.pgo_block_counts = vec![1, 10, 80, 900, 10, 1];
        assert_eq!(c.place().unwrap(), [0, 1, 2, 4, 3, 6, 5]);
        // Alike: the first one.
        let c = two_inner(&[NONE, 0, 1, 2, 0, NONE], &[NONE, 0, 0]);
        assert_eq!(c.place().unwrap(), [0, 1, 2, 6, 4, 3, 5]);
        // The block of another inner loop stays behind that loop.
        let mut c = two_inner(&[NONE, 0, 1, 2, 0, NONE], &[NONE, 0, 0]);
        c.lc.mblocks[6].ir_block = 3;
        assert_eq!(c.place().unwrap(), [0, 1, 2, 4, 3, 6, 5]);
    }

    #[test]
    fn an_irreducible_cycle_is_no_loop() {
        // 2 and 3 go to each other and are both entered from 1: the loop
        // analysis knows the outer loop only.
        let c = Case::new(
            &[
                &[jump(1)],
                &[add(RAX, RDX), cmp(RDI, RSI), br(3, 2)],
                &[add(RCX, RDX), jump(3)],
                &[add(RCX, RDX), cmp(R8, R12), br(5, 2)],
                &[add(RAX, RDX), RET],
            ],
            &[(3, &[jump(1)])],
            &[NONE, 0, 0, 0, NONE],
            &[NONE],
            &[0, 1, 2, 3, 4, E],
        );
        assert_eq!(c.copy(E, R9, RDX).place(), None);
    }

    #[test]
    fn switches_and_calls_that_unwind_keep_their_blocks() {
        // A jump table names the edge block.
        let mut c = nest().copy(E, R9, RDX);
        c.lc.jt_targets = vec![4, 5];
        assert_eq!(c.place(), None);
        // ...or other blocks only.
        c.lc.jt_targets = vec![4, 3];
        assert!(c.place().is_some());
        // The inner loop ends in a table or a three-way branch.
        let at = c.lc.mblocks[2].end as usize - 1;
        c.lc.jt_targets = vec![2, 5];
        c.lc.insts[at] = MInst::JumpTable { idx: r(RAX), tmp: r(RCX), start: 0, len: 2 };
        assert_eq!(c.place(), None);
        c.lc.jt_targets.clear();
        c.lc.insts[at] = MInst::CmpBr3 { eq: 5, lt: 2, gt: 2 };
        assert_eq!(c.place(), None);
        // The edge block is where a call returns to, or its landing pad.
        for (normal, pad) in [(5, 4), (4, 5)] {
            let mut c = nest().copy(E, R9, RDX);
            let at = c.lc.mblocks[3].start as usize;
            c.lc.insts[at] = MInst::Invoke { normal, pad, action: 0, noreturn: false };
            assert_eq!(c.place(), None, "{normal} {pad}");
        }
        // A call that unwinds elsewhere changes nothing.
        let mut c = nest().copy(E, R9, RDX);
        let at = c.lc.mblocks[3].start as usize;
        c.lc.insts[at] = MInst::Invoke { normal: 4, pad: 4, action: 0, noreturn: false };
        assert_eq!(c.place().unwrap(), [0, 1, 2, E, 3, 4]);
    }

    #[test]
    fn shared_tails_stay_in_place() {
        let mut c = nest().copy(E, R9, RDX);
        c.lc.mblocks[E].shared_tail = true;
        assert_eq!(c.place(), None);
        let c = nest().copy(E, R9, RDX);
        let forward: Vec<u32> = (0..c.lc.num_mblock_ids).collect();
        assert_eq!(place(&c.lc, &forward, &c.edits, E as u32, &mut c.live.clone()), 0);
        // The block before the edge block falls into it without a branch.
        let mut c = nest().copy(E, R9, RDX);
        let at = c.lc.mblocks[4].start;
        c.lc.mblocks[4].end = at + 1;
        assert_eq!(c.place(), None);
    }
}
