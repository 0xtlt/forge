//! Hoist the moves of an edge block into the conditional branch before it.
//!
//! The lowering gives every conditional edge that passes block arguments a
//! block of its own; after register allocation it holds the moves of those
//! arguments and a jump. When the registers those moves write are dead on
//! every other way out of the branching block, the moves can run before the
//! branch, which then goes straight to the jump's target:
//!
//! ```text
//!         cmp x0, x1                 mov x2, x3
//!         b.eq E                     cmp x0, x1
//!         ...                =>      b.eq J
//!     E:  mov x2, x3                 ...
//!         b J
//! ```
//!
//! The branch then saves the `b` and, when `E` has no other predecessor,
//! `E` is gone (it becomes a lone jump that `compute_forwarding` skips).
//!
//! Soundness (each checked below):
//! - the registers written are dead (post-allocation liveness of physical
//!   registers, over every successor: both sides, jump tables, landing
//!   pads) on the branch's other side, and not read by the branch itself;
//! - only register copies of one bank, integer constants and stack
//!   addresses move, which leave the flags and memory alone and need no
//!   scratch register (a copy cycle broken through the scratch register,
//!   spills and reloads stay where they are). A constant only passed on goes
//!   straight into its destinations, as in `const_arg_forward`;
//! - when the moves go before the compare that feeds the branch (to keep
//!   the compare and branch together), that compare (and an ALU operation
//!   fused with it) neither reads nor writes what the moves touch.

use forge_codegen::{Edit, Loc, OperandKind, PReg, RegClass};

use super::{NONE, alu_compare_at, copyable_test, is_compare};
use crate::inst::*;
use crate::lower::LowerCtx;
use crate::regs::*;

/// At most this many moves go into the branching block (they run on both
/// of its sides).
pub(super) const MAX_MOVES: usize = 4;

#[inline]
pub(super) fn bit(p: PReg) -> u64 {
    if p.0 < 64 { 1 << p.0 } else { 0 }
}

/// Registers an instruction reads and writes (calls: also what they
/// clobber). A raw instruction may read registers its operands do not
/// name: it reads them all.
#[inline]
pub(super) fn uses_defs(mi: &MInst, infos: &[CallInfo]) -> (u64, u64) {
    let (mut uses, mut defs) = (0u64, 0u64);
    if matches!(mi, MInst::Raw { .. }) {
        uses = !0;
    }
    mi.visit_operands_ref(infos, |r, k| {
        if k == OperandKind::Use {
            uses |= bit(r.to_preg());
        } else {
            defs |= bit(r.to_preg());
        }
    });
    if let Some(c) = mi.clobbers(infos) {
        defs |= c.0[0];
    }
    (uses, defs)
}

/// Successors (block ids) of a block's last instruction; `None` when it is
/// not a known terminator (then everything counts as live after it).
pub(super) fn succs(mi: &MInst, jt: &[u32], out: &mut Vec<u32>) -> Option<()> {
    out.clear();
    match *mi {
        MInst::Jump { target } => out.push(target),
        MInst::Invoke { normal, pad, .. } => out.extend([normal, pad]),
        MInst::CondBr { taken, not_taken, .. } => out.extend([taken, not_taken]),
        MInst::CmpBr3 { eq, lt, gt } => out.extend([eq, lt, gt]),
        MInst::JumpTable { start, len, .. } => out.extend_from_slice(&jt[start as usize..(start + len) as usize]),
        MInst::Ret { .. } | MInst::TailCall { .. } | MInst::TailCallInd { .. } | MInst::Trap { .. } => {}
        _ => return None,
    }
    Some(())
}

/// Physical registers live into each block (by index in `mblocks`), after
/// allocation: instructions and the allocator's edits.
pub(super) fn live_in(lc: &LowerCtx, edits: &[Edit], index_of: &[u32]) -> Vec<u64> {
    use forge_codegen::cfg::TermSuccs;
    forge_codegen::cfg::compute_live_in(
        lc.mblocks.len(),
        edits,
        index_of,
        false,
        |li| (lc.mblocks[li].start, lc.mblocks[li].end),
        |i| matches!(lc.insts[i as usize], MInst::Invoke { .. }),
        |i| uses_defs(&lc.insts[i as usize], &lc.call_infos),
        bit,
        |li, out| {
            let last = &lc.insts[lc.mblocks[li].end as usize - 1];
            if let MInst::Invoke { normal, pad, .. } = *last {
                TermSuccs::Invoke { normal, pad }
            } else if succs(last, &lc.jt_targets, out).is_some() {
                TermSuccs::Normal
            } else {
                TermSuccs::Unknown
            }
        },
    )
}

/// An edge block whose moves can run elsewhere: its jump's target (raw id),
/// the moves in order, the registers they write and read.
pub(super) struct EdgeMoves {
    pub(super) target: u32,
    pub(super) moves: smallvec::SmallVec<[Edit; MAX_MOVES]>,
    pub(super) writes: u64,
    pub(super) reads: u64,
    /// The first and last edit of the block (`edits[first..last]`).
    pub(super) edits: (usize, usize),
    /// Constants only passed on whose register was left alone: set after
    /// all when the target reads it (see [`EdgeMoves::finish`]).
    left: smallvec::SmallVec<[(PReg, u32); 4]>,
}

impl EdgeMoves {
    pub(super) fn empty() -> EdgeMoves {
        EdgeMoves { target: 0, moves: smallvec::SmallVec::new(), writes: 0, reads: 0, edits: (0, 0), left: smallvec::SmallVec::new() }
    }

    /// Sets the registers of `left` that are live into the target.
    pub(super) fn finish(mut self, live_target: u64) -> Option<EdgeMoves> {
        for (r, v) in std::mem::take(&mut self.left) {
            if live_target & bit(r) != 0 {
                if self.moves.len() == MAX_MOVES {
                    return None;
                }
                self.moves.push(Edit { gap: 0, from: Loc::Remat(v), to: Loc::Reg(r), class: RegClass::Int });
                self.writes |= bit(r);
            }
        }
        Some(self)
    }
}

/// The constants of the function: the definition of each rematerializable
/// vreg, whether it is only a block argument of its block, and the vreg
/// each constant instruction defines.
pub(super) struct Consts<'a> {
    pub(super) remat_def: &'a [u32],
    arg_only: &'a [bool],
    vreg_of: Vec<u32>,
    /// The offset of each stack slot from `sp`: a stack address moves when
    /// it is one or two `add`/`sub` of `sp` (or `fp`), with no scratch
    /// register (`add_imm` needs x16 from 16 MB on).
    slot_off: &'a [u64],
}

impl<'a> Consts<'a> {
    pub(super) fn new(remat_def: &'a [u32], arg_only: &'a [bool], slot_off: &'a [u64]) -> Consts<'a> {
        Consts { remat_def, arg_only, vreg_of: Vec::new(), slot_off }
    }

    /// An integer constant, or a stack address, that moves as is.
    fn movable(&self, mi: Option<&MInst>) -> bool {
        match mi {
            Some(MInst::LoadConst { .. }) => true,
            Some(&MInst::StackAddr { slot, off, .. }) => self
                .slot_off
                .get(slot as usize)
                .and_then(|&s| i64::try_from(s).ok()?.checked_add(off))
                .is_some_and(|o| o.unsigned_abs() < 1 << 24),
            _ => false,
        }
    }

    /// The vreg of what instruction `i` defines, when it moves.
    fn remat_at(&mut self, lc: &LowerCtx, i: u32) -> Option<u32> {
        if self.vreg_of.is_empty() {
            self.vreg_of.resize(lc.insts.len(), NONE);
            for (v, &d) in self.remat_def.iter().enumerate() {
                if let Some(x) = self.vreg_of.get_mut(d as usize) {
                    *x = v as u32;
                }
            }
        }
        let v = *self.vreg_of.get(i as usize)?;
        (v != NONE && self.movable(lc.insts.get(i as usize))).then_some(v)
    }

    fn is_movable(&self, lc: &LowerCtx, v: u32) -> bool {
        self.remat_def.get(v as usize).is_some_and(|&d| d != NONE && self.movable(lc.insts.get(d as usize)))
    }
}

/// Fast pre-check that rejects normal basic blocks ending in `Jump` before
/// touching `edits` or `Consts`: an edge block can only hold moves, constants,
/// stack addresses, and its trailing `Jump`.
#[inline]
pub(super) fn is_candidate_edge_block(lc: &LowerCtx, li: usize) -> bool {
    if li == 0 {
        return false;
    }
    let mb = &lc.mblocks[li];
    if mb.end <= mb.start {
        return false;
    }
    let last = mb.end as usize - 1;
    if !matches!(lc.insts[last], MInst::Jump { .. }) {
        return false;
    }
    for inst in &lc.insts[mb.start as usize..last] {
        if !matches!(
            inst,
            MInst::Mov { .. }
                | MInst::FMov { .. }
                | MInst::VMov { .. }
                | MInst::LoadConst { .. }
                | MInst::StackAddr { .. }
        ) {
            return false;
        }
    }
    true
}

pub(super) fn edge_moves(lc: &LowerCtx, edits: &[Edit], consts: &mut Consts, forward: &[u32], li: usize) -> Option<EdgeMoves> {
    if !is_candidate_edge_block(lc, li) {
        return None;
    }
    let mb = &lc.mblocks[li];
    let MInst::Jump { target } = lc.insts[mb.end as usize - 1] else { return None };
    if forward[target as usize] == mb.id {
        return None;
    }
    let first = edits.partition_point(|e| e.gap < mb.start);
    let last = first + edits[first..].partition_point(|e| e.gap < mb.end);
    let same_bank = |a: PReg, b: PReg| is_ra_preg(a) && is_ra_preg(b) && is_fpr(a) == is_fpr(b);
    let mut em = EdgeMoves { target, moves: smallvec::SmallVec::new(), writes: 0, reads: 0, edits: (first, last), left: smallvec::SmallVec::new() };
    // Registers holding a constant that is only passed on (see
    // `const_arg_forward`): its readers materialize it themselves, and the
    // register itself is left alone. (register, vreg)
    let mut pending: smallvec::SmallVec<[(PReg, u32); 4]> = smallvec::SmallVec::new();
    let push = |em: &mut EdgeMoves, pending: &mut smallvec::SmallVec<[(PReg, u32); 4]>, consts: &Consts, mut e: Edit| -> Option<()> {
        if let Loc::Reg(a) = e.from
            && let Some(&(_, v)) = pending.iter().find(|p| p.0 == a)
        {
            e.from = Loc::Remat(v);
            e.class = RegClass::Int;
        }
        match (e.from, e.to) {
            (Loc::Reg(a), Loc::Reg(b)) if same_bank(a, b) => em.reads |= bit(a),
            // An integer constant (`movz`/`movn`/`orr`, or a literal load)
            // or a stack address.
            (Loc::Remat(v), Loc::Reg(b)) if is_ra_preg(b) && !is_fpr(b) && consts.is_movable(lc, v) => {}
            // Spills, reloads, the scratch register of a copy cycle.
            _ => return None,
        }
        if let Loc::Reg(b) = e.to {
            em.writes |= bit(b);
            pending.retain(|p| p.0 != b);
        }
        (em.moves.len() < MAX_MOVES).then(|| em.moves.push(e))
    };
    let mut k = first;
    for i in mb.start..mb.end {
        while k < last && edits[k].gap == i {
            push(&mut em, &mut pending, consts, edits[k])?;
            k += 1;
        }
        let (rd, rn, class) = match lc.insts[i as usize] {
            MInst::Mov { rd, rm } => (rd, rm, RegClass::Int),
            MInst::FMov { rd, rn } => (rd, rn, RegClass::Float),
            MInst::VMov { rd, rn } => (rd, rn, RegClass::Vector),
            MInst::LoadConst { rd, .. } | MInst::StackAddr { rd, .. } => {
                let v = consts.remat_at(lc, i)?;
                let r = rd.to_preg();
                if consts.arg_only.get(v as usize).copied().unwrap_or(false) {
                    pending.retain(|p| p.0 != r);
                    pending.push((r, v));
                } else {
                    push(&mut em, &mut pending, consts, Edit { gap: 0, from: Loc::Remat(v), to: Loc::Reg(r), class: RegClass::Int })?;
                }
                continue;
            }
            MInst::Jump { .. } if i + 1 == mb.end => break,
            _ => return None,
        };
        if rd != rn {
            push(&mut em, &mut pending, consts, Edit { gap: 0, from: Loc::Reg(rn.to_preg()), to: Loc::Reg(rd.to_preg()), class })?;
        }
    }
    em.left = pending;
    (!em.moves.is_empty() || !em.left.is_empty()).then_some(em)
}

/// Blocks that `hoist` left with no predecessor forward to their jump's
/// target, so that they are not emitted.
pub(super) fn drop_blocks(forward: &mut [u32], dropped: &[(u32, u32)]) {
    for &(e, target) in dropped {
        let to = forward[target as usize];
        for f in forward.iter_mut() {
            if *f == e {
                *f = to;
            }
        }
    }
}

/// A hoist decided: the branching block, which side of its branch, the gap
/// the moves go in.
struct Site {
    p: usize,
    taken: bool,
    gap: u32,
}

/// Moves the moves of edge blocks into the conditional branches before
/// them (see the module comment). `forward` is the branch forwarding of
/// `compute_forwarding`. Edge blocks no branch goes to any more are added
/// to `dropped` with their jump's target (see [`drop_blocks`]). Returns the
/// number of branches redirected.
#[cfg(test)]
pub(super) fn hoist(
    lc: &mut LowerCtx,
    forward: &[u32],
    edits: &mut Vec<Edit>,
    remat_def: &[u32],
    arg_only: &[bool],
    slot_off: &[u64],
    dropped: &mut Vec<(u32, u32)>,
) -> u32 {
    let mut live_cache = None;
    hoist_with_live(lc, forward, edits, remat_def, arg_only, slot_off, dropped, &mut live_cache)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn hoist_with_live(
    lc: &mut LowerCtx,
    forward: &[u32],
    edits: &mut Vec<Edit>,
    remat_def: &[u32],
    arg_only: &[bool],
    slot_off: &[u64],
    dropped: &mut Vec<(u32, u32)>,
    live_cache: &mut Option<Vec<u64>>,
) -> u32 {
    let nb = lc.mblocks.len();
    if nb < 2 {
        return 0;
    }
    let n = lc.num_mblock_ids as usize;
    let mut index_of = vec![NONE; n];
    for (li, mb) in lc.mblocks.iter().enumerate() {
        index_of[mb.id as usize] = li as u32;
    }
    let mut consts = Consts::new(remat_def, arg_only, slot_off);
    let emitted = |li: usize| forward[lc.mblocks[li].id as usize] == lc.mblocks[li].id;
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // Candidate edges: (P, taken side?, E) with E's moves stored compactly in `moves_pool`.
    const NO_MOVES: u32 = NONE - 1;
    let mut cands: Vec<(usize, bool, usize)> = Vec::new();
    let mut moves_idx: Vec<u32> = Vec::new();
    let mut moves_pool: Vec<Option<EdgeMoves>> = Vec::new();
    for p in 0..nb {
        let mb = &lc.mblocks[p];
        if !emitted(p) || mb.end <= mb.start {
            continue;
        }
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[mb.end as usize - 1] else { continue };
        let p_cold = cold(p);
        for (side, t, other) in [(true, taken, not_taken), (false, not_taken, taken)] {
            let e = index_of.get(forward[t as usize] as usize).copied().unwrap_or(NONE);
            if e == NONE || e as usize == p {
                continue;
            }
            let e = e as usize;
            if (!p_cold && cold(e)) || forward[other as usize] == lc.mblocks[e].id {
                continue;
            }
            if moves_idx.get(e).copied().unwrap_or(NONE) == NO_MOVES {
                continue;
            }
            let slot = if moves_idx.is_empty() {
                if !is_candidate_edge_block(lc, e) {
                    continue;
                }
                moves_idx.resize(nb, NONE);
                NONE
            } else {
                moves_idx[e]
            };
            let idx = if slot == NONE {
                if !is_candidate_edge_block(lc, e) {
                    moves_idx[e] = NO_MOVES;
                    continue;
                }
                match edge_moves(lc, edits, &mut consts, forward, e) {
                    Some(em) => {
                        let k = moves_pool.len() as u32;
                        moves_pool.push(Some(em));
                        moves_idx[e] = k;
                        k
                    }
                    None => {
                        moves_idx[e] = NO_MOVES;
                        continue;
                    }
                }
            } else {
                slot
            };
            if idx != NO_MOVES {
                cands.push((p, side, e));
            }
        }
    }
    if cands.is_empty() {
        return 0;
    }
    // References to each block from the emitted ones (after forwarding):
    // branches, jump tables, landing pads. And the blocks a jump goes to
    // (a test there may be copied into it: see `copied_test`).
    let mut refs = vec![0u32; n];
    let mut jumped_to = vec![false; n];
    let mut tmp = Vec::new();
    for li in 0..nb {
        let mb = &lc.mblocks[li];
        if !emitted(li) || mb.end <= mb.start {
            continue;
        }
        let last = lc.insts[mb.end as usize - 1];
        if let MInst::Jump { target } = last {
            jumped_to[forward[target as usize] as usize] = true;
        }
        if succs(&last, &lc.jt_targets, &mut tmp).is_some() {
            for &t in &tmp {
                refs[forward[t as usize] as usize] += 1;
            }
        }
    }
    let live = live_cache.get_or_insert_with(|| live_in(lc, edits, &index_of));
    for m in moves_pool.iter_mut() {
        if let Some(em) = m {
            let t = index_of.get(forward[em.target as usize] as usize).copied().unwrap_or(NONE);
            let live_t = if t == NONE { !0 } else { live[t as usize] };
            *m = std::mem::replace(em, EdgeMoves::empty()).finish(live_t);
        }
    }
    // The IR block of each machine block (auxiliary blocks belong to the
    // main block before them), for loops.
    let mut owner = vec![NONE; nb];
    let mut at = NONE;
    for (li, mb) in lc.mblocks.iter().enumerate() {
        if let Some(b) = lc.order.get(mb.id as usize) {
            at = b.index() as u32;
        }
        owner[li] = at;
    }
    let loop_of = |li: usize| lc.loop_of.get(owner[li] as usize).copied().unwrap_or(NONE);
    let inside = |li: usize, l: u32| {
        let mut k = loop_of(li);
        while k != NONE && k != l {
            k = lc.loop_parent[k as usize];
        }
        k == l
    };
    let cold = |li: usize| lc.cold_ids.get(lc.mblocks[li].id as usize).copied().unwrap_or(false);
    // Qualifying sites, by edge block.
    let mut sites: Vec<(usize, Site)> = Vec::new();
    let mut busy = vec![false; nb];
    for &(p, side, e) in &cands {
        if busy[p] {
            continue;
        }
        let Some(m) = moves_pool[moves_idx[e] as usize].as_ref() else { continue };
        let mb = &lc.mblocks[p];
        let last = mb.end - 1;
        let MInst::CondBr { taken, not_taken, .. } = lc.insts[last as usize] else { unreachable!() };
        let other = if side { not_taken } else { taken };
        let s = forward[other as usize];
        let j = forward[m.target as usize];
        let (Some(&si), Some(&ji)) = (index_of.get(s as usize), index_of.get(j as usize)) else { continue };
        let (si, ji) = (si as usize, ji as usize);
        if s == lc.mblocks[e].id || s == j || j == mb.id {
            continue;
        }
        // A test that a jump may copy keeps no moves (see `copyable_test`).
        if jumped_to[mb.id as usize] && copyable_test(lc, forward, edits, &index_of, mb.id, &[]).is_some() {
            continue;
        }
        // Moves of a cold edge stay off a hot path, and the moves on the
        // way out of a loop off its back edge.
        if cold(e) && !cold(p) {
            continue;
        }
        let l = loop_of(p);
        if l != NONE && inside(si, l) && !inside(ji, l) {
            continue;
        }
        // 1. What the moves write is dead on the other side.
        if m.writes & live[si] != 0 {
            continue;
        }
        // 2. ...and not read by the branch.
        let (br_uses, _) = uses_defs(&lc.insts[last as usize], &lc.call_infos);
        if m.writes & br_uses != 0 {
            continue;
        }
        // Where the moves go: before the compare that sets the branch's
        // flags (and the operation fused with it), when it is right before
        // the branch and leaves what they touch alone; else right before
        // the branch (they leave the flags alone).
        let gap_free = |g: u32| edits.get(edits.partition_point(|e| e.gap < g)).is_none_or(|e| e.gap != g);
        let apart = |i: u32| {
            let (u, d) = uses_defs(&lc.insts[i as usize], &lc.call_infos);
            m.writes & (u | d) == 0 && m.reads & d == 0
        };
        let mut gap = last;
        if last > mb.start && gap_free(last) && is_compare(&lc.insts[last as usize - 1]) && apart(last - 1) {
            let c = last - 1;
            gap = c;
            if c > mb.start {
                let a = c - 1;
                let from = edits.partition_point(|e| e.gap <= a);
                if alu_compare_at(lc, &edits[from..], a, mb.end).is_some_and(|(at, _, _)| at == c) {
                    gap = if gap_free(c) && apart(a) { a } else { last };
                }
            }
        }
        busy[p] = true;
        sites.push((e, Site { p, taken: side, gap }));
    }
    if sites.is_empty() {
        return 0;
    }
    sites.sort_by_key(|s| (s.0, s.1.p));
    // Per edge block: all its references go (it is dropped), or one does.
    let mut keep: Vec<(usize, &Site)> = Vec::new();
    let mut drop_e: Vec<usize> = Vec::new();
    let mut i = 0;
    while i < sites.len() {
        let e = sites[i].0;
        let mut j = i;
        while j < sites.len() && sites[j].0 == e {
            j += 1;
        }
        let k = (j - i) as u32;
        let nm = moves_pool[moves_idx[e] as usize].as_ref().unwrap().moves.len() as u32;
        let all = refs[lc.mblocks[e].id as usize] == k;
        // Code size: `k` copies of the moves against the block (moves and
        // its jump); a single move may be copied for one branch (one taken
        // branch less) while the block stays for the others.
        if all && k * nm <= nm + 1 {
            keep.extend(sites[i..j].iter().map(|s| (e, &s.1)));
            drop_e.push(e);
        } else if nm == 1 {
            keep.push((e, &sites[i].1));
        }
        i = j;
    }
    if keep.is_empty() {
        return 0;
    }
    // Insertions, by gap.
    let mut ins: Vec<Edit> = Vec::new();
    for &(e, s) in &keep {
        let m = moves_pool[moves_idx[e] as usize].as_ref().unwrap();
        ins.extend(m.moves.iter().map(|&mv| Edit { gap: s.gap, ..mv }));
    }
    // (One site per branching block, so one run of moves per gap.)
    let mut order: Vec<usize> = (0..keep.len()).collect();
    order.sort_by_key(|&k| keep[k].1.gap);
    let mut sorted_ins: Vec<Edit> = Vec::with_capacity(ins.len());
    let mut starts = Vec::with_capacity(keep.len() + 1);
    let mut acc = 0;
    for &(e, _) in &keep {
        starts.push(acc);
        acc += moves_pool[moves_idx[e] as usize].as_ref().unwrap().moves.len();
    }
    for &k in &order {
        let len = moves_pool[moves_idx[keep[k].0] as usize].as_ref().unwrap().moves.len();
        sorted_ins.extend_from_slice(&ins[starts[k]..starts[k] + len]);
    }
    // Edits of dropped blocks go.
    let mut gone: Vec<(usize, usize)> = drop_e.iter().map(|&e| moves_pool[moves_idx[e] as usize].as_ref().unwrap().edits).collect();
    gone.sort_unstable();
    let old = std::mem::take(edits);
    edits.reserve(old.len() + sorted_ins.len());
    let (mut a, mut b, mut g) = (0usize, 0usize, 0usize);
    while a < old.len() || b < sorted_ins.len() {
        while g < gone.len() && gone[g].1 <= a {
            g += 1;
        }
        if g < gone.len() && gone[g].0 <= a && a < gone[g].1 {
            a = gone[g].1;
            continue;
        }
        // Existing edits of a gap run before the hoisted ones.
        if a < old.len() && (b == sorted_ins.len() || old[a].gap <= sorted_ins[b].gap) {
            edits.push(old[a]);
            a += 1;
        } else {
            edits.push(sorted_ins[b]);
            b += 1;
        }
    }
    // Branches go to the jump's target.
    for &(e, s) in &keep {
        let target = moves_pool[moves_idx[e] as usize].as_ref().unwrap().target;
        let last = lc.mblocks[s.p].end as usize - 1;
        if let MInst::CondBr { taken, not_taken, .. } = &mut lc.insts[last] {
            *(if s.taken { taken } else { not_taken }) = target;
        }
    }
    // The blocks left behind go where their jump goes (their instructions
    // stay: a constant's definition is what its moves rematerialize).
    for &e in &drop_e {
        dropped.push((lc.mblocks[e].id, moves_pool[moves_idx[e] as usize].as_ref().unwrap().target));
    }
    keep.len() as u32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lower::MBlock;
    use forge_codegen::PRegSet;

    const RET: MInst = MInst::Ret { info: 0 };
    fn mov(d: u8, s: u8) -> MInst { MInst::Mov { rd: xr(d), rm: xr(s) } }
    fn add(d: u8, n: u8, m: u8) -> MInst { MInst::AluRRR { op: AluOp::Add, sz: Size::X, rd: xr(d), rn: xr(n), rm: xr(m) } }
    fn cmp(n: u8, m: u8) -> MInst { MInst::AluRRR { op: AluOp::Subs, sz: Size::X, rd: zr(), rn: xr(n), rm: xr(m) } }
    fn br(t: u32, nt: u32) -> MInst { MInst::CondBr { kind: CondBrKind::Cond(Cond::Eq), taken: t, not_taken: nt } }
    fn jump(target: u32) -> MInst { MInst::Jump { target } }
    fn edit(gap: u32, from: u8, to: u8) -> Edit { Edit { gap, from: Loc::Reg(x(from)), to: Loc::Reg(x(to)), class: RegClass::Int } }

    fn build(blocks: &[&[MInst]]) -> LowerCtx {
        let mut lc = LowerCtx::default();
        for (id, insts) in blocks.iter().enumerate() {
            let start = lc.insts.len() as u32;
            lc.insts.extend_from_slice(insts);
            lc.mblocks.push(MBlock { id: id as u32, start, end: lc.insts.len() as u32, ..Default::default() });
        }
        lc.num_mblock_ids = blocks.len() as u32;
        lc.emit_seq = (0..blocks.len() as u32).collect();
        lc.call_infos.extend([
            CallInfo { uses: PRegSet::EMPTY.with(x(0)), ..Default::default() },
            CallInfo { clobbers: caller_saved(false), ..Default::default() },
        ]);
        lc
    }

    fn run_dropped(lc: &mut LowerCtx, edits: &mut Vec<Edit>) -> (u32, Vec<(u32, u32)>) {
        let fw: Vec<u32> = (0..lc.num_mblock_ids).collect();
        let mut dropped = Vec::new();
        (hoist(lc, &fw, edits, &[], &[], &[], &mut dropped), dropped)
    }
    fn run(lc: &mut LowerCtx, edits: &mut Vec<Edit>) -> u32 { run_dropped(lc, edits).0 }
    fn diamond(s: &[MInst], e: &[MInst]) -> LowerCtx { build(&[&[cmp(0, 1), br(3, 1)], s, &[add(0, 0, 2), RET], e]) }

    #[test]
    fn dead_moves_edits_and_liveness_guards() {
        let mut lc = diamond(&[add(0, 0, 1), RET], &[mov(2, 3), jump(2)]);
        let mut edits = Vec::new();
        assert_eq!((run_dropped(&mut lc, &mut edits), lc.insts[1], edits), ((1, vec![(3, 2)]), br(2, 1), vec![edit(0, 3, 2)]));
        let mut fw: Vec<u32> = (0..4).collect();
        drop_blocks(&mut fw, &[(3, 2)]);
        assert_eq!(fw, [0, 1, 2, 2]);

        let mut lc = diamond(&[add(0, 0, 1), RET], &[jump(2)]);
        let mut edits = vec![edit(6, 3, 2), edit(6, 5, 4)];
        assert_eq!((run(&mut lc, &mut edits), edits), (1, vec![edit(0, 3, 2), edit(0, 5, 4)]));

        // Live on other side (direct, through jump, taken/not-taken), tested by cbz/tbz, raw, copy cycle/reload.
        for mut lc in [
            diamond(&[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]),
            build(&[&[cmp(0, 1), br(3, 1)], &[jump(4)], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)], &[add(0, 2, 2), RET]]),
            build(&[&[cmp(0, 1), br(1, 3)], &[add(0, 0, 2), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]),
            build(&[&[MInst::CondBr { kind: CondBrKind::Zero(xr(2), Size::X), taken: 3, not_taken: 1 }], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]),
            build(&[&[MInst::CondBr { kind: CondBrKind::TestBit(xr(2), 3, false), taken: 3, not_taken: 1 }], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]),
            build(&[&[MInst::CondBr { kind: CondBrKind::NotZero(xr(1), Size::X), taken: 3, not_taken: 1 }], &[MInst::Raw { enc: 0x9100_0440, regs: [xr(0); 4], shifts: [0; 4], n: 0, ndef: 0, tied: 0 }, RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]),
        ] {
            let before = lc.insts.clone();
            assert_eq!((run(&mut lc, &mut Vec::new()), lc.insts), (0, before));
        }

        // Different register tested by cbz -> gap 0; cmp reading dst -> gap 1.
        let mut edits = Vec::new();
        assert_eq!((run(&mut build(&[&[MInst::CondBr { kind: CondBrKind::Zero(xr(4), Size::X), taken: 3, not_taken: 1 }], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]), &mut edits), edits), (1, vec![edit(0, 3, 2)]));
        let mut edits = Vec::new();
        assert_eq!((run(&mut build(&[&[cmp(2, 1), br(3, 1)], &[add(0, 0, 1), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(2)]]), &mut edits), edits), (1, vec![edit(1, 3, 2)]));

        let mut cycle = vec![Edit { gap: 6, from: Loc::Reg(x(2)), to: Loc::Scratch, class: RegClass::Int }, edit(6, 3, 2), Edit { gap: 6, from: Loc::Scratch, to: Loc::Reg(x(3)), class: RegClass::Int }];
        let before = cycle.clone();
        assert_eq!((run(&mut diamond(&[add(0, 0, 1), RET], &[jump(2)]), &mut cycle), cycle), (0, before));
        assert_eq!(run(&mut diamond(&[add(0, 0, 1), RET], &[jump(2)]), &mut vec![Edit { gap: 6, from: Loc::Stack(0), to: Loc::Reg(x(2)), class: RegClass::Int }]), 0);
    }

    #[test]
    fn landing_pads_two_branches_remat_stack_addr_and_liveness() {
        let (call, inv) = (MInst::CallInd { rn: xr(9), info: 1 }, MInst::Invoke { normal: 5, pad: 4, catch: false, noreturn: false });
        for (b5, ed) in [(&[RET][..], vec![]), (&[add(0, 0, 19), RET][..], vec![edit(3, 20, 19)])] {
            let pad_blks: [&[MInst]; 6] = [&[cmp(0, 1), br(3, 1)], &[call, inv], &[add(0, 0, 19), RET], &[mov(19, 3), jump(2)], &[add(0, 19, 19), RET], b5];
            let mut lc = build(&pad_blks);
            assert_eq!(run(&mut lc, &mut ed.clone()), 0);
            let mut lc = build(&pad_blks);
            lc.insts[8] = add(0, 0, 0);
            assert_eq!(run(&mut lc, &mut ed.clone()), 1);
            if !ed.is_empty() {
                let live = live_in(&build(&pad_blks), &ed, &(0..6).collect::<Vec<_>>());
                assert!(live[1] & (1 << 19) != 0 && live[1] & (1 << 20) != 0);
            }
        }

        let two: [&[MInst]; 6] = [&[cmp(0, 1), br(4, 5)], &[cmp(0, 3), br(4, 2)], &[add(0, 0, 2), RET], &[add(0, 0, 2), RET], &[mov(2, 3), jump(3)], &[add(0, 0, 1), RET]];
        let (mut lc, mut edits) = (build(&two), Vec::new());
        assert_eq!((run_dropped(&mut lc, &mut edits), lc.insts[1], lc.insts[3], edits), ((1, vec![]), br(3, 5), br(4, 2), vec![edit(0, 3, 2)]));
        let (mut lc, mut edits) = (build(&two), Vec::new());
        lc.insts[4] = add(0, 0, 1);
        assert_eq!((run_dropped(&mut lc, &mut edits), edits), ((2, vec![(4, 3)]), vec![edit(0, 3, 2), edit(2, 3, 2)]));

        let fw: Vec<u32> = (0..4).collect();
        let k = MInst::LoadConst { sz: Size::X, rd: xr(9), value: 5 };
        let (mut lc, mut edits, mut dropped) = (diamond(&[add(0, 0, 9), RET], &[k, jump(2)]), vec![edit(7, 9, 2)], Vec::new());
        assert_eq!((hoist(&mut lc, &fw, &mut edits, &[6], &[true], &[], &mut dropped), dropped, lc.insts[6]), (1, vec![(3, 2)], k));
        assert_eq!(edits, [Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(x(2)), class: RegClass::Int }]);
        assert_eq!(hoist(&mut diamond(&[add(0, 0, 9), RET], &[k, jump(2)]), &fw, &mut vec![edit(7, 9, 2)], &[6], &[false], &[], &mut Vec::new()), 0);
        for only_arg in [false, true] {
            let mut edits = Vec::new();
            assert_eq!(hoist(&mut diamond(&[add(0, 0, 1), RET], &[MInst::LoadConst { sz: Size::X, rd: xr(2), value: 5 }, jump(2)]), &fw, &mut edits, &[6], &[only_arg], &[], &mut Vec::new()), 1);
            assert_eq!(edits, [Edit { gap: 0, from: Loc::Remat(0), to: Loc::Reg(x(2)), class: RegClass::Int }]);
        }
        for (off, slot_off, want) in [(8, 0, 1), ((1 << 24) - 1, 0, 1), (1 << 24, 0, 0), (-(1 << 24), 0, 0), (8, 1 << 24, 0)] {
            let mut lc = diamond(&[add(0, 0, 1), RET], &[MInst::StackAddr { rd: xr(2), slot: 0, off }, jump(2)]);
            assert_eq!(hoist(&mut lc, &fw, &mut Vec::new(), &[6], &[false], &[slot_off], &mut Vec::new()), want, "{off} {slot_off}");
        }

        let lc = build(&[&[jump(1)], &[add(0, 0, 5), br(2, 3)], &[jump(1)], &[RET]]);
        let live = live_in(&lc, &[edit(3, 2, 5)], &[0, 1, 2, 3]);
        let has = |li: usize, r: u8| live[li] & (1 << r) != 0;
        assert!(has(2, 2) && !has(2, 5) && has(1, 2) && has(1, 5) && has(0, 2) && has(3, 0) && !has(3, 2));
    }
}
