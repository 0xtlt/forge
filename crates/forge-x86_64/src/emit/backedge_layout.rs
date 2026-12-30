//! Place loop back-edge split blocks immediately before
//! their loop header so the back-edge falls straight through into the header
//! with zero unconditional `jmp`.
//!
//! ```text
//!     pre: ...                     pre: ...
//!     H:   <body>                       jmp H
//!          cmp i, N                E:   <back-edge phi moves>
//!          jae exit       =>       H:   <body>
//!     E:   <back-edge moves>            cmp i, N
//!          jmp H                        jb E
//!     exit: ...                    exit: ...
//! ```
//!
//! When `edge_hoist` cannot hoist a loop's back-edge parallel moves (e.g.,
//! `> MAX_MOVES`, register rotation cycles using `R11`, or moves overwriting
//! exit-live registers as in `sha2::sha512::compress512`), placing the
//! auxiliary edge block `E` immediately before `H` eliminates one unconditional
//! `jmp` per continuing iteration while treating `E` as an opaque state
//! transformer (zero register-allocation or live-range changes).
//!
//! `E` may have several predecessors (a loop whose paths share one latch, as
//! the scan loops of `strings` do) when all of them are blocks of the loop:
//! every path through `E` then loses the `jmp`, except one that fell into
//! `E`, which costs what it did.
//!
//! Formally verified in `wave23_backedge_layout_and_scale_iv.lean` §1 (T1–T9)
//! and, for several predecessors, `wave35_backedge_multi_pred.lean`
//! (`shared_latch_move_sound`, `path_cost_le`; `needs_all_in_loop` is the
//! counterexample without the all-in-loop guard).
//!
//! `FORGE_X86_NO_BACKEDGE_LAYOUT=1` disables this pass.

use super::{LowerCtx, MInst, NONE, elided_copy, is_terminator_inst};
use crate::regs::is_ra_preg;
use forge_codegen::{Edit, Loc};

/// `FORGE_X86_NO_BACKEDGE_LAYOUT=1`: keep back-edge split blocks in place.
pub(super) fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_BACKEDGE_LAYOUT").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// How a block reaches a successor, as far as [`place`] tells them apart.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PredKind {
    Jump,
    /// A `CondBr` with two different targets.
    CondBr,
    /// A fallthrough, or a terminator the proofs do not model.
    Other,
}

/// The predecessors of a block, summed up.
#[derive(Clone, Copy, Default)]
struct Preds {
    count: u32,
    /// The innermost loop of the first one.
    in_loop: Option<u32>,
    /// One is in another loop than the first, or is a [`PredKind::Other`].
    mixed: bool,
    cond_br: bool,
}

impl Preds {
    fn note(&mut self, in_loop: u32, kind: PredKind) {
        self.mixed |= kind == PredKind::Other || *self.in_loop.get_or_insert(in_loop) != in_loop;
        self.cond_br |= kind == PredKind::CondBr;
        self.count += 1;
    }

    /// One or more predecessors, all of them blocks of loop `l` that end in a
    /// jump or a conditional branch, and more than a lone jump.
    fn all_in_loop(&self, l: u32) -> bool {
        !self.mixed && self.in_loop == Some(l) && (self.cond_br || self.count > 1)
    }
}

/// Restore a copy that jump forwarding merged into a shared latch. Reuse
/// its original label and allocator gaps, so no instruction indices change.
/// Other entries keep targeting the old copy (Wave 36, explicit_edge_copy).
/// When the ASCII path already has distinct moves after allocation, use
/// its own explicit edge without disturbing the other latches.
pub(super) fn place_with_copies(lc: &mut LowerCtx, forward: &mut [u32], tails_from: u32, edits: &[Edit]) -> u32 {
    let moved = place(lc, forward, tails_from);
    if lc.fast || lc.skip_fetch_padding || lc.opt_size || lc.pgo_entry_count.is_some()
        || lc.loop_header.is_empty() || lc.emit_seq.len() < 4 || edits.is_empty()
    { return moved; }
    let main = lc.order_block.len() as u32;
    // Most functions have no merged auxiliary copies. Skip all extra
    // predecessor indexing and loop walks there.
    if !forward.iter().enumerate().skip(main as usize).any(|(i, &to)| to >= main && to != i as u32) {
        return moved;
    }
    let block = |li: u32| &lc.mblocks[li as usize];
    let owner = |li| lc.loop_of.get(block(li).ir_block as usize).copied().unwrap_or(NONE);
    let last = |li| {
        let mb = block(li);
        (mb.start < mb.end).then(|| lc.insts[mb.end as usize - 1])
    };
    let copies = |li| {
        let mb = block(li);
        if mb.id < main || mb.id >= tails_from || mb.cold || mb.sunk || mb.shared_tail
            || !matches!(last(li), Some(MInst::Jump { .. }))
            || !lc.insts[mb.start as usize..mb.end as usize - 1].iter().all(elided_copy)
        { return None; }
        let i = edits.partition_point(|e| e.gap < mb.start);
        let n = edits[i..].partition_point(|e| e.gap < mb.end);
        let moves = &edits[i..i+n];
        let reg = |l| matches!(l, Loc::Reg(p) if is_ra_preg(p));
        ((1..=2).contains(&n) && moves.iter().all(|e| reg(e.from) && reg(e.to))).then_some(moves)
    };
    // Only unmerge an auxiliary label with exactly one explicit user.
    // Include landing pads, jump-table targets and non-emitted blocks.
    let mut refs = vec![0u32; forward.len()];
    let mut succs = Vec::new();
    for mi in &lc.insts {
        if is_terminator_inst(*mi) {
            if super::edge_hoist::succs(mi, &lc.jt_targets, &mut succs).is_none() { return moved; }
            for &id in &succs { refs[id as usize] += 1; }
        }
    }
    let mut by_id = vec![NONE; forward.len()];
    for &li in &lc.emit_seq { by_id[block(li).id as usize] = li; }
    let mut restored = 0;
    for (l, &ir) in lc.loop_header.iter().enumerate() {
        if lc.loop_parent.contains(&(l as u32)) { continue; }
        let Some(h) = lc.emit_seq.iter().position(|&li| {
            let b = block(li);
            b.id < main && lc.order_block[b.id as usize] == ir && b.ir_block == ir
                && !b.cold && !b.sunk && forward[b.id as usize] == b.id
        }) else { continue };
        let header = block(lc.emit_seq[h]).id;
        let before = lc.emit_seq[..h].iter().rev().copied().find(|&li| li == 0 || forward[block(li).id as usize] == block(li).id);
        let Some(prev) = before else { continue };
        if !last(prev).is_some_and(is_terminator_inst) || owner(prev) == l as u32 { continue; }
        let mut choice = None;
        for &li in &lc.emit_seq[h..] {
            let b = block(li);
            if owner(li) != l as u32 || b.cold || b.sunk || forward[b.id as usize] != b.id { continue; }
            let Some(MInst::CondBr { taken, not_taken, .. }) = last(li) else { continue };
            if forward[taken as usize] == forward[not_taken as usize] { continue; }
            for id in [taken, not_taken] {
                let kept = forward[id as usize];
                if refs[id as usize] != 1 || lc.jt_targets.contains(&id) { continue; }
                let (a, b) = (by_id[id as usize], by_id[kept as usize]);
                if a == NONE || b == NONE || owner(a) != l as u32 || owner(b) != l as u32 { continue; }
                let to_header = |li| matches!(last(li), Some(MInst::Jump { target }) if forward[target as usize] == header);
                if !to_header(a) || !to_header(b) { continue; }
                let (Some(x), Some(y)) = (copies(a), copies(b)) else { continue };
                if id == kept {
                    // A live copy must have no other forwarded entrants.
                    // Moving it cannot sever an implicit fallthrough.
                    if forward.iter().filter(|&&target| target == id).nth(1).is_some() { continue; }
                    let pos = lc.emit_seq.iter().position(|&li| li == a).unwrap();
                    let before = lc.emit_seq[..pos].iter().rev().copied()
                        .find(|&li| li == 0 || forward[block(li).id as usize] == block(li).id);
                    if !before.and_then(last).is_some_and(is_terminator_inst) { continue; }
                }
                if x.len() == y.len() && x.iter().zip(y).all(|(u, v)| (u.from, u.to, u.class) == (v.from, v.to, v.class)) {
                    choice = Some((a, id));
                    break;
                }
            }
            if choice.is_some() { break; }
        }
        if let Some((a, id)) = choice {
            let pos = lc.emit_seq.iter().position(|&li| li == a).unwrap();
            if pos <= h { continue; }
            lc.emit_seq.remove(pos);
            lc.emit_seq.insert(h, a);
            forward[id as usize] = id;
            restored += 1;
        }
    }
    moved + restored
}

/// Relocates qualifying innermost-loop back-edge auxiliary split blocks `E`
/// immediately before their loop header `H` in `lc.emit_seq`.
///
/// Must run after `tail_merge` and `call_sink` and before `ec.live_blocks` /
/// `shrink_wrap::plan`. Returns the number of relocated edge blocks.
pub(super) fn place(lc: &mut LowerCtx, forward: &[u32], tails_from: u32) -> u32 {
    if lc.fast
        || lc.skip_fetch_padding
        || lc.loop_of.is_empty()
        || lc.loop_header.is_empty()
        || lc.emit_seq.len() < 3
        || lc.pgo_entry_count.is_some()
    {
        return 0;
    }

    let main_blocks = lc.order_block.len() as u32;
    let num_ids = lc.num_mblock_ids as usize;
    let num_loops = lc.loop_header.len();

    let emitted = |li: u32| li == 0 || forward[lc.mblocks[li as usize].id as usize] == lc.mblocks[li as usize].id;
    let (mut live, skipped): (Vec<u32>, Vec<u32>) = lc.emit_seq.iter().copied().partition(|&li| emitted(li));
    if live.len() < 3 {
        return 0;
    }

    // Track fixed blocks (landing pads and jump-table targets) that must not be relocated.
    let mut fixed = vec![false; num_ids];
    for mi in &lc.insts {
        if let MInst::Invoke { pad, .. } = *mi {
            let p = forward[pad as usize] as usize;
            if p < num_ids {
                fixed[p] = true;
            }
        }
    }
    for &t in &lc.jt_targets {
        let f = forward[t as usize] as usize;
        if f < num_ids {
            fixed[f] = true;
        }
    }

    // Identify inner loops (loops that have no child loop).
    let mut has_child = vec![false; num_loops];
    for &p in &lc.loop_parent {
        if p != NONE && (p as usize) < num_loops {
            has_child[p as usize] = true;
        }
    }

    // Check whether a live block is terminatorless (falls through implicitly,
    // e.g. a `tail_merge` host block falling into its shared suffix).
    let is_terminatorless = |li: u32| -> bool {
        let mb = &lc.mblocks[li as usize];
        mb.end <= mb.start || !is_terminator_inst(lc.insts[mb.end as usize - 1])
    };

    // The predecessors of each forwarded block ID (explicit forwarded branches
    // and implicit fallthroughs).
    let mut preds = vec![Preds::default(); num_ids];
    for (pos, &li) in live.iter().enumerate() {
        let mb = &lc.mblocks[li as usize];
        let in_loop = lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE);
        let mut note = |target: u32, kind: PredKind| {
            if let Some(p) = preds.get_mut(forward[target as usize] as usize) {
                p.note(in_loop, kind);
            }
        };
        if is_terminatorless(li) {
            if let Some(&next) = live.get(pos + 1) {
                note(lc.mblocks[next as usize].id, PredKind::Other);
            }
            continue;
        }
        let last = lc.insts[mb.end as usize - 1];
        match last {
            MInst::Jump { target } => note(target, PredKind::Jump),
            MInst::Invoke { normal, pad, .. } => {
                note(normal, PredKind::Other);
                note(pad, PredKind::Other);
            }
            MInst::CondBr { taken, not_taken, .. } => {
                if forward[taken as usize] == forward[not_taken as usize] {
                    note(taken, PredKind::Other);
                } else {
                    note(taken, PredKind::CondBr);
                    note(not_taken, PredKind::CondBr);
                }
            }
            MInst::CmpBr3 { eq, lt, gt } => {
                for t in [eq, lt, gt] {
                    note(t, PredKind::Other);
                }
            }
            MInst::JumpTable { start, len, .. } => {
                for &t in &lc.jt_targets[start as usize..(start + len) as usize] {
                    note(t, PredKind::Other);
                }
            }
            MInst::Ret { .. }
            | MInst::TailCall { .. }
            | MInst::TailCallInd { .. }
            | MInst::TailCallIndMem { .. }
            | MInst::Trap { .. } => {}
            _ => return 0,
        }
    }

    // Record pre-move implicit fallthrough successors so we can assert
    // exact preservation after reordering (Lean T5–T6).
    #[cfg(debug_assertions)]
    let orig_implicit: Vec<(u32, Option<u32>)> = live
        .iter()
        .enumerate()
        .filter(|&(_, &li)| is_terminatorless(li))
        .map(|(pos, &li)| (li, live.get(pos + 1).copied()))
        .collect();

    // Map each loop header IR block to its emitted main machine block id.
    let mut moved = 0u32;
    for l in 0..num_loops {
        if has_child[l] {
            continue;
        }
        let hdr_ir = lc.loop_header[l];
        let Some(h_pos) = live.iter().position(|&li| {
            let mb = &lc.mblocks[li as usize];
            mb.id < main_blocks && lc.order_block.get(mb.id as usize) == Some(&hdr_ir)
        }) else {
            continue;
        };
        if h_pos == 0 {
            continue;
        }
        let h_li = live[h_pos];
        let h_mb = &lc.mblocks[h_li as usize];
        if h_mb.cold || h_mb.sunk || h_mb.ir_block == NONE {
            continue;
        }
        let h_id = h_mb.id;

        // Find all genuine auxiliary back-edge split blocks jumping to `H`
        // from inside loop `l`. Require a single latch candidate.
        let mut cand: Option<usize> = None;
        let mut multi = false;
        for (e_pos, &e_li) in live.iter().enumerate() {
            if e_pos == 0 || e_pos == h_pos {
                continue;
            }
            let e_mb = &lc.mblocks[e_li as usize];
            let e_id = e_mb.id;
            // Must jump to H.
            if e_mb.end <= e_mb.start {
                continue;
            }
            let (last_inst, body) = lc.insts[e_mb.start as usize..e_mb.end as usize].split_last().unwrap();
            let MInst::Jump { target } = *last_inst else { continue };
            if forward[target as usize] != h_id {
                continue;
            }
            // Must be directly inside loop `l`.
            if e_mb.ir_block == NONE || lc.loop_of.get(e_mb.ir_block as usize).copied().unwrap_or(NONE) != l as u32 {
                continue;
            }
            // Reject multi-latch loops if any other in-loop block also jumps to H.
            if cand.is_some() {
                multi = true;
                break;
            }
            // Must sit strictly after H (otherwise it already precedes or falls into H),
            // be a genuine auxiliary edge block (not main, not tail_merge suffix),
            // non-cold, non-sunk, not fixed, purely edge copies + Jump.
            if e_pos <= h_pos
                || e_id < main_blocks
                || e_id >= tails_from
                || e_mb.shared_tail
                || e_mb.cold
                || e_mb.sunk
                || fixed[e_id as usize]
                || !body.iter().all(elided_copy)
            {
                multi = true;
                break;
            }
            // Every predecessor is a block of loop `l` that branches here
            // (`AllPredsInLoop`; a lone `jmp E` would only trade places with
            // `jmp H`: `lone_jump_pred_saves_nothing`).
            if !preds[e_id as usize].all_in_loop(l as u32) {
                multi = true;
                break;
            }
            cand = Some(e_pos);
        }
        if multi {
            continue;
        }
        let Some(e_pos) = cand else { continue };
        // Also reject if any other in-loop block directly branches to H via CondBr
        // or falls through into H (keeps strictly single-latch loops).
        let other_in_loop_backedge = live.iter().enumerate().any(|(pos, &li)| {
            if pos == e_pos {
                return false;
            }
            let mb = &lc.mblocks[li as usize];
            if mb.ir_block == NONE || lc.loop_of.get(mb.ir_block as usize).copied().unwrap_or(NONE) != l as u32 {
                return false;
            }
            if is_terminatorless(li) {
                return pos + 1 == h_pos;
            }
            match lc.insts[mb.end as usize - 1] {
                MInst::Jump { target } => forward[target as usize] == h_id,
                MInst::CondBr { taken, not_taken, .. } => {
                    forward[taken as usize] == h_id || forward[not_taken as usize] == h_id
                }
                MInst::Invoke { normal, pad, .. } => forward[normal as usize] == h_id || forward[pad as usize] == h_id,
                MInst::CmpBr3 { eq, lt, gt } => {
                    forward[eq as usize] == h_id || forward[lt as usize] == h_id || forward[gt as usize] == h_id
                }
                MInst::JumpTable { start, len, .. } => lc.jt_targets[start as usize..(start + len) as usize]
                    .iter()
                    .any(|&tgt| forward[tgt as usize] == h_id),
                _ => false,
            }
        });
        if other_in_loop_backedge {
            continue;
        }
        // Mandatory implicit-fallthrough preservation guards (Lean T5–T6):
        // never break adjacency of a terminatorless (`tail_merge`) block at
        // `h_pos - 1` or `e_pos - 1`.
        if is_terminatorless(live[h_pos - 1]) || is_terminatorless(live[e_pos - 1]) {
            continue;
        }
        // Perform `moveBefore(live, h_pos, e_pos)`: remove E at `e_pos` and insert at `h_pos`.
        let e_li = live.remove(e_pos);
        live.insert(h_pos, e_li);
        moved += 1;
    }

    if moved == 0 {
        return 0;
    }

    #[cfg(debug_assertions)]
    {
        for (tli, orig_next) in orig_implicit {
            let pos = live.iter().position(|&x| x == tli).expect("terminatorless block preserved");
            assert_eq!(live.get(pos + 1).copied(), orig_next, "implicit fallthrough must be preserved");
        }
    }

    let mut seq = Vec::with_capacity(lc.emit_seq.len());
    seq.extend_from_slice(&live);
    seq.extend_from_slice(&skipped);
    debug_assert_eq!(seq.len(), lc.emit_seq.len());
    debug_assert_eq!(seq[0], lc.emit_seq[0]);
    lc.emit_seq = seq;
    moved
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inst::Cc;
    use crate::lower::MBlock;
    use crate::regs::RAX;
    use forge_codegen::Reg;

    fn mk_block(id: u32, start: u32, end: u32, ir_block: u32) -> MBlock {
        MBlock {
            id,
            start,
            end,
            params: Default::default(),
            args: Default::default(),
            cold: false,
            sunk: false,
            shared_tail: false,
            ir_block,
        }
    }

    #[test]
    fn wave23_places_backedge_split_block_before_loop_header() {
        // Layout: B0 (preheader) -> B1 (header, loop 0) -> B3 (aux backedge -> B1) -> B2 (exit)
        // IR blocks: 0 (pre, no loop), 1 (header/latch, loop 0), 2 (exit, no loop).
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },                         // B0: 0..1
            MInst::CondBr { cc: Cc::B, taken: 3, not_taken: 2 }, // B1: 1..2
            MInst::Ret { info: 0 },                            // B2: 2..3
            MInst::Jump { target: 1 },                         // B3 (aux): 3..4
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 1),
        ];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2]; // ids 0..3 are main, id 3 is aux
        lc.loop_of = vec![NONE, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 3, 2];
        let forward = vec![0, 1, 2, 3];

        let moved = place(&mut lc, &forward, NONE);
        assert_eq!(moved, 1);
        assert_eq!(lc.emit_seq, vec![0, 3, 1, 2]);
    }

    #[test]
    fn wave23_refuses_breaking_terminatorless_tail_merge_fallthrough() {
        // B0 is terminatorless (tail_merge host falling straight into B1)!
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RAX) }, // B0: terminatorless!
            MInst::CondBr { cc: Cc::B, taken: 3, not_taken: 2 }, // B1: header
            MInst::Ret { info: 0 },                            // B2: exit
            MInst::Jump { target: 1 },                         // B3: aux backedge
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 1),
        ];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2];
        lc.loop_of = vec![NONE, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 3, 2];
        let forward = vec![0, 1, 2, 3];

        let moved = place(&mut lc, &forward, NONE);
        assert_eq!(moved, 0);
        assert_eq!(lc.emit_seq, vec![0, 1, 3, 2]);
    }

    #[test]
    fn wave23_refuses_shared_tail_and_nested_loop_header() {
        // Case A: E.id >= tails_from (shared tail block) must not move.
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },
            MInst::CondBr { cc: Cc::B, taken: 3, not_taken: 2 },
            MInst::Ret { info: 0 },
            MInst::Jump { target: 1 },
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 1),
        ];
        lc.num_mblock_ids = 4;
        lc.order_block = vec![0, 1, 2];
        lc.loop_of = vec![NONE, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 3, 2];
        let forward = vec![0, 1, 2, 3];

        assert_eq!(place(&mut lc, &forward, 3), 0);

        // Case B: loop 0 has a child loop 1 -> outer loop 0 must not move.
        lc.loop_parent = vec![NONE, 0];
        lc.loop_header = vec![1, 2];
        assert_eq!(place(&mut lc, &forward, NONE), 0);
    }

    #[test]
    fn wave23_relocates_two_independent_loops_and_rejects_jt_multi_latch() {
        // Two independent innermost loops (loop 0: H1 with aux E4; loop 1: H2 with aux E5)
        // separated by exit B3; both back-edge split blocks must relocate cleanly.
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            MInst::Jump { target: 1 },                           // B0 (pre0): 0..1
            MInst::CondBr { cc: Cc::B, taken: 4, not_taken: 2 }, // B1 (H0): 1..2
            MInst::CondBr { cc: Cc::B, taken: 5, not_taken: 3 }, // B2 (H1): 2..3
            MInst::Ret { info: 0 },                              // B3 (exit): 3..4
            MInst::Jump { target: 1 },                           // B4 (E0 -> H0): 4..5
            MInst::Jump { target: 2 },                           // B5 (E1 -> H1): 5..6
        ];
        lc.mblocks = vec![
            mk_block(0, 0, 1, 0),
            mk_block(1, 1, 2, 1),
            mk_block(2, 2, 3, 2),
            mk_block(3, 3, 4, 3),
            mk_block(4, 4, 5, 1),
            mk_block(5, 5, 6, 2),
        ];
        lc.num_mblock_ids = 6;
        lc.order_block = vec![0, 1, 2, 3];
        lc.loop_of = vec![NONE, 0, 1, NONE];
        lc.loop_parent = vec![NONE, NONE];
        lc.loop_header = vec![1, 2];
        lc.emit_seq = vec![0, 1, 4, 2, 5, 3];
        let forward = vec![0, 1, 2, 3, 4, 5];

        let moved = place(&mut lc, &forward, NONE);
        assert_eq!(moved, 2);
        assert_eq!(lc.emit_seq, vec![0, 4, 1, 5, 2, 3]);
    }

    /// Pre, header, `B2: jcc E, B3`, `B3: jmp E`, exit, and the latch `E` that
    /// both share (the shape of the scan loop of `strings`).
    fn shared_latch(pre: MInst, b3: MInst) -> LowerCtx {
        let mut lc = LowerCtx::default();
        lc.insts = vec![
            pre,                                                 // B0 (pre)
            MInst::CondBr { cc: Cc::B, taken: 2, not_taken: 4 }, // B1 (H)
            MInst::CondBr { cc: Cc::E, taken: 5, not_taken: 3 }, // B2
            b3,                                                  // B3
            MInst::Ret { info: 0 },                              // B4 (exit)
            MInst::Jump { target: 1 },                           // B5 (E -> H)
        ];
        lc.mblocks = (0..6).map(|i| mk_block(i, i, i + 1, [0, 1, 2, 3, 4, 3][i as usize])).collect();
        lc.num_mblock_ids = 6;
        lc.order_block = vec![0, 1, 2, 3, 4];
        lc.loop_of = vec![NONE, 0, 0, 0, NONE];
        lc.loop_parent = vec![NONE];
        lc.loop_header = vec![1];
        lc.emit_seq = vec![0, 1, 2, 3, 5, 4];
        lc
    }

    #[test]
    fn restore_only_the_explicit_register_copy_edge() {
        use crate::regs::RDX;
        use forge_codegen::RegClass;
        let build = || {
            // The preheader also uses E. Keep E in place, restore the
            // equal copy E' for the in-loop conditional branch alone.
            let mut lc = shared_latch(MInst::Jump { target: 5 }, MInst::Jump { target: 5 });
            lc.insts[2] = MInst::CondBr { cc: Cc::E, taken: 6, not_taken: 3 };
            lc.insts.push(MInst::Jump { target: 1 });
            lc.mblocks.push(mk_block(6, 6, 7, 2));
            lc.emit_seq.push(6);
            lc.num_mblock_ids = 7;
            let edits = [5, 6].map(|gap| Edit { gap, from: Loc::Reg(RDX), to: Loc::Reg(RAX), class: RegClass::Int });
            (lc, [0, 1, 2, 3, 4, 5, 5], edits)
        };
        let (mut lc, mut forward, edits) = build();
        assert_eq!(place_with_copies(&mut lc, &mut forward, NONE, &edits), 1);
        assert_eq!(lc.emit_seq, [0, 6, 1, 2, 3, 5, 4]);
        assert_eq!(forward, [0, 1, 2, 3, 4, 5, 6]);
        // Another pair of edges shares E, but the selected edge has
        // different moves and already owns an unmerged copy.
        let (mut lc, _, mut edits) = build();
        lc.insts.push(MInst::Jump { target: 1 });
        lc.mblocks.push(mk_block(7, 7, 8, 3));
        lc.emit_seq.push(7);
        lc.num_mblock_ids = 8;
        lc.insts[3] = MInst::Jump { target: 7 };
        edits[1].from = Loc::Reg(RAX);
        edits[1].to = Loc::Reg(RDX);
        let mut forward = [0, 1, 2, 3, 4, 5, 6, 5];
        assert_eq!(place_with_copies(&mut lc, &mut forward, NONE, &edits), 1);
        assert_eq!(lc.emit_seq, [0, 6, 1, 2, 3, 5, 4, 7]);
        for case in 0..6 {
            let (mut lc, mut forward, mut edits) = build();
            match case {
                0 => edits[1].from = Loc::Reg(RAX),
                1 => lc.insts[0] = MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RDX) },
                2 => lc.insts[0] = MInst::Jump { target: 6 },
                3 => lc.loop_of[2] = NONE,
                4 => lc.jt_targets.push(6),
                _ => lc.mblocks[6].shared_tail = true,
            }
            let seq = lc.emit_seq.clone();
            assert_eq!(place_with_copies(&mut lc, &mut forward, NONE, &edits), 0, "case {case}");
            assert_eq!(lc.emit_seq, seq);
            assert_eq!(forward[6], 5);
        }
    }

    /// `demo_order` of `wave35_backedge_multi_pred.lean`.
    #[test]
    fn wave35_places_a_latch_shared_by_blocks_of_the_loop() {
        let forward = [0, 1, 2, 3, 4, 5];
        let mut lc = shared_latch(MInst::Jump { target: 1 }, MInst::Jump { target: 5 });
        assert_eq!(place(&mut lc, &forward, NONE), 1);
        assert_eq!(lc.emit_seq, [0, 5, 1, 2, 3, 4]);
        // Both by a conditional branch.
        let mut lc = shared_latch(MInst::Jump { target: 1 }, MInst::CondBr { cc: Cc::A, taken: 4, not_taken: 5 });
        assert_eq!(place(&mut lc, &forward, NONE), 1);
        assert_eq!(lc.emit_seq, [0, 5, 1, 2, 3, 4]);
    }

    #[test]
    fn wave35_keeps_a_latch_entered_from_outside_the_loop() {
        let forward = [0, 1, 2, 3, 4, 5];
        let kept = |mut lc: LowerCtx, what: &str| {
            let before = lc.emit_seq.clone();
            assert_eq!(place(&mut lc, &forward, NONE), 0, "{what}");
            assert_eq!(lc.emit_seq, before, "{what}");
        };
        let jump = |target| MInst::Jump { target };
        kept(shared_latch(MInst::CondBr { cc: Cc::B, taken: 1, not_taken: 5 }, jump(5)), "the preheader branches to it");
        kept(shared_latch(jump(5), jump(5)), "the preheader jumps to it");
        let mut lc = shared_latch(jump(1), jump(5));
        lc.loop_of[3] = NONE;
        lc.mblocks[5].ir_block = 2;
        kept(lc, "a block outside the loop in front of it jumps to it");
        // `needs_all_in_loop`: that block runs into the latch.
        let mov = MInst::Mov { rd: Reg::preg(RAX), rm: Reg::preg(RAX) };
        let mut lc = shared_latch(jump(1), mov);
        lc.loop_of[3] = NONE;
        lc.mblocks[5].ir_block = 2;
        kept(lc, "a block outside the loop falls into it");
        // `needs_before_latch`: the same from inside.
        kept(shared_latch(jump(1), mov), "a block of the loop falls into it");
        // A terminator the proof does not model.
        kept(shared_latch(jump(1), MInst::CmpBr3 { eq: 5, lt: 4, gt: 2 }), "a three-way branch");
    }

    /// A lone `jmp E` in front of `E` costs what the `jmp H` of `E` does.
    #[test]
    fn wave35_keeps_a_latch_reached_only_by_a_jump() {
        let mut lc = shared_latch(MInst::Jump { target: 1 }, MInst::Jump { target: 5 });
        lc.insts[2] = MInst::CondBr { cc: Cc::E, taken: 4, not_taken: 3 };
        assert_eq!(place(&mut lc, &[0, 1, 2, 3, 4, 5], NONE), 0);
    }
}
