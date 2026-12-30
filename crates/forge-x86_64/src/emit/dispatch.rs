//! Threaded dispatch: a jump to a short block that ends in a jump table is
//! emitted as a copy of that block.
//!
//! ```text
//!     A:  ...                        A:  ...
//!         jmp T                          movsxd rcx, [r11 + rdi * 4]
//!     B:  ...                =>          jmp rcx
//!         jmp T                      B:  ...
//!     T:  movsxd rcx, [r11 + rdi * 4]    movsxd rcx, [r11 + rdi * 4]
//!         jmp rcx                        jmp rcx
//! ```
//!
//! The frontends share one `switch` between all the computed gotos through a
//! table (one edge per label instead of one per label and goto), and a
//! `switch` in a loop has one dispatch by construction. After register
//! allocation the copies cost no edge and no compile time: every one goes
//! through the same table. The path through a handler takes one branch
//! instead of two, and the indirect branches of the handlers have a history
//! each. GCC does the same (`-freorder-blocks`, `duplicate_computed_gotos`).
//!
//! Only jumps between blocks of the loop around the dispatch are replaced,
//! none of them cold, and not in functions optimized for size. The copies are
//! made while emitting (`emit_body`): same instructions, same registers, same
//! allocator moves, so nothing about them is to be proven here but that they
//! end. Two blocks to copy may branch to each other:
//!
//! ```text
//!     H:  if (*q++) goto dispatch; else goto X;
//!     X:  a++; goto H;
//! ```
//!
//! So a copy goes on with another only if that one fits in what [`BlockCopy::rest`]
//! left for it: the lengths decrease, and [`BlockCopy::len`] bounds all that is
//! emitted for a jump.
//!
//! `FORGE_X86_NO_DISPATCH_COPIES=1` turns it off.

use forge_codegen::Edit;

use super::{NONE, block_in_loop, elided_copy};
use crate::inst::MInst;
use crate::lower::{LowerCtx, MBlock};

/// The longest dispatch to copy, in instructions and allocator moves: the
/// table, its bounds check, the fetch of the next opcode and a few moves.
const MAX_LEN: usize = 14;
/// The most instructions and moves the copies of one function add.
const MAX_GROWTH: usize = 6000;

/// What a jump to a block is replaced with.
#[derive(Clone, Copy)]
pub(super) struct BlockCopy {
    /// The index in `mblocks` of the block, `NONE` if jumps to it stay.
    pub(super) li: u32,
    /// The instructions and moves of the copy, those it goes on with included.
    len: u32,
    /// The part of `len` for what the copy goes on with. Less than `len`: the
    /// block has a last instruction.
    rest: u32,
}

const NO_COPY: BlockCopy = BlockCopy { li: NONE, len: 0, rest: 0 };

/// The room for a copy after a block that is not one itself.
const ANY_LEN: u32 = u32::MAX;

fn enabled() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| !std::env::var("FORGE_X86_NO_DISPATCH_COPIES").is_ok_and(|v| !v.is_empty() && v != "0"))
}

/// The instructions and moves of `mb` that emit code, or `None` if one of
/// them must stay unique in the function.
fn len(lc: &LowerCtx, edits: &[Edit], mb: &MBlock) -> Option<usize> {
    let insts = &lc.insts[mb.start as usize..mb.end as usize];
    let unique = |mi: &MInst| {
        matches!(
            mi,
            MInst::Call { .. }
                | MInst::CallInd { .. }
                | MInst::RawCall { .. }
                | MInst::Invoke { .. }
                | MInst::Asm { .. }
                | MInst::TlsAddr { .. }
                | MInst::LoadTable { .. }
                | MInst::MemInline { .. }
        )
    };
    if insts.len() > 2 * MAX_LEN || insts.iter().any(unique) {
        return None;
    }
    let k = edits.partition_point(|e| e.gap < mb.start);
    let moves = edits[k..].partition_point(|e| e.gap < mb.end);
    Some(insts.iter().filter(|mi| !elided_copy(mi)).count() + moves)
}

/// Fills `out` with, for each block label, the copy that a jump to the block
/// is to be emitted as ([`NO_COPY`] for most): of a block that ends in a jump
/// table, or that falls into such a block or branches to it.
pub(super) fn find(lc: &LowerCtx, edits: &[Edit], forward: &[u32], out: &mut Vec<BlockCopy>) {
    out.clear();
    out.resize(lc.num_mblock_ids as usize, NO_COPY);
    if !enabled() || lc.fast || lc.opt_size || lc.funclet || lc.jt_targets.is_empty() || lc.loop_parent.is_empty() {
        return;
    }
    // The table itself, then the blocks one and two steps before it (bounds
    // check, fetch shared between handlers).
    for step in 0..3 {
        let mut found: Vec<(u32, BlockCopy)> = Vec::new();
        for (li, mb) in lc.mblocks.iter().enumerate() {
            if li == 0 || mb.cold || mb.sunk || forward[mb.id as usize] != mb.id || out[mb.id as usize].li != NONE {
                continue;
            }
            let rest = match lc.insts[mb.end as usize - 1] {
                MInst::JumpTable { .. } if step == 0 => 0,
                ref last if step > 0 => match next(last, NONE, ANY_LEN, forward, out) {
                    Some(t) => t.len,
                    None => continue,
                },
                _ => continue,
            };
            if lc.loop_of.get(mb.ir_block as usize).is_none_or(|&l| l == NONE) {
                continue;
            }
            if let Some(n) = len(lc, edits, mb)
                && n + rest as usize <= MAX_LEN
            {
                debug_assert!(n > 0, "a block without its last instruction");
                found.push((mb.id, BlockCopy { li: li as u32, len: n as u32 + rest, rest }));
            }
        }
        if found.is_empty() {
            break;
        }
        for (id, copy) in found {
            out[id as usize] = copy;
        }
    }
    let growth: usize = lc
        .mblocks
        .iter()
        .filter(|mb| forward[mb.id as usize] == mb.id)
        .filter_map(|mb| follow(lc, mb, None, &lc.insts[mb.end as usize - 1], NONE, forward, out))
        .map(|copy| copy.len as usize)
        .sum();
    if growth > MAX_GROWTH {
        out.fill(NO_COPY);
    }
}

/// The copy, of at most `room`, to make after a block that ends with `last`
/// and is emitted right before block `after`: where it would need a `jmp`.
fn next(last: &MInst, after: u32, room: u32, forward: &[u32], copies: &[BlockCopy]) -> Option<BlockCopy> {
    let copied = |label: u32| copies.get(forward[label as usize] as usize).copied().filter(|c| c.li != NONE && c.len <= room);
    match *last {
        MInst::Jump { target } if forward[target as usize] != after => copied(target),
        MInst::CondBr { taken, not_taken, .. } => {
            let (t, e) = (forward[taken as usize], forward[not_taken as usize]);
            if t == e || t == after || e == after { None } else { copied(not_taken).or_else(|| copied(taken)) }
        }
        _ => None,
    }
}

/// [`next`] for `last` emitted for block `from`, at the end of the block
/// itself or of the copy `at_end_of` made after it: the copy to go on with, if
/// the jump there stays in its loop.
pub(super) fn follow(lc: &LowerCtx, from: &MBlock, at_end_of: Option<BlockCopy>, last: &MInst, after: u32, forward: &[u32], copies: &[BlockCopy]) -> Option<BlockCopy> {
    if from.cold || from.sunk {
        return None;
    }
    let copy = next(last, after, at_end_of.map_or(ANY_LEN, |c| c.rest), forward, copies)?;
    debug_assert!(at_end_of.is_none_or(|c| copy.len < c.len), "copies without end");
    let l = lc.loop_of.get(lc.mblocks[copy.li as usize].ir_block as usize).copied().unwrap_or(NONE);
    block_in_loop(lc, from.ir_block, l).then_some(copy)
}
