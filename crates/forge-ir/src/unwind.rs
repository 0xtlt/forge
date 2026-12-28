//! Unwind edges ([`InstData::Invoke`]) in the form code generation needs.

use crate::entity::*;
use crate::function::*;
use crate::inst::*;

impl Function {
    /// Does any block end in an `invoke`?
    pub fn has_invoke(&self) -> bool {
        self.layout.iter().any(|&b| {
            self.blocks[b.index()].insts.last().is_some_and(|&t| matches!(self.insts[t.index()], InstData::Invoke { .. }))
        })
    }

    /// The invoking call of `block`: the last call before its `invoke`.
    /// (Right before it, except inside a pass that put instructions at
    /// the end of the block: those run on the normal edge only, and
    /// [`split_invoke_tails`] moves them there.)
    pub fn invoking_call(&self, block: Block) -> Option<Inst> {
        let insts = &self.blocks[block.index()].insts;
        let n = insts.len();
        if n < 2 || !matches!(self.insts[insts[n - 1].index()], InstData::Invoke { .. }) {
            return None;
        }
        insts[..n - 1].iter().rev().copied().find(|i| self.insts[i.index()].is_call())
    }

    /// Where to insert an instruction at the end of `block` so that it runs
    /// whichever edge is taken: before the terminator, or before the
    /// invoking call of a block that ends in an `invoke` (what follows that
    /// call does not run when it unwinds). Not for instructions that use
    /// the call's results.
    pub fn end_insert_pos(&self, block: Block) -> usize {
        let insts = &self.blocks[block.index()].insts;
        match self.invoking_call(block) {
            Some(c) => insts.iter().position(|&i| i == c).unwrap(),
            None => insts.len().saturating_sub(1),
        }
    }
}

/// The cleanup code of `f`: per block, whether no path from the entry
/// reaches it without crossing an unwind edge (landing pads and what they
/// alone lead to). Blocks unreachable from the entry are also marked.
/// Empty for a function without `invoke`.
pub fn cleanup_blocks(f: &Function) -> Vec<bool> {
    if !f.has_invoke() {
        return Vec::new();
    }
    let mut pad = vec![true; f.blocks.len()];
    let mut stack: Vec<Block> = f.entry_block().into_iter().collect();
    while let Some(x) = stack.pop() {
        if !std::mem::replace(&mut pad[x.index()], false) {
            continue;
        }
        let Some(t) = f.terminator(x) else { continue };
        match *f.inst(t) {
            InstData::Invoke { normal, .. } => stack.push(normal.block),
            _ => f.for_each_dest(t, |bc| stack.push(bc.block)),
        }
    }
    pad
}

/// MSVC C++ EH: the data object that a `catch (rust_panic&)` handler names,
/// a copy of std's `TypeDescriptor` for Rust panics (`__CxxFrameHandler3`
/// matches type descriptors by name). A module that catches Rust panics on
/// MSVC defines it.
pub const MSVC_CATCH_TYPEINFO: &str = "__forge_eh_catch_typeinfo";

/// Does `f` catch: has it a call that unwinds to a catch pad?
pub fn catches(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        f.blocks[b.index()].insts.last().is_some_and(|&t| matches!(f.insts[t.index()], InstData::Invoke { catch: true, .. }))
    })
}

/// Is an instruction left between an invoking call and its `invoke`?
pub fn has_invoke_tail(f: &Function) -> bool {
    f.layout.iter().any(|&b| {
        let insts = &f.blocks[b.index()].insts;
        let n = insts.len();
        n >= 2
            && matches!(f.insts[insts[n - 1].index()], InstData::Invoke { .. })
            && !f.insts[insts[n - 2].index()].is_call()
            && insts[..n - 1].iter().any(|i| f.insts[i.index()].is_call())
    })
}

/// Moves the instructions between an invoking call and its `invoke` to a
/// new block on the normal edge (they only run when the call returns), so
/// that no value defined after the call looks available on the unwind
/// path. Returns whether `f` changed.
pub fn split_invoke_tails(f: &mut Function) -> bool {
    let mut changed = false;
    // A split inserts a block into the layout: walk by index so the blocks
    // shifted behind it (the last ones included) are still visited.
    let mut bi = 0;
    while bi < f.layout.len() {
        let b = f.layout[bi];
        bi += 1;
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, .. } = *f.inst(t) else { continue };
        let insts = &f.blocks[b.index()].insts;
        let Some(p) = insts[..insts.len() - 1].iter().rposition(|&i| f.insts[i.index()].is_call()) else { continue };
        if p + 2 == insts.len() {
            continue;
        }
        changed = true;
        let tail: Vec<Inst> = insts[p + 1..insts.len() - 1].to_vec();
        let nb = f.create_block();
        f.layout.insert(bi, nb);
        bi += 1;
        f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
        f.blocks[b.index()].insts.retain(|i| !tail.contains(i));
        f.blocks[nb.index()].insts = tail;
        let j = f.make_inst(InstData::Jump { dest: normal }, &[]);
        f.append_inst(nb, j);
        if let InstData::Invoke { normal, .. } = f.inst_mut(t) {
            *normal = BlockCall { block: nb, args: ValueList::EMPTY };
        }
        if !f.emit_order.is_empty() {
            let at = f.emit_order.iter().position(|&x| x == b).map_or(f.emit_order.len(), |k| k + 1);
            f.emit_order.insert(at, nb);
        }
    }
    changed
}

/// True when [`split_unwind_edges`] would change `f`.
pub fn needs_unwind_split(f: &Function) -> bool {
    if !f.has_invoke() {
        return false;
    }
    let in_edges = in_edges(f);
    has_invoke_tail(f)
        || f.layout.iter().any(|&b| match f.terminator(b).map(|t| *f.inst(t)) {
            Some(InstData::Invoke { unwind, .. }) => {
                f.invoking_call(b).is_none() || !unwind.args.is_empty() || in_edges[unwind.block.index()] != Incoming::One
            }
            _ => false,
        })
}

/// Only single-predecessor blocks can stay as they are. Once a shared
/// destination has been converted, reuse its entry to remember whether
/// its new predecessors should also pass the exception pointer.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Incoming {
    None,
    One,
    Many,
    Split,
    SplitWithException,
}

fn in_edges(f: &Function) -> Vec<Incoming> {
    let mut n = vec![Incoming::None; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| {
                let state = &mut n[bc.block.index()];
                *state = if *state == Incoming::None { Incoming::One } else { Incoming::Many };
            });
        }
    }
    n
}

/// Rewrites the unwind edges into the form the backends lower:
/// * an `invoke` is preceded by its invoking call (one without a call left
///   becomes a jump; instructions after the call move to a new block on the
///   normal edge);
/// * every unwind destination has that `invoke` as its only predecessor
///   and takes no block arguments: other edges get a block of their own
///   holding the `landingpad` and the argument passing.
///
/// Returns whether `f` changed.
pub fn split_unwind_edges(f: &mut Function) -> bool {
    if !f.has_invoke() {
        return false;
    }
    // 1. Shape of the invoke blocks.
    let mut changed = split_invoke_tails(f);
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { normal, .. } = *f.inst(t) else { continue };
        if f.invoking_call(b).is_none() {
            *f.inst_mut(t) = InstData::Jump { dest: normal };
            changed = true;
        }
    }
    // 2. Unwind destinations.
    let mut incoming = in_edges(f);
    let mut has_exc_param = false;
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { unwind, .. } = *f.inst(t) else { continue };
        let u = unwind.block;
        let state = &mut incoming[u.index()];
        if unwind.args.is_empty() && *state == Incoming::One {
            continue;
        }
        changed = true;
        if !matches!(*state, Incoming::Split | Incoming::SplitWithException) {
            *state = Incoming::Split;
            let lp = f.blocks[u.index()].insts.iter().copied().find(|&i| matches!(f.insts[i.index()], InstData::LandingPad));
            if let Some(lp) = lp {
                let p = f.append_block_param(u, f.ptr_ty());
                let r = f.first_result(lp);
                f.replace_uses(r, p);
                f.blocks[u.index()].insts.retain(|&i| i != lp);
                *state = Incoming::SplitWithException;
                has_exc_param = true;
            }
        }
        let s = f.append_block();
        f.blocks[s.index()].cold = true;
        if !f.emit_order.is_empty() {
            f.emit_order.push(s);
        }
        let lp = f.make_inst(InstData::LandingPad, &[f.ptr_ty()]);
        f.append_inst(s, lp);
        let mut dest = unwind;
        if *state == Incoming::SplitWithException {
            f.list_push(&mut dest.args, f.first_result(lp));
        }
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(s, j);
        if let InstData::Invoke { unwind, .. } = f.inst_mut(t) {
            *unwind = BlockCall { block: s, args: ValueList::EMPTY };
        }
    }
    // Other edges into a destination that now takes the exception pointer
    // as a parameter pass a null pointer (they are not unwind edges).
    if has_exc_param {
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let Some(t) = f.terminator(b) else { continue };
            let mut short = smallvec::SmallVec::<[(BlockCall, ValueList); 2]>::new();
            f.for_each_dest(t, |bc| {
                // Newly appended edge blocks have no parameters.
                if incoming.get(bc.block.index()) == Some(&Incoming::SplitWithException) && bc.args.len() < f.block_params(bc.block).len() {
                    short.push((*bc, bc.args));
                }
            });
            if short.is_empty() {
                continue;
            }
            let ptr_ty = f.ptr_ty();
            let z = f.make_inst(InstData::Iconst { ty: ptr_ty, imm: 0 }, &[ptr_ty]);
            let n = f.blocks[b.index()].insts.len();
            let at = if f.invoking_call(b).is_some() { n - 2 } else { n - 1 };
            f.blocks[b.index()].insts.insert(at, z);
            let zv = f.first_result(z);
            for (_, args) in &mut short {
                f.list_push(args, zv);
            }
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if k < short.len() && *bc == short[k].0 {
                    bc.args = short[k].1;
                    k += 1;
                }
            });
        }
    }
    if changed {
        f.resolve_all_aliases();
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::{FunctionBuilder, SsaState};
    use crate::{FuncId, Signature, Type};

    #[test]
    fn shared_unwind_destinations_are_split_once_and_only_pads_take_an_exception() {
        for landingpad in [false, true] {
            let mut f = Function::new("shared", Signature::new(&[], &[]));
            let mut ssa = SsaState::default();
            let mut b = FunctionBuilder::new(&mut f, &mut ssa);
            let [first, second, normal, target] = [(); 4].map(|_| b.create_block());
            for (block, next) in [(first, second), (second, normal)] {
                b.switch_to_block(block);
                let _ = b.call(FuncId(0), &[], &[]);
                b.invoke(next, target, false);
            }
            b.switch_to_block(normal);
            let c = b.iconst(Type::I8, 1);
            b.brif(c, target, &[], target, &[]);
            b.switch_to_block(target);
            if landingpad {
                b.landingpad();
            }
            b.trap(1);
            b.finalize();

            assert!(needs_unwind_split(&f));
            assert!(split_unwind_edges(&mut f));
            assert_eq!(f.blocks.len(), 6);
            assert_eq!(f.block_params(target).len(), usize::from(landingpad));
            for block in [first, second] {
                let InstData::Invoke { unwind, .. } = *f.inst(f.terminator(block).unwrap()) else { panic!() };
                assert!(unwind.args.is_empty());
                assert_ne!(unwind.block, target);
                let [lp, jump] = *f.block_insts(unwind.block) else { panic!() };
                let InstData::Jump { dest } = *f.inst(jump) else { panic!() };
                assert_eq!(dest.block, target);
                assert_eq!(f.list(dest.args), landingpad.then(|| f.first_result(lp)).as_slice());
            }
            f.for_each_dest(f.terminator(normal).unwrap(), |bc| {
                assert_eq!(bc.args.len(), usize::from(landingpad));
                if landingpad {
                    let arg = f.list(bc.args)[0];
                    assert!(matches!(f.value_inst_data(arg), Some(InstData::Iconst { imm: 0, .. })));
                }
            });
            assert!(!needs_unwind_split(&f));
            assert!(!split_unwind_edges(&mut f));
        }
    }

    #[test]
    fn splitting_a_tail_visits_the_blocks_shifted_behind_it() {
        // Two invoke blocks with a tail after the invoking call. Splitting
        // the first inserts a block into the layout; the second, then last,
        // must still be split.
        let mut f = Function::new("tails", Signature::new(&[], &[]));
        let mut ssa = SsaState::default();
        let mut b = FunctionBuilder::new(&mut f, &mut ssa);
        let first = b.create_block();
        let last = b.create_block();
        for block in [first, last] {
            b.switch_to_block(block);
            let _ = b.call(FuncId(0), &[], &[]);
            let _ = b.iconst(Type::I64, 7);
            b.invoke(last, last, false);
        }
        b.seal_all_blocks();
        assert!(has_invoke_tail(&f), "{f}");
        assert!(split_invoke_tails(&mut f));
        assert!(!has_invoke_tail(&f), "{f}");
    }
}
