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

/// The funclets each block of `f` would run in under MSVC C++ EH, as a
/// class per block: blocks of one class run in the same funclets, so
/// merging two of them changes no block's funclets. 0 is the function's
/// normal code (reached from the entry without unwind edges). The other
/// blocks are told apart by the code that reaches them: from the cleanup
/// pads (all cleanups share one funclet), or from each catch pad (a
/// funclet of its own), not counting the normal code where a handler
/// continues. Empty for a function without `invoke`.
///
/// `forge_codegen::wineh` colors blocks the same way. A block shared by
/// two classes would make one funclet continue in another's code, which it
/// refuses for a cleanup unless the block only ends in a `trap`.
pub fn funclet_classes(f: &Function) -> Vec<u32> {
    let pad_code = cleanup_blocks(f);
    if pad_code.is_empty() {
        return Vec::new();
    }
    // The pads, cleanups first (one root), then each catch pad.
    let mut cleanups: Vec<Block> = Vec::new();
    let mut catches: Vec<Block> = Vec::new();
    for &b in &f.layout {
        if let Some(&t) = f.blocks[b.index()].insts.last()
            && let InstData::Invoke { unwind, catch, .. } = f.insts[t.index()]
        {
            (if catch { &mut catches } else { &mut cleanups }).push(unwind.block);
        }
    }
    catches.sort_unstable();
    catches.dedup();
    let mut roots: Vec<Vec<u32>> = vec![Vec::new(); f.blocks.len()];
    let mut seen = vec![u32::MAX; f.blocks.len()];
    let starts = std::iter::once(cleanups).chain(catches.into_iter().map(|p| vec![p]));
    for (k, mut stack) in starts.enumerate() {
        let k = k as u32;
        while let Some(x) = stack.pop() {
            if !pad_code[x.index()] || std::mem::replace(&mut seen[x.index()], k) == k {
                continue;
            }
            roots[x.index()].push(k);
            let Some(t) = f.terminator(x) else { continue };
            match *f.inst(t) {
                InstData::Invoke { normal, .. } => stack.push(normal.block),
                _ => f.for_each_dest(t, |bc| stack.push(bc.block)),
            }
        }
    }
    let mut ids: rustc_hash::FxHashMap<Vec<u32>, u32> = Default::default();
    (0..f.blocks.len())
        .map(|b| {
            if !pad_code[b] {
                return 0;
            }
            let n = ids.len() as u32 + 1;
            *ids.entry(std::mem::take(&mut roots[b])).or_insert(n)
        })
        .collect()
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
                f.invoking_call(b).is_none() || !unwind.args.is_empty() || in_edges[unwind.block.index()] != 1
            }
            _ => false,
        })
}

fn in_edges(f: &Function) -> Vec<u32> {
    let mut n = vec![0u32; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            f.for_each_dest(t, |bc| n[bc.block.index()] += 1);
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
    let in_edges = in_edges(f);
    // Per block: the parameter that replaced its `landingpad`.
    let mut exc_param: Vec<Option<Value>> = vec![None; f.blocks.len()];
    let mut converted: Vec<Block> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Invoke { unwind, .. } = *f.inst(t) else { continue };
        let u = unwind.block;
        if unwind.args.is_empty() && in_edges[u.index()] == 1 {
            continue;
        }
        changed = true;
        if !converted.contains(&u) {
            converted.push(u);
            let lp = f.blocks[u.index()].insts.iter().copied().find(|&i| matches!(f.insts[i.index()], InstData::LandingPad));
            if let Some(lp) = lp {
                let p = f.append_block_param(u, f.ptr_ty());
                let r = f.first_result(lp);
                f.replace_uses(r, p);
                f.blocks[u.index()].insts.retain(|&i| i != lp);
                exc_param[u.index()] = Some(p);
            }
        }
        let s = f.append_block();
        f.blocks[s.index()].cold = true;
        if !f.emit_order.is_empty() {
            f.emit_order.push(s);
        }
        let lp = f.make_inst(InstData::LandingPad, &[f.ptr_ty()]);
        f.append_inst(s, lp);
        let mut args: Vec<Value> = f.list(unwind.args).to_vec();
        if exc_param[u.index()].is_some() {
            args.push(f.first_result(lp));
        }
        let dest = f.block_call(u, &args);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.append_inst(s, j);
        if let InstData::Invoke { unwind, .. } = f.inst_mut(t) {
            *unwind = BlockCall { block: s, args: ValueList::EMPTY };
        }
    }
    exc_param.resize(f.blocks.len(), None);
    // Other edges into a destination that now takes the exception pointer
    // as a parameter pass a null pointer (they are not unwind edges).
    if converted.iter().any(|u| exc_param[u.index()].is_some()) {
        for bi in 0..f.layout.len() {
            let b = f.layout[bi];
            let Some(t) = f.terminator(b) else { continue };
            let mut short: Vec<(Block, ValueList)> = Vec::new();
            f.for_each_dest(t, |bc| {
                if exc_param[bc.block.index()].is_some() && bc.args.len() < f.block_params(bc.block).len() {
                    short.push((bc.block, bc.args));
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
            let mut new_lists: Vec<ValueList> = Vec::new();
            for (_, old) in &short {
                let mut a = f.list(*old).to_vec();
                a.push(zv);
                new_lists.push(f.make_list(&a));
            }
            let mut k = 0;
            f.for_each_dest_mut(t, |bc| {
                if k < short.len() && bc.block == short[k].0 && bc.args == short[k].1 {
                    bc.args = new_lists[k];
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
    fn funclet_classes_tell_a_catch_handler_from_its_cleanups() {
        let m = crate::parse::parse_module(
            "unwind
decl @throw(i64) import
decl @_Unwind_Resume(i64) import
func @f(i64) -> i64 export {
block0(v0: i64):
  call @throw(v0)
  invoke block1, catch block2
block1:
  return v0
block2: cold
  v1 = landingpad
  brif v0, block3, block5
block3: cold
  call @throw(v0)
  invoke block4, unwind block6
block4: cold
  jump block1
block5: cold
  call @throw(v0)
  invoke block1, unwind block7
block6: cold
  v2 = landingpad
  jump block8(v2)
block7: cold
  v3 = landingpad
  jump block8(v3)
block8(v4: i64): cold
  call @_Unwind_Resume(v4)
  trap 1
}",
        )
        .unwrap();
        let f = m.bodies.iter().flatten().next().unwrap();
        let class = funclet_classes(f);
        let of = |n: usize| class[f.layout[n].index()];
        // The normal code, where the handler also continues.
        assert_eq!((of(0), of(1)), (0, 0));
        // The handler's code.
        let handler = of(2);
        assert_ne!(handler, 0);
        assert!([3, 4, 5].iter().all(|&n| of(n) == handler), "{class:?}");
        // The cleanups of two calls in the handler: one funclet, not the
        // handler's.
        let cleanup = of(6);
        assert!(cleanup != 0 && cleanup != handler, "{class:?}");
        assert!([7, 8].iter().all(|&n| of(n) == cleanup), "{class:?}");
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
