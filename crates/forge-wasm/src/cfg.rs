//! Structured control-flow analysis for WebAssembly.
//!
//! Converts an arbitrary `forge-ir` CFG into either:
//! - A zero-overhead Ramsey ("Beyond Relooper", 2022) structured tree for
//!   reducible CFGs (covering virtually all Rust functions with zero code
//!   duplication and no dispatch variable), or
//! - A sound loop-switch state-machine dispatcher for irreducible CFGs.

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::{Block, Function};
use smallvec::SmallVec;

/// Structured control-flow plan for a function.
#[derive(Debug)]
pub enum CfgPlan {
    /// Reducible CFG lowered via Ramsey's dominator-tree structurization.
    Reducible(ReducibleInfo),
    /// Irreducible CFG lowered via a loop + `br_table` state-machine dispatcher.
    Irreducible {
        /// Reachable blocks in RPO order (`blocks[0]` is entry).
        blocks: Vec<Block>,
        /// Block index -> position in `blocks` (`u32::MAX` if unreachable).
        block_to_idx: Vec<u32>,
    },
}

/// Precomputed dominator-tree / merge-node / loop-header structure for Ramsey's
/// algorithm.
#[derive(Debug)]
pub struct ReducibleInfo {
    pub entry: Block,
    /// `true` iff `b` is a loop header (target of a back-edge from a dominated block).
    pub is_loop_header: Vec<bool>,
    /// `true` iff `b` is a merge node (has >= 2 incoming forward edges).
    pub is_merge: Vec<bool>,
    /// Immediate dominator children of `b` that are merge nodes, sorted in
    /// strictly ascending RPO order.
    pub merge_children: Vec<SmallVec<[Block; 4]>>,
    /// RPO position of each block (`u32::MAX` if unreachable).
    pub rpo_pos: Vec<u32>,
    /// For a loop header that ends in `brif` and may be rotated: whether
    /// the loop goes on through its `then` edge (`Some(true)`) or its
    /// `else` edge, the other one leaving the loop. See
    /// `LowerCx::rotation`.
    pub loop_side: Vec<Option<bool>>,
    /// Loop nesting depth of each block (empty when the function has no loops).
    pub loop_depth: Vec<u32>,
    /// The dominator tree of the function.
    pub dom: Box<DomTree>,
}

impl ReducibleInfo {
    pub fn loop_depth(&self, b: Block) -> u32 {
        self.loop_depth.get(b.index()).copied().unwrap_or(0)
    }
}

/// Analyze `func`'s CFG and produce a sound [`CfgPlan`].
pub fn analyze_cfg(func: &Function) -> CfgPlan {
    let entry = func.entry_block().expect("function has no entry block");
    let cfg = Cfg::compute(func);
    let dom = DomTree::compute(func, &cfg);

    let nb = func.blocks.len();
    let rpo = compute_rpo(func, entry);
    let mut rpo_pos = vec![u32::MAX; nb];
    for (i, &b) in rpo.iter().enumerate() {
        rpo_pos[b.index()] = i as u32;
    }

    // Check reducibility: in a reducible CFG, every retreating edge in DFS RPO
    // (`rpo_pos[dst] <= rpo_pos[src]`) must be a back-edge (`dst` dominates `src`).
    let mut is_reducible = true;
    let mut is_loop_header = vec![false; nb];
    let mut forward_in_edges = vec![0u32; nb];

    for &src in &rpo {
        let src_rpo = rpo_pos[src.index()];
        let Some(term) = func.terminator(src) else { continue };
        func.for_each_dest(term, |bc| {
            let dst = bc.block;
            let dst_rpo = rpo_pos[dst.index()];
            if dst_rpo == u32::MAX {
                return;
            }
            if dst_rpo <= src_rpo {
                if dom.dominates(dst, src) {
                    is_loop_header[dst.index()] = true;
                } else {
                    is_reducible = false;
                }
            } else {
                forward_in_edges[dst.index()] += 1;
            }
        });
    }

    if !is_reducible {
        return CfgPlan::Irreducible { blocks: rpo, block_to_idx: rpo_pos };
    }

    let is_merge: Vec<bool> = (0..nb).map(|i| forward_in_edges[i] >= 2).collect();
    let mut merge_children: Vec<SmallVec<[Block; 4]>> = vec![SmallVec::new(); nb];

    for &b in &rpo {
        if b == entry || !is_merge[b.index()] {
            continue;
        }
        if let Some(idom) = dom.idom(b) {
            merge_children[idom.index()].push(b);
        }
    }
    // `rpo` is already in ascending RPO order, so each `merge_children[p]` is
    // naturally sorted in strictly ascending RPO order.

    // A loop whose header tests and either stays (the side that dominates
    // every back-edge source) or leaves (a block only the header enters).
    let mut loop_side = vec![None; nb];
    for &h in &rpo {
        if !is_loop_header[h.index()] || !merge_children[h.index()].is_empty() {
            continue;
        }
        let Some(term) = func.terminator(h) else { continue };
        let forge_ir::InstData::Brif { ref then_dest, ref else_dest, .. } = *func.inst(term) else { continue };
        let latches: SmallVec<[Block; 2]> =
            cfg.preds(h).iter().copied().filter(|&p| rpo_pos[p.index()] != u32::MAX && dom.dominates(h, p)).collect();
        if latches.is_empty() || latches.len() > 2 {
            continue;
        }
        let (t, e) = (then_dest.block, else_dest.block);
        let stays = |s: Block| s != h && latches.iter().all(|&l| dom.dominates(s, l));
        let leaves = |x: Block| x != h && !is_merge[x.index()] && latches.iter().all(|&l| !dom.dominates(x, l));
        if stays(t) && leaves(e) {
            loop_side[h.index()] = Some(true);
        } else if stays(e) && leaves(t) {
            loop_side[h.index()] = Some(false);
        }
    }

    let loop_depth = if is_loop_header.iter().any(|&h| h) {
        let li = LoopInfo::compute(func, &cfg, &dom);
        (0..nb).map(|i| li.loop_depth(Block(i as u32))).collect()
    } else {
        Vec::new()
    };

    CfgPlan::Reducible(ReducibleInfo {
        entry,
        is_loop_header,
        is_merge,
        merge_children,
        rpo_pos,
        loop_side,
        loop_depth,
        dom: Box::new(dom),
    })
}

/// Iterative DFS Reverse Post-Order starting from `entry`.
///
/// Only traverses edges that `func.for_each_dest` emits (note: for `Invoke` on
/// wasm32 where unwind is disabled, we follow all terminator edges so every
/// reachable block in the IR is accounted for cleanly).
fn compute_rpo(func: &Function, entry: Block) -> Vec<Block> {
    let nb = func.blocks.len();
    let mut visited = vec![false; nb];
    let mut postorder = Vec::with_capacity(func.layout.len());

    // Explicit stack of `(block, successors, next_succ_idx)` to avoid host stack overflow
    // on deeply nested functions.
    let mut stack: Vec<(Block, SmallVec<[Block; 4]>, usize)> = Vec::new();
    let push_block = |b: Block, visited: &mut [bool], stack: &mut Vec<(Block, SmallVec<[Block; 4]>, usize)>| {
        if visited[b.index()] {
            return;
        }
        visited[b.index()] = true;
        let mut succs = SmallVec::<[Block; 4]>::new();
        if let Some(term) = func.terminator(b) {
            func.for_each_dest(term, |bc| {
                succs.push(bc.block);
            });
        }
        stack.push((b, succs, 0));
    };

    push_block(entry, &mut visited, &mut stack);
    while let Some(top) = stack.last_mut() {
        if top.2 < top.1.len() {
            let next = top.1[top.2];
            top.2 += 1;
            push_block(next, &mut visited, &mut stack);
        } else {
            let (b, _, _) = stack.pop().unwrap();
            postorder.push(b);
        }
    }

    postorder.reverse();
    postorder
}
