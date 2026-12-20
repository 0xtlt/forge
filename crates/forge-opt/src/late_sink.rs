//! Late sinking: a pure instruction moves down to the nearest common
//! dominator of its uses (LLVM's `Sink` / `MachineSink`).
//!
//! `sink` moves a computation into a successor that has no other
//! predecessor. A value that only one arm of a branch uses, after the
//! arms join again, stays where it is: the other arm pays for it and
//! keeps its result in a register (or a stack slot) to the join.
//! tsrs's property loop computes `&Symbol` (`K + idx * 8`) at the top of
//! every turn, for the 40% of turns that look the property up:
//!
//! ```text
//! b41:  v181 = ishl v180, 3; v182 = iadd K, v181; brif v3, b45, b43
//! b43:  ... brif .., b40, b44          (skip: next turn)
//! b44:  ... brif .., b40, b45
//! b45:  ... jump b49(v182)             (lookup)
//! ```
//!
//! Here `v182` (then `v181`) moves to `b45`. A pure instruction (no memory,
//! no trap) moves when the common dominator of its uses is strictly below
//! its block and in the same innermost loop: then it runs at most as
//! often as before, never more (`b45` cannot run twice without `b41`).
//!
//! `FORGE_LATE_SINK=1` turns it on.

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::{BinaryOp, Block, Function, Inst, InstData, Value};

use crate::PassCtx;

fn enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("FORGE_LATE_SINK").is_some_and(|v| v != "0"))
}

fn pure(d: &InstData) -> bool {
    match d {
        InstData::Binary { op, .. } => !matches!(op, BinaryOp::Sdiv | BinaryOp::Udiv | BinaryOp::Srem | BinaryOp::Urem),
        InstData::Unary { .. } | InstData::Icmp { .. } | InstData::Select { .. } => true,
        _ => false,
    }
}

fn nca(dt: &DomTree, mut a: Block, mut b: Block) -> Option<Block> {
    while a != b {
        let (ra, rb) = (dt.rpo_index[a.index()], dt.rpo_index[b.index()]);
        if ra == u32::MAX || rb == u32::MAX {
            return None;
        }
        if ra > rb {
            a = dt.idom(a)?;
        } else {
            b = dt.idom(b)?;
        }
    }
    Some(a)
}

pub(crate) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Only on final bodies: what a crate leaves for other crates to inline
    // keeps its shape.
    if std::env::var("FORGE_LATE_SINK_TRACE").is_ok_and(|t| f.name.contains(t.as_str())) {
        eprintln!("[late-sink] {} pre_opt={} whole_program={} blocks={}", f.name, f.pre_opt, cx.decls.whole_program, f.layout.len());
    }
    if !enabled() || f.layout.len() < 3 || (!cx.decls.whole_program && std::env::var("FORGE_LATE_SINK").as_deref() != Ok("all")) {
        return false;
    }
    let trace = std::env::var("FORGE_LATE_SINK_TRACE").is_ok_and(|t| f.name.contains(t.as_str()));
    if trace {
        eprintln!("[late-sink] before\n{}", forge_ir::print::function_to_string(f, Some(cx.decls)));
    }
    let cfg = Cfg::compute(f);
    let dt = DomTree::compute(f, &cfg);
    let li = LoopInfo::compute(f, &cfg, &dt);
    let mut changed = false;
    for _round in 0..4 {
        let mut def_block: Vec<Option<Block>> = vec![None; f.insts.len()];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                def_block[i.index()] = Some(b);
            }
        }
        // Per value: the common dominator of the blocks that use it.
        let nv = f.values.len();
        let mut below: Vec<Option<Block>> = vec![None; nv];
        let mut used = vec![false; nv];
        let mut unknown = vec![false; nv];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                let mut args: smallvec::SmallVec<[Value; 8]> = smallvec::SmallVec::new();
                f.for_each_arg(i, |v| args.push(v));
                for v in args {
                    let v = f.resolve(v).index();
                    if unknown[v] {
                        continue;
                    }
                    below[v] = if used[v] { below[v].and_then(|c| nca(&dt, c, b)) } else { Some(b) };
                    used[v] = true;
                    if below[v].is_none() {
                        unknown[v] = true;
                    }
                }
            }
        }
        let mut moves: Vec<(Inst, Block, Block)> = Vec::new();
        for &b in &f.layout {
            if !dt.is_reachable(b) {
                continue;
            }
            for &i in f.block_insts(b).iter().rev() {
                if !pure(f.inst(i)) || f.num_results(i) != 1 {
                    continue;
                }
                let v = f.first_result(i).index();
                let Some(d) = below[v] else { continue };
                if !used[v] || unknown[v] || d == b || !dt.dominates(b, d) {
                    continue;
                }
                if li.block_loop[d.index()] != li.block_loop[b.index()] {
                    continue;
                }
                // Not into a landing pad: `landingpad` stays first.
                if f.block_insts(d).first().is_some_and(|&j| matches!(f.inst(j), InstData::LandingPad)) {
                    continue;
                }
                moves.push((i, b, d));
            }
        }
        if moves.is_empty() {
            break;
        }
        for (i, b, d) in moves {
            let bi = &mut f.blocks[b.index()].insts;
            let Some(p) = bi.iter().position(|&j| j == i) else { continue };
            bi.remove(p);
            // Before the first instruction of `d` that reads the value.
            let v = f.first_result(i);
            let at = f.blocks[d.index()]
                .insts
                .iter()
                .position(|&j| {
                    let mut hit = false;
                    f.for_each_arg(j, |a| hit |= f.resolve(a) == v);
                    hit
                })
                .unwrap_or(0);
            // A landing pad of `d` reads what `d` computed before its
            // invoking call (the unwind edge leaves from that call), so
            // nothing lands between the call and the `invoke`.
            let n = f.blocks[d.index()].insts.len();
            let at = if n >= 2 && matches!(f.inst(f.blocks[d.index()].insts[n - 1]), InstData::Invoke { .. }) {
                at.min(n - 2)
            } else {
                at
            };
            f.blocks[d.index()].insts.insert(at, i);
            if std::env::var("FORGE_LATE_SINK_TRACE").is_ok_and(|t| f.name.contains(t.as_str())) {
                eprintln!("[late-sink]   moved {:?} from {:?} to {:?}", i, b, d);
            }
            let _ = def_block[i.index()];
            changed = true;
        }
    }
    if trace && changed {
        eprintln!("[late-sink] after\n{}", forge_ir::print::function_to_string(f, Some(cx.decls)));
    }
    changed
}
