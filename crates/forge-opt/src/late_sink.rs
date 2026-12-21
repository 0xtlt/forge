//! Late sinking: a pure instruction moves down to the nearest common
//! dominator of its uses (LLVM's `Sink` / `MachineSink`).
//!
//! `sink` moves a computation into a successor that has no other
//! predecessor. A value that only one arm of a branch uses, after the
//! arms join again, stays where it is: the other arm pays for it and
//! keeps its result in a register (or a stack slot) to the join.
//!
//! ```text
//! b41:  v181 = ishl v180, 3; v182 = iadd K, v181; brif v3, b45, b43
//! b43:  ... brif .., b40, b44
//! b44:  ... brif .., b40, b45
//! b45:  ... jump b49(v182)
//! ```
//!
//! Here `v182` (then `v181`) moves to `b45`. A pure instruction (no memory,
//! no trap) moves when the common dominator of its uses is strictly below
//! its block and in the same innermost loop: then it runs at most as
//! often as before (`b45` cannot run twice without `b41`). It never moves
//! into an unwind destination, and never between an invoking call and its
//! `invoke` (the unwind edge leaves at the call).
//!
//! `FORGE_LATE_SINK=1` turns it on for whole-program bodies,
//! `FORGE_LATE_SINK=all` for every module.

use forge_ir::analysis::{Cfg, DomTree, LoopInfo};
use forge_ir::{Block, Function, Inst, InstData};

use crate::PassCtx;

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Off,
    WholeProgram,
    All,
}

fn mode() -> Mode {
    static MODE: std::sync::OnceLock<Mode> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("FORGE_LATE_SINK").as_deref() {
        Ok("all") => Mode::All,
        Ok(v) if v != "0" => Mode::WholeProgram,
        _ => Mode::Off,
    })
}

fn movable(d: &InstData) -> bool {
    match d {
        InstData::Binary { op, .. } => !op.can_trap(),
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
    match mode() {
        Mode::Off => false,
        Mode::WholeProgram if !cx.decls.whole_program => false,
        _ => sink(f),
    }
}

pub(crate) fn sink(f: &mut Function) -> bool {
    if f.layout.len() < 3 {
        return false;
    }
    let cfg = Cfg::compute(f);
    let dt = DomTree::compute(f, &cfg);
    let li = LoopInfo::compute(f, &cfg, &dt);
    let mut unwind_dest = vec![false; f.blocks.len()];
    for &b in &f.layout {
        if let Some(t) = f.terminator(b)
            && let InstData::Invoke { unwind, .. } = *f.inst(t)
        {
            unwind_dest[unwind.block.index()] = true;
        }
    }
    let mut changed = false;
    // A chain moves one link per round: its last instruction first.
    for _round in 0..4 {
        let nv = f.values.len();
        let mut below: Vec<Option<Block>> = vec![None; nv];
        let mut unknown = vec![false; nv];
        for &b in &f.layout {
            for &i in f.block_insts(b) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v).index();
                    if unknown[v] {
                        return;
                    }
                    below[v] = match below[v] {
                        None => Some(b),
                        Some(c) => nca(&dt, c, b),
                    };
                    unknown[v] = below[v].is_none();
                });
            }
        }
        let mut moves: Vec<(Inst, Block, Block)> = Vec::new();
        for &b in &f.layout {
            if !dt.is_reachable(b) {
                continue;
            }
            for &i in f.block_insts(b).iter().rev() {
                if !movable(f.inst(i)) || f.num_results(i) != 1 {
                    continue;
                }
                let v = f.first_result(i).index();
                let Some(d) = below[v] else { continue };
                if unknown[v] || d == b || !dt.is_reachable(d) || !dt.dominates(b, d) {
                    continue;
                }
                if li.block_loop[d.index()] != li.block_loop[b.index()] || unwind_dest[d.index()] {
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
            let Some(p) = bi.iter().position(|&j| j == i) else {
                continue;
            };
            bi.remove(p);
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
            let at = at.min(f.end_insert_pos(d));
            f.blocks[d.index()].insts.insert(at, i);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{Module, parse::parse_module, verify::verify_module};

    fn apply(src: &str) -> (Module, Module, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("f").unwrap();
        let changed = sink(m.bodies[id.index()].as_mut().unwrap());
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn block_of(m: &Module, name: &str) -> Block {
        let f = m.bodies[m.decls.func_by_name("f").unwrap().index()]
            .as_ref()
            .unwrap();
        let text = f.to_string();
        let def = format!("{name} = ");
        let mut cur = None;
        for line in text.lines() {
            let t = line.trim_start();
            if let Some(rest) = t.strip_prefix("block")
                && let Some(n) = rest
                    .split(['(', ':'])
                    .next()
                    .and_then(|n| n.parse::<usize>().ok())
            {
                cur = Some(n);
            }
            if t.starts_with(&def) {
                return Block::new(cur.unwrap());
            }
        }
        panic!("{name} not found in\n{text}");
    }

    fn call(m: &Module, args: &[i64]) -> Vec<Val> {
        let args: Vec<Val> = args.iter().map(|&a| Val::i64(a)).collect();
        Interpreter::new(m)
            .call(m.decls.func_by_name("f").unwrap(), &args)
            .unwrap()
    }

    const DIAMOND: &str = r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iconst.i64 3
  v4 = ishl v0, v3
  v5 = iadd v1, v4
  brif v2, block1, block2
block1:
  v6 = iconst.i64 1
  v7 = band v2, v6
  brif v7, block3, block4
block2:
  return v1
block3:
  v8 = imul v5, v5
  jump block5(v8)
block4:
  v9 = bxor v5, v1
  jump block5(v9)
block5(v10: i64):
  return v10
}
"#;

    #[test]
    fn sinks_a_chain_to_the_common_dominator_of_its_uses() {
        let (orig, m, changed) = apply(DIAMOND);
        assert!(changed);
        assert_eq!(block_of(&m, "v5"), Block::new(1));
        assert_eq!(block_of(&m, "v4"), Block::new(1));
        for args in [[5, 7, 0], [5, 7, 1], [5, 7, 2], [-9, 100, 3]] {
            assert_eq!(call(&orig, &args), call(&m, &args));
        }
    }

    #[test]
    fn result_is_deterministic() {
        let (_, a, _) = apply(DIAMOND);
        let (_, b, _) = apply(DIAMOND);
        assert_eq!(a.to_string(), b.to_string());
        let mut again = a.clone();
        let id = again.decls.func_by_name("f").unwrap();
        assert!(!sink(again.bodies[id.index()].as_mut().unwrap()));
    }

    #[test]
    fn does_not_sink_into_a_deeper_loop() {
        let (_, m, changed) = apply(
            r#"
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = imul v0, v1
  brif v2, block1, block4
block1:
  v4 = iconst.i64 0
  jump block2(v4, v4)
block2(v5: i64, v6: i64):
  v7 = iadd v6, v3
  v8 = iconst.i64 1
  v9 = iadd v5, v8
  v10 = icmp ult v9, v2
  brif v10, block2(v9, v7), block3
block3:
  return v7
block4:
  return v0
}
"#,
        );
        assert!(!changed);
        assert_eq!(block_of(&m, "v3"), Block::new(0));
    }

    #[test]
    fn does_not_move_loads_stores_or_calls() {
        let (_, m, changed) = apply(
            r#"
decl @g(i64) -> i64 import
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = load.i64 v0
  v4 = call @g(v1)
  store v1, v0+8
  v5 = udiv v1, v2
  v6 = iadd v3, v4
  v7 = iadd v6, v5
  brif v2, block1, block2
block1:
  brif v1, block3, block4
block2:
  return v0
block3:
  return v7
block4:
  return v1
}
"#,
        );
        assert!(changed);
        assert_eq!(block_of(&m, "v7"), Block::new(3));
        assert_eq!(block_of(&m, "v6"), Block::new(3));
        for v in ["v3", "v4", "v5"] {
            assert_eq!(block_of(&m, v), Block::new(0), "{v}");
        }
    }

    #[test]
    fn does_not_sink_into_a_landing_pad_or_after_the_invoking_call() {
        let (_, m, changed) = apply(
            r#"
unwind
decl @g(i64) -> i64 import
func @f(i64, i64, i64) -> i64 export {
block0(v0: i64, v1: i64, v2: i64):
  v3 = iadd v0, v1
  v4 = imul v0, v2
  brif v2, block1, block4
block1:
  v5 = call @g(v0)
  invoke block2, unwind block3(v4)
block2:
  return v5
block3(v6: i64): cold
  v7 = landingpad
  v8 = iadd v6, v3
  return v8
block4:
  return v0
}
"#,
        );
        // v3 is used in the pad only; v4 by the unwind edge of block1's
        // invoke: it lands before the invoking call.
        assert!(changed);
        assert_eq!(block_of(&m, "v3"), Block::new(0));
        assert_eq!(block_of(&m, "v4"), Block::new(1));
        let f = m.bodies[m.decls.func_by_name("f").unwrap().index()]
            .as_ref()
            .unwrap();
        let insts = f.block_insts(Block::new(1));
        assert!(f.inst(insts[insts.len() - 2]).is_call(), "{f}");
    }
}
