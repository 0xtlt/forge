//! Loop unswitching.
//!
//! Clones an innermost single-entry loop when an interior branch (`brif`, or a
//! `switch` with exactly two distinct destinations) tests a loop-invariant value,
//! specializing each copy to one destination and dispatching from a new preheader
//! so downstream passes (e.g. [`crate::vectorize`]) see straight-line bodies.
//!
//! Outer loops containing an inner loop are skipped (cloning inflates code size
//! and register pressure without simplifying the inner loop). For small, call-free
//! x86-64 O3 speed loops without PGO, an invariant `brif` with one loop-exiting
//! edge is also unswitched in a second phase; the full loop is cloned first so
//! zero-trip guards, traps, and prior effects remain intact in both copies.
//!
//! Budgets: up to [`MAX_UNSWITCHES`] distinct conditions and [`MAX_CLONES`] total
//! clones per function (at most one clone per loop family per condition).

use forge_ir::*;
use forge_ir::analysis::{Cfg, DomTree};
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

const MAX_BODY: usize = 96;
/// Stricter body limit for a 3rd invariant condition (bounds 8-way clone size).
const MAX_THIRD_BODY: usize = 48;
const MAX_EARLY_EXIT_BODY: usize = 48;
const MAX_EARLY_EXIT_BLOCKS: usize = 8;
const MAX_UNSWITCHES: usize = 3;
const MAX_CLONES: usize = 7;
const MAX_EXPORTED_PARAMS: usize = 32;
/// Block parameters are indexed by `u16`.
const MAX_BLOCK_PARAMS: usize = u16::MAX as usize + 1;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let allow_early_exit = cx.decls.x86_64
        && cx.level >= crate::OptLevel::O3
        && f.opt_size == OptSize::None
        && f.pgo_entry_count.is_none();
    // Run diamonds first so early-exit clones cannot displace vectorizable loops.
    let mut changed = run_phase(f, cx, false);
    if allow_early_exit {
        changed |= run_phase(f, cx, true);
    }
    changed
}

fn run_phase(f: &mut Function, cx: &PassCtx, early_exit: bool) -> bool {
    let mut changed = false;
    let mut tried: Vec<Value> = Vec::new();
    let mut clones = 0usize;
    for round in 0..MAX_UNSWITCHES {
        if clones >= MAX_CLONES {
            break;
        }
        let max_body = if round < 2 { MAX_BODY } else { MAX_THIRD_BODY };
        let Some(first) = pick(f, None, &tried, &[], max_body, early_exit) else { break };
        let arg = first.arg;
        tried.push(arg);
        // Unswitch `arg` across every loop family testing it, once per family.
        let mut done: Vec<Block> = Vec::new();
        let mut next = Some(first);
        while let Some(cand) = next {
            if clones >= MAX_CLONES {
                break;
            }
            own_switch_tables(f);
            let Some(clone) = unswitch(f, &cand) else { break };
            clones += 1;
            changed = true;
            done.push(cand.header);
            done.push(clone);
            // Prune unreachable arms so each copy collapses into a straight chain.
            for _ in 0..3 {
                let mut ch = crate::run_pass("cfg_simplify", f, cx);
                ch |= crate::run_pass("instcombine", f, cx);
                crate::run_pass("dce", f, cx);
                if !ch {
                    break;
                }
            }
            next = pick(f, Some(arg), &[], &done, max_body, early_exit);
        }
    }
    changed
}

struct Candidate {
    header: Block,
    blocks: Vec<Block>,
    branch_block: Block,
    branch: Inst,
    arg: Value,
    /// Representative branch edge index for each of the two distinct destinations.
    edges: [usize; 2],
    entry: (Inst, usize),
    outs: SmallVec<[OutsideUse; 2]>,
}

struct OutsideUse {
    value: Value,
    /// Post-loop blocks that must carry `value` as a new block parameter.
    cone: SmallVec<[Block; 8]>,
}

fn value_block(f: &Function, blocks_of: &[Block], v: Value) -> Option<Block> {
    match f.value_def(v) {
        ValueDef::Param(b, _) => Some(b),
        ValueDef::Result(i, _) => {
            let b = blocks_of[i.index()];
            b.is_valid().then_some(b)
        }
        ValueDef::Alias(_) => None,
    }
}

fn same_dest(f: &Function, a: BlockCall, b: BlockCall) -> bool {
    a.block == b.block && {
        let (x, y) = (f.list(a.args), f.list(b.args));
        x.len() == y.len() && x.iter().zip(y).all(|(&p, &q)| f.resolve(p) == f.resolve(q))
    }
}

fn pick(
    f: &Function,
    wanted: Option<Value>,
    tried: &[Value],
    done: &[Block],
    max_body: usize,
    early_exit: bool,
) -> Option<Candidate> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let blocks_of = inst_blocks(f);
    'loops: for (idx, l) in li.loops.iter().enumerate().rev() {
        let h = l.header;
        if done.contains(&h) || f.blocks[h.index()].cold {
            continue;
        }
        // Innermost loops only: cloning outer loops hurts size/register pressure without aiding inner vectorization.
        if li.loops.iter().any(|other| other.parent == Some(idx as u32)) {
            continue;
        }
        let size: usize = l.blocks.iter().map(|&b| f.block_insts(b).len()).sum();
        if size > max_body {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // Cloning invoke/landingpad would break unwind-edge pairing.
        for &b in &l.blocks {
            if f.block_insts(b).iter().any(|&i| matches!(*f.inst(i), InstData::LandingPad))
                || f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Invoke { .. }))
            {
                continue 'loops;
            }
        }
        // Require a single entry edge.
        let mut entry: Option<(Inst, usize)> = None;
        for &p in cfg.preds(h) {
            if in_loop.contains(p.index()) {
                continue;
            }
            let Some(t) = f.terminator(p) else { continue };
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block == h && entry.replace((t, e)).is_some() {
                    continue 'loops;
                }
            }
        }
        let Some((et, ee)) = entry else { continue };
        let entry_block = blocks_of[et.index()];
        for &b in &l.blocks {
            if b == h {
                continue;
            }
            let Some(bt) = f.terminator(b) else { continue };
            let (arg, edges) = match *f.inst(bt) {
                InstData::Brif { cond, .. } => (f.resolve(cond), [0, 1]),
                InstData::Switch { arg, table } => {
                    let sw = &f.switches[table.index()];
                    let mut reps: SmallVec<[usize; 4]> = SmallVec::new();
                    for e in 0..sw.cases.len() + 1 {
                        let bc = edge(f, bt, e);
                        if !reps.iter().any(|&r| same_dest(f, bc, edge(f, bt, r))) {
                            reps.push(e);
                            if reps.len() > 2 {
                                break;
                            }
                        }
                    }
                    if reps.len() != 2 {
                        continue;
                    }
                    (f.resolve(arg), [reps[0], reps[1]])
                }
                _ => continue,
            };
            // Diamonds keep all targets in-loop; early-exit allows one outside brif target,
            // cloning the whole loop so zero-trip guards and earlier effects stay intact.
            let mut outside = 0;
            let mut header_edge = false;
            for e in 0..num_edges(f, bt) {
                let dest = edge(f, bt, e).block;
                header_edge |= dest == h;
                outside += usize::from(!in_loop.contains(dest.index()));
            }
            if header_edge {
                continue;
            }
            if (outside != 0) != early_exit {
                continue;
            }
            if early_exit
                && !(outside == 1
                    && matches!(*f.inst(bt), InstData::Brif { .. })
                    && size <= MAX_EARLY_EXIT_BODY
                    && l.blocks.len() <= MAX_EARLY_EXIT_BLOCKS
                    && !l.blocks.iter().any(|&bb| {
                        f.block_insts(bb).iter().any(|&i| f.inst(i).is_call())
                    }))
            {
                continue;
            }
            if const_of(f, arg).is_some() || tried.contains(&arg) || wanted.is_some_and(|v| v != arg) {
                continue;
            }
            let Some(ab) = value_block(f, &blocks_of, arg) else { continue };
            if in_loop.contains(ab.index()) || !dt.dominates(ab, entry_block) {
                continue;
            }
            // Export loop-defined values used after the loop via block parameters.
            let mut outs: SmallVec<[OutsideUse; 2]> = SmallVec::new();
            let mut exported = 0;
            for v in crate::peel::outside_uses(f, &l.blocks, &in_loop) {
                let Some(cone) = export_cone(f, &blocks_of, cfg, dt, &in_loop, v) else { continue 'loops };
                exported += cone.len();
                if exported > MAX_EXPORTED_PARAMS {
                    continue 'loops;
                }
                if cone.iter().any(|&c| {
                    let earlier = outs.iter().filter(|o| o.cone.contains(&c)).count();
                    f.block_params(c).len() + earlier + 1 > MAX_BLOCK_PARAMS
                }) {
                    continue 'loops;
                }
                outs.push(OutsideUse { value: v, cone });
            }
            return Some(Candidate {
                header: h,
                blocks: l.blocks.clone(),
                branch_block: b,
                branch: bt,
                arg,
                edges,
                entry: (et, ee),
                outs,
            });
        }
    }
    None
}

/// Predecessor-closed post-loop blocks that must thread `v` via parameters.
fn export_cone(
    f: &Function,
    blocks_of: &[Block],
    cfg: &Cfg,
    dt: &DomTree,
    in_loop: &BitSet,
    v: Value,
) -> Option<SmallVec<[Block; 8]>> {
    let v = f.resolve(v);
    let def = match f.value_def(v) {
        ValueDef::Param(b, _) => b,
        ValueDef::Result(i, _) => blocks_of[i.index()],
        ValueDef::Alias(_) => return None,
    };
    let uses = |b: Block| {
        let mut used = false;
        for &i in f.block_insts(b) {
            f.for_each_arg(i, |a| used |= f.resolve(a) == v);
        }
        used
    };
    let mut cone: SmallVec<[Block; 8]> = SmallVec::new();
    let mut seen: FxHashMap<Block, ()> = FxHashMap::default();
    let mut work: SmallVec<[Block; 8]> =
        f.layout.iter().copied().filter(|&b| !in_loop.contains(b.index()) && uses(b)).collect();
    while let Some(b) = work.pop() {
        if seen.insert(b, ()).is_some() {
            continue;
        }
        if !dt.dominates(def, b) {
            return None;
        }
        if in_loop.contains(b.index()) {
            continue;
        }
        cone.push(b);
        if cone.len() > MAX_EXPORTED_PARAMS {
            return None;
        }
        for &p in cfg.preds(b) {
            work.push(p);
        }
    }
    Some(cone)
}

/// Adds block parameters across each outside-use cone and threads edges through them.
fn export_outside_uses(f: &mut Function, uses: &[OutsideUse], in_loop: &BitSet) {
    let mut by_block: FxHashMap<Block, SmallVec<[(Value, Value); 2]>> = FxHashMap::default();
    for u in uses {
        for &b in &u.cone {
            let p = f.append_block_param(b, f.value_type(u.value));
            by_block.entry(b).or_default().push((u.value, p));
        }
    }
    for (&b, params) in &by_block {
        for &(v, p) in params {
            let mut m: FxHashMap<Value, Value> = FxHashMap::default();
            m.insert(f.resolve(v), p);
            let insts: SmallVec<[Inst; 8]> = SmallVec::from_slice(f.block_insts(b));
            for i in insts {
                crate::unroll::remap_inst(f, i, &m);
            }
        }
    }
    let layout = f.layout.clone();
    for (&b, params) in &by_block {
        let old = f.block_params(b).len() - params.len();
        for &p in &layout {
            let Some(t) = f.terminator(p) else { continue };
            if !(0..num_edges(f, t)).any(|e| edge(f, t, e).block == b) {
                continue;
            }
            for e in 0..num_edges(f, t) {
                if edge(f, t, e).block != b {
                    continue;
                }
                let mut args: SmallVec<[Value; 8]> =
                    f.list(edge(f, t, e).args).iter().copied().collect();
                debug_assert_eq!(args.len(), old);
                for &(v, _) in params {
                    let pass = if in_loop.contains(p.index()) {
                        f.resolve(v)
                    } else {
                        by_block[&p].iter().find(|&&(w, _)| w == v).map(|&(_, q)| q).expect("cone is predecessor-closed")
                    };
                    args.push(pass);
                }
                let args = f.make_list(&args);
                *edge_mut(f, t, e) = BlockCall { block: b, args };
            }
        }
    }
}

/// Ensures every switch owns its table before in-place edge rewrites or cleanup passes mutate it.
fn own_switch_tables(f: &mut Function) {
    let mut seen = BitSet::new(f.switches.len());
    for bi in 0..f.layout.len() {
        let Some(t) = f.terminator(f.layout[bi]) else { continue };
        let InstData::Switch { arg, table } = *f.inst(t) else { continue };
        if !seen.insert(table.index()) {
            let data = f.switches[table.index()].clone();
            let table = f.create_switch(data);
            f.insts[t.index()] = InstData::Switch { arg, table };
        }
    }
}

fn unswitch(f: &mut Function, c: &Candidate) -> Option<Block> {
    let h = c.header;
    if !c.outs.is_empty() {
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &c.blocks {
            in_loop.insert(b.index());
        }
        export_outside_uses(f, &c.outs, &in_loop);
    }
    let orig = *f.inst(c.branch);
    let target0 = edge(f, c.branch, c.edges[0]);
    let bmap = crate::tagsplit::clone_blocks(f, &c.blocks);
    let hc = bmap[&h];
    let bt_c = f.terminator(bmap[&c.branch_block])?;
    let target1 = edge(f, bt_c, c.edges[1]);
    f.insts[c.branch.index()] = InstData::Jump { dest: target0 };
    f.insts[bt_c.index()] = InstData::Jump { dest: target1 };
    let ph = f.create_block();
    let tys: SmallVec<[Type; 4]> = f.block_params(h).iter().map(|&p| f.value_type(p)).collect();
    let params: SmallVec<[Value; 4]> = tys.iter().map(|&t| f.append_block_param(ph, t)).collect();
    let plist = f.make_list(&params);
    let copy = |f: &Function, bc: BlockCall| if same_dest(f, bc, target0) { h } else { hc };
    let term = match orig {
        InstData::Brif { cond, then_dest, else_dest } => InstData::Brif {
            cond,
            then_dest: BlockCall { block: copy(f, then_dest), args: plist },
            else_dest: BlockCall { block: copy(f, else_dest), args: plist },
        },
        InstData::Switch { arg, table } => {
            let t = f.switches[table.index()].clone();
            let cases = t.cases.iter().map(|&(v, bc)| (v, BlockCall { block: copy(f, bc), args: plist })).collect();
            let default = BlockCall { block: copy(f, t.default), args: plist };
            InstData::Switch { arg, table: f.create_switch(SwitchData { cases, default }) }
        }
        _ => unreachable!(),
    };
    let j = f.make_inst(term, &[]);
    f.append_inst(ph, j);
    edge_mut(f, c.entry.0, c.entry.1).block = ph;
    let pos = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(pos, ph);
    pipe_fast_mark_cfg_dirty();
    Some(hc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, check_buf_kernel, interp_check, parse, run_pass_fn, run_passes_fn};
    use crate::{OptLevel, run_pass, run_passes};
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::verify::{verify_function, verify_module};

    const TO_VECTORIZE: &[&str] = &["loop_unswitch", "cfg_simplify", "instcombine", "dce", "ifconv", "loop_vectorize"];

    const DIAMOND_SRC: &str = "\
func @kernel(i64, i64, i64, i64, i8) local {\n\
block0(buf: i64, n: i64, a: i64, b: i64, sel: i8):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block8\n\
block2:\n  sh = iconst.i64 3\n  off = ishl i, sh\n  brif sel, block3, block4\n\
block3:\n  pa = iadd a, off\n  xa = load.f64 notrap pa\n  jump block5(xa)\n\
block4:\n  pb = iadd b, off\n  xb = load.f64 notrap pb\n  jump block5(xb)\n\
block5(p: f64):\n  z = fconst.f64 0x0\n  iszero = fcmp eq p, z\n  brif iszero, block6, block7\n\
block6:\n  d = fconst.f64 0x3fd8000000000000\n  jump block9(d)\n\
block7:\n  sq = fmul p, p\n  jump block9(sq)\n\
block8: return\n\
block9(v: f64):\n  pd = iadd buf, off\n  store notrap v, pd\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\n}\n";

    fn f64_buf(n: usize, elem: impl Fn(usize) -> f64) -> Vec<u8> {
        (0..n).flat_map(|i| elem(i).to_le_bytes()).collect()
    }

    fn f32_buf(n: usize, elem: impl Fn(usize) -> f32) -> Vec<u8> {
        (0..n).flat_map(|i| elem(i).to_le_bytes()).collect()
    }

    fn has_vec_fmul(m: &Module) -> bool {
        let f = body(m, "kernel");
        f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::VBinary { op: BinaryOp::Fmul, .. }))
    }

    fn count_vec_loops(m: &Module, by_v128_store: bool) -> usize {
        let f = body(m, "kernel");
        f.layout
            .iter()
            .filter(|&&b| {
                f.successors(b).contains(&b)
                    && f.block_insts(b).iter().any(|&i| {
                        if by_v128_store {
                            matches!(*f.inst(i), InstData::Store { value, .. } if f.value_type(value) == Type::V128)
                        } else {
                            matches!(*f.inst(i), InstData::VBinary { op: BinaryOp::Fmul, shape: VecShape::F64x2, .. })
                        }
                    })
            })
            .count()
    }

    fn check_diamond_grid(orig: &Module, opt: &Module) {
        let buf = f64_buf(32, |j| j as f64 * 0.25 - 2.0);
        let a = f64_buf(32, |j| 1.5 - j as f64 * 0.125);
        let b = f64_buf(32, |j| (j % 5) as f64 - 1.0);
        for sel in [0i8, 1, 2] {
            for n in [0i64, 1, 2, 3, 4, 7, 8, 9, 16, 17, 31, 32] {
                check_buf_kernel(orig, opt, "kernel", &[&buf, &a, &b], |p| {
                    vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::u64(p[2]), Val::i8(sel)]
                });
            }
        }
    }

    #[test]
    fn invariant_brif_and_switch_unswitch_and_vectorize() {
        let (_, plain) = run_passes_fn(DIAMOND_SRC, "kernel", &TO_VECTORIZE[1..], OptLevel::O2);
        assert!(!has_vec_fmul(&plain));

        let sw_src = DIAMOND_SRC.replace("  brif sel, block3, block4\n", "  switch sel, block4 [0: block3]\n");
        for src in [DIAMOND_SRC, sw_src.as_str()] {
            let (orig, opt) = run_passes_fn(src, "kernel", TO_VECTORIZE, OptLevel::O2);
            assert!(has_vec_fmul(&opt));
            check_diamond_grid(&orig, &opt);
        }

        // Unswitching alone moves the single `sel` test to the preheader before two loop headers.
        let (_, uns, changed) = run_pass_fn(DIAMOND_SRC, "kernel", "loop_unswitch", OptLevel::O2);
        assert!(changed);
        let f = body(&uns, "kernel");
        let entry = f.entry_block().unwrap();
        let sel = f.block_params(entry)[4];
        let tests: Vec<Inst> = f
            .layout_insts()
            .filter_map(|(_, i)| matches!(*f.inst(i), InstData::Brif { cond, .. } if f.resolve(cond) == sel).then_some(i))
            .collect();
        assert_eq!(tests.len(), 1);
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(tests[0]) else { unreachable!() };
        assert_ne!(then_dest.block, else_dest.block);
        let pb = f.layout.iter().copied().find(|&b| f.block_insts(b).contains(&tests[0])).unwrap();
        let ana = analyses_loops(f);
        assert!(pb == entry || ana.cfg.preds(pb) == [entry]);
        assert!([then_dest.block, else_dest.block].iter().all(|&s| ana.li().loops.iter().any(|l| l.header == s)));
    }

    #[test]
    fn refused_loops_are_not_unswitched() {
        // 1. Varying branch.
        let varying = DIAMOND_SRC.replace("  brif sel, block3, block4\n", "  odd = icmp eq i, zero\n  brif odd, block3, block4\n");
        assert!(!run_pass_fn(&varying, "kernel", "loop_unswitch", OptLevel::O2).2);

        // 2. Loop containing invoke / landingpad.
        let with_invoke = "\
unwind\ndecl @opaque(i64) -> i64 import\ndecl @_Unwind_Resume(i64) import cold\n\
func @kernel(i64, i8) -> i64 export {\n\
block0(n: i64, sel: i8):\n  z = iconst.i64 0\n  jump block1(z)\n\
block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block6\n\
block2: brif sel, block3, block4\n\
block3:\n  r = call @opaque(i)\n  invoke block4, unwind block5\n\
block4:\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni)\n\
block5: cold\n  e = landingpad\n  call @_Unwind_Resume(e)\n  trap 1\n\
block6: return i\n}\n";
        assert!(!run_pass_fn(with_invoke, "kernel", "loop_unswitch", OptLevel::O2).2);

        // 3. Outer loop guarding an inner loop.
        let outer = "\
func @kernel(i64, i64, i64, i64) -> i64 local {\n\
block0(out: i64, n: i64, v: i64, m: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  sh = iconst.i64 3\n  empty = icmp eq m, zero\n  jump block1(zero)\n\
block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block6\n\
block2:\n  z = fconst.f64 0x0\n  brif empty, block5(z), block3\n\
block3: jump block4(zero, z)\n\
block4(j: i64, acc: f64):\n  off = ishl j, sh\n  pv = iadd v, off\n  x = load.f64 notrap pv\n  s = fadd acc, x\n  nj = iadd j, one\n  done = icmp eq nj, m\n  brif done, block5(s), block4(nj, s)\n\
block5(sum: f64):\n  ooff = ishl i, sh\n  po = iadd out, ooff\n  store notrap sum, po\n  ni = iadd i, one\n  jump block1(ni)\n\
block6: return i\n}\n";
        let (orig, opt, changed) = run_pass_fn(outer, "kernel", "loop_unswitch", OptLevel::O3);
        assert!(!changed);
        assert_eq!(analyses_loops(body(&opt, "kernel")).li().loops.len(), 2);
        let (obuf, vbuf) = (f64_buf(8, |j| (j + 1) as f64 * 0.25), f64_buf(8, |j| (j + 5) as f64 * 0.25));
        for n in [0i64, 1, 4] {
            for m in [0i64, 1, 4] {
                check_buf_kernel(&orig, &opt, "kernel", &[&obuf, &vbuf], |p| {
                    vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::i64(m)]
                });
            }
        }
    }

    #[test]
    fn multi_selector_families_unswitch_and_vectorize() {
        // Two independent f64 selectors -> 4 vectorized loops.
        let src2 = "\
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {\n\
block0(buf: i64, n: i64, a: i64, b: i64, c: i64, d: i64, s1: i8, s2: i8):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block12\n\
block2:\n  sh = iconst.i64 3\n  off = ishl i, sh\n  brif s1, block3, block4\n\
block3:\n  pa = iadd a, off\n  xa = load.f64 notrap pa\n  jump block5(xa)\n\
block4:\n  pb = iadd b, off\n  xb = load.f64 notrap pb\n  jump block5(xb)\n\
block5(p: f64): brif s2, block6, block7\n\
block6:\n  pc = iadd c, off\n  ya = load.f64 notrap pc\n  jump block8(ya)\n\
block7:\n  pd = iadd d, off\n  yb = load.f64 notrap pd\n  jump block8(yb)\n\
block8(q: f64):\n  z = fconst.f64 0x0\n  iszero = fcmp eq p, z\n  brif iszero, block9, block10\n\
block9:\n  k = fconst.f64 0x3fd8000000000000\n  jump block11(k)\n\
block10:\n  diff = fsub q, p\n  m = fmul p, diff\n  r = fadd p, m\n  jump block11(r)\n\
block11(v: f64):\n  pbuf = iadd buf, off\n  store notrap v, pbuf\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\n\
block12: return\n}\n";
        let (orig, opt) = run_passes_fn(src2, "kernel", crate::pipeline_late(OptLevel::O2), OptLevel::O2);
        assert_eq!(count_vec_loops(&opt, false), 4);
        let bufs: Vec<Vec<u8>> = (0..5).map(|k| f64_buf(32, |j| (j % (k + 3)) as f64 * 0.25 - 1.0)).collect();
        let refs: Vec<&[u8]> = bufs.iter().map(Vec::as_slice).collect();
        for s1 in [0i8, 1] {
            for s2 in [0i8, 1] {
                for n in [0i64, 1, 3, 8, 17, 32] {
                    check_buf_kernel(&orig, &opt, "kernel", &refs, |p| {
                        vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::u64(p[2]), Val::u64(p[3]), Val::u64(p[4]), Val::i8(s1), Val::i8(s2)]
                    });
                }
            }
        }

        // Three independent f32 selectors -> 8 vectorized loops.
        let src3 = "\
func @kernel(i64, i64, i64, i64, i64, i8, i8, i8) local {\n\
block0(buf: i64, n: i64, a: i64, b: i64, c: i64, s1: i8, s2: i8, s3: i8):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block12\n\
block2:\n  sh = iconst.i64 2\n  off = ishl i, sh\n  brif s1, block3, block4\n\
block3:\n  pa = iadd a, off\n  va = load.f32 notrap pa\n  jump block5(va)\n\
block4:\n  ka = fconst.f32 0x3f800000\n  jump block5(ka)\n\
block5(x: f32): brif s2, block6, block7\n\
block6:\n  pb = iadd b, off\n  vb = load.f32 notrap pb\n  jump block8(vb)\n\
block7:\n  kb = fconst.f32 0x40000000\n  jump block8(kb)\n\
block8(y: f32): brif s3, block9, block10\n\
block9:\n  pc = iadd c, off\n  vc = load.f32 notrap pc\n  jump block11(vc)\n\
block10:\n  kc = fconst.f32 0x40400000\n  jump block11(kc)\n\
block11(z: f32):\n  m = fmul x, y\n  r = fadd m, z\n  pd = iadd buf, off\n  store notrap r, pd\n  one = iconst.i64 1\n  ni = iadd i, one\n  jump block1(ni)\n\
block12: return\n}\n";
        let (orig3, opt3) = run_passes_fn(src3, "kernel", crate::pipeline_late(OptLevel::O2), OptLevel::O2);
        assert_eq!(count_vec_loops(&opt3, true), 8);
        let b3: Vec<Vec<u8>> = (0..4).map(|k| f32_buf(16, |j| ((j + k) % 11) as f32 * 0.25 - 1.0)).collect();
        let r3: Vec<&[u8]> = b3.iter().map(Vec::as_slice).collect();
        for s1 in [0i8, 1] {
            for s2 in [0i8, 1] {
                for s3 in [0i8, 1] {
                    for n in [0i64, 1, 4, 7, 16] {
                        check_buf_kernel(&orig3, &opt3, "kernel", &r3, |p| {
                            vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::u64(p[2]), Val::u64(p[3]), Val::i8(s1), Val::i8(s2), Val::i8(s3)]
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn invariant_early_exit_and_budget_isolation() {
        let base = "\
data @mem local data align 8 zero 8\n\
func @kernel(i64, i64, i8) -> i64 export {\n\
block0(n: i64, limit: i64, sel: i8):\n  p = symbol_addr @mem\n  zero = iconst.i64 0\n  store notrap zero, p\n  jump block1(zero)\n\
block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block5\n\
block2:\n  ok = icmp ult i, limit\n  brif ok, block3, block6\n\
block3:\n  old = load.i64 notrap p\n  one = iconst.i64 1\n  updated = iadd old, one\n  store notrap updated, p\n  brif sel, block4, block5\n\
block4:\n  four = iconst.i64 4\n  after = iadd updated, four\n  store notrap after, p\n  next = iadd i, one\n  jump block1(next)\n\
block5: return i\n\
block6: cold trap 0\n}\n";
        for inverted in [false, true] {
            let src = if inverted { base.replace("brif sel, block4, block5", "brif sel, block5, block4") } else { base.to_owned() };
            let mut orig = parse(&src);
            orig.decls.x86_64 = true;
            let mut opt = orig.clone();
            let id = opt.decls.func_by_name("kernel").unwrap();
            let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
            assert!(run(opt.bodies[id.index()].as_mut().unwrap(), &cx));
            verify_module(&opt).unwrap();
            let f = body(&opt, "kernel");
            let ana = analyses_loops(f);
            assert_eq!(ana.li().loops.len(), 1);
            let sel = f.block_params(f.entry_block().unwrap())[2];
            assert!(ana.li().loops[0].blocks.iter().all(|&b| {
                !f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Brif { cond, .. } if f.resolve(cond) == sel))
            }));
            let mut traps = 0;
            for n in [0i64, 1, 2, 7, 16] {
                for limit in [0i64, 1, 2, 7, 16] {
                    for s in [0i8, 1, 2] {
                        let args = [Val::i64(n), Val::i64(limit), Val::i8(s)];
                        let (before, after) = (run_outcome(&orig, id, &args, 100_000), run_outcome(&opt, id, &args, 100_000));
                        traps += usize::from(before.result.is_err());
                        check_refines(&before, &after).unwrap_or_else(|e| panic!("args={args:?} inv={inverted}: {e}"));
                        assert_eq!((before.result, before.data), (after.result, after.data));
                    }
                }
            }
            assert!(traps > 0);
        }

        // Three early-exit loops ahead of a diamond do not displace diamond vectorization.
        let mut src = DIAMOND_SRC
            .replace("func @kernel(i64, i64, i64, i64, i8)", "func @kernel(i64, i64, i64, i64, i8, i8, i8, i8, i8)")
            .replace("b: i64, sel: i8):", "b: i64, sel: i8, e0: i8, e1: i8, e2: i8, mode: i8):")
            .replace("  jump block1(zero)", "  switch mode, block1(zero) [0: block_early0(zero), 1: block_early1(zero), 2: block_early2(zero)]");
        let tail: String = (0..3)
            .map(|k| format!(
                "block_early{k}(j{k}: i64):\n  go{k} = icmp ult j{k}, n\n  brif go{k}, block_test{k}, block8\n\
                 block_test{k}: brif e{k}, block_step{k}, block8\n\
                 block_step{k}:\n  v{k} = load.i64 notrap buf\n  one{k} = iconst.i64 1\n  sum{k} = iadd v{k}, one{k}\n  store notrap sum{k}, buf\n  next{k} = iadd j{k}, one{k}\n  jump block_early{k}(next{k})\n"
            ))
            .collect();
        src.insert_str(src.rfind('}').unwrap(), &tail);
        let mut orig = parse(&src);
        orig.decls.x86_64 = true;
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("kernel").unwrap();
        let cx = PassCtx { decls: &opt.decls, level: OptLevel::O3, attrs: None };
        run_passes(TO_VECTORIZE, opt.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&opt).unwrap();
        assert!(has_vec_fmul(&opt));
        let f = body(&opt, "kernel");
        let sels = &f.block_params(f.entry_block().unwrap())[5..8];
        for lp in &analyses_loops(f).li().loops {
            assert!(lp.blocks.iter().all(|&b| {
                !f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Brif { cond, .. } if sels.contains(&f.resolve(cond))))
            }));
        }
        let (buf, a, b) = (f64_buf(32, |j| j as f64 * 0.25 - 2.0), f64_buf(32, |j| 1.5 - j as f64 * 0.125), f64_buf(32, |j| (j % 5) as f64 - 1.0));
        for n in [0i64, 1, 7, 16, 32] {
            for sel in [0i8, 1, 2] {
                for mode in [0i8, 1, 2, 3] {
                    check_buf_kernel(&orig, &opt, "kernel", &[&buf, &a, &b], |p| {
                        vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::u64(p[2]), Val::i8(sel), Val::i8(sel), Val::i8(sel), Val::i8(sel), Val::i8(mode)]
                    });
                }
            }
        }
    }

    #[test]
    fn sample_lerp_f32_vectorizes_four_families_and_preserves_partial_writes() {
        let src = "\
decl @panic_bounds(i64, i64) import cold noreturn\n\
func @kernel(i64, i64, i64, i64, i64, i64, i8, i8) local {\n\
block0(buf: i64, n: i64, a: i64, na: i64, b: i64, nb: i64, s1: i8, s2: i8):\n  sh = iconst.i64 2\n  bytes = ishl n, sh\n  end = iadd buf, bytes\n  zero = iconst.i64 0\n  jump block1(buf, zero)\n\
block1(p: i64, i: i64):\n  pnn = nonnull.i64 p\n  done = icmp eq end, pnn\n  brif done, block20, block2\n\
block2:\n  four = iconst.i64 4\n  pnext = iadd pnn, four\n  one = iconst.i64 1\n  inext = iadd i, one\n  al = load.f32 notrap p\n  off = ishl i, sh\n  brif s1, block3, block4\n\
block3:\n  oka = icmp ult i, na\n  brif oka, block5, block6\n\
block5:\n  pa = iadd a, off\n  xa = load.f32 notrap pa\n  jump block7(xa)\n\
block4:\n  ka = fconst.f32 0x40000000\n  jump block7(ka)\n\
block6: cold\n  call @panic_bounds(i, na)\n  trap 1\n\
block7(x: f32): brif s2, block8, block9\n\
block8:\n  okb = icmp ult i, nb\n  brif okb, block10, block11\n\
block10:\n  pb = iadd b, off\n  yb = load.f32 notrap pb\n  jump block12(yb)\n\
block9:\n  kb = fconst.f32 0x40800000\n  jump block12(kb)\n\
block11: cold\n  call @panic_bounds(i, nb)\n  trap 1\n\
block12(y: f32):\n  z = fconst.f32 0x0\n  a0 = fcmp eq al, z\n  brif a0, block17(x), block14\n\
block14:\n  f1 = fconst.f32 0x3f800000\n  a1 = fcmp eq al, f1\n  brif a1, block17(y), block16\n\
block16:\n  diff = fsub y, x\n  m = fmul al, diff\n  r = fadd x, m\n  jump block17(r)\n\
block17(v: f32):\n  store notrap v, p\n  jump block1(pnext, inext)\n\
block20: return\n}\n";
        let (fbuf, fa, fb) = (f32_buf(32, |j| [0.0, 0.5, 1.0, 0.25][j % 4]), f32_buf(32, |_| 2.0), f32_buf(32, |_| 4.0));
        for level in [OptLevel::O2, OptLevel::O3] {
            let (orig, opt) = run_passes_fn(src, "kernel", crate::pipeline_late(level), level);
            assert_eq!(count_vec_loops(&opt, true), 4);
            for s1 in [0i8, 1] {
                for s2 in [0i8, 1] {
                    for (n, na, nb) in [(0, 0, 0), (3, 3, 2), (3, 2, 3), (8, 8, 8), (11, 11, 9), (16, 16, 16)] {
                        check_buf_kernel(&orig, &opt, "kernel", &[&fbuf, &fa, &fb], |p| {
                            vec![Val::u64(p[0]), Val::i64(n), Val::u64(p[1]), Val::i64(na), Val::u64(p[2]), Val::i64(nb), Val::i8(s1), Val::i8(s2)]
                        });
                    }
                }
            }
        }
    }

    #[test]
    fn exit_block_parameter_limit_is_respected() {
        const LIMIT: usize = u16::MAX as usize + 1;
        for (exported, extra, unswitched) in
            [(1, LIMIT, false), (1, LIMIT - 1, true), (2, LIMIT - 1, false), (2, LIMIT - 2, true)]
        {
            let exit_ret = if exported == 1 { "  return i\n" } else { "  u = iadd i, t\n  return u\n" };
            let src = format!(
                "func @kernel(i64, i8) -> i64 local {{\n\
                 block0(n: i64, sel: i8):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
                 block1(i: i64):\n  t = iadd i, n\n  go = icmp ult i, n\n  brif go, block2, block5\n\
                 block2: brif sel, block3, block4\n\
                 block3: jump block4\n\
                 block4:\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\n\
                 block5:\n{exit_ret}}}\n"
            );
            let mut m = parse(&src);
            let k = m.decls.func_by_name("kernel").unwrap();
            let f = m.bodies[k.index()].as_mut().unwrap();
            let n = f.block_params(f.entry_block().unwrap())[0];
            let exit = f.layout.iter().copied().find(|&b| f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Return { .. }))).unwrap();
            for _ in 0..extra {
                f.append_block_param(exit, f.value_type(n));
            }
            let args = f.make_list(&vec![n; extra]);
            for b in f.layout.clone() {
                if let Some(t) = f.terminator(b) {
                    for e in 0..num_edges(f, t) {
                        if edge(f, t, e).block == exit {
                            edge_mut(f, t, e).args = args;
                        }
                    }
                }
            }
            verify_module(&m).unwrap();
            let cx = PassCtx { decls: &m.decls, level: OptLevel::O2, attrs: None };
            let f = m.bodies[k.index()].as_mut().unwrap();
            assert_eq!(run_pass("loop_unswitch", f, &cx), unswitched);
            verify_function(f, Some(cx.decls)).unwrap();
            if !unswitched {
                assert_eq!(f.block_params(exit).len(), extra);
            }
            assert_eq!(analyses_loops(f).li().loops.len(), if unswitched { 2 } else { 1 });
        }
    }

    #[test]
    fn shared_switch_tables_stay_independent() {
        let run_shared = |src: &str| -> Module {
            let mut orig = parse(src);
            let k = orig.decls.func_by_name("kernel").unwrap();
            let f = orig.bodies[k.index()].as_mut().unwrap();
            let sws: Vec<Inst> = f.layout_insts().filter_map(|(_, i)| matches!(*f.inst(i), InstData::Switch { .. }).then_some(i)).collect();
            assert_eq!(sws.len(), 2);
            let InstData::Switch { table, .. } = *f.inst(sws[0]) else { unreachable!() };
            let InstData::Switch { arg, .. } = *f.inst(sws[1]) else { unreachable!() };
            f.insts[sws[1].index()] = InstData::Switch { arg, table };
            verify_module(&orig).unwrap();
            let mut opt = orig.clone();
            let cx = PassCtx { decls: &opt.decls, level: OptLevel::O2, attrs: None };
            assert!(run_pass("loop_unswitch", opt.bodies[k.index()].as_mut().unwrap(), &cx));
            verify_module(&opt).unwrap();
            let f = body(&opt, "kernel");
            let mut tables: Vec<usize> = f
                .layout
                .iter()
                .filter_map(|&b| f.terminator(b))
                .filter_map(|t| match *f.inst(t) { InstData::Switch { table, .. } => Some(table.index()), _ => None })
                .collect();
            let n = tables.len();
            tables.sort_unstable();
            tables.dedup();
            assert_eq!(tables.len(), n);
            let cases: Vec<Vec<Val>> = [0i8, 1, 2]
                .into_iter()
                .flat_map(|sel| [0i64, 1, 2, 3, 4, 5, 8, 200, 300].into_iter().map(move |n| vec![Val::i64(n), Val::i8(sel)]))
                .collect();
            interp_check(&orig, &opt, "kernel", &cases);
            opt
        };

        // 1. Two loop switches sharing a table export `i` once per switch.
        run_shared(
            "func @kernel(i64, i8) -> i64 export {\n\
             block0(n: i64, sel: i8):\n  zero = iconst.i64 0\n  jump block1(zero)\n\
             block1(i: i64):\n  go = icmp ult i, n\n  brif go, block2, block6\n\
             block2: brif sel, block3, block4\n\
             block3: switch i, block5 [3: block6]\n\
             block4:\n  one4 = iconst.i64 1\n  j = iadd i, one4\n  switch j, block5 [3: block6]\n\
             block5:\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next)\n\
             block6: return i\n}\n",
        );

        // 2. Latch sharing entry switch table leaves preheader outside both loops.
        let opt = run_shared(
            "data @mem local data align 8 zero 16\n\
             func @kernel(i64, i8) -> i64 export {\n\
             block0(n: i64, sel: i8):\n  p = symbol_addr @mem\n  zero = iconst.i64 0\n  store notrap zero, p\n  store notrap zero, p+8\n  limit = iconst.i64 100\n  big = icmp ugt n, limit\n  switch big, block5 [0: block1]\n\
             block1:\n  i = load.i64 notrap p\n  go = icmp ult i, n\n  brif go, block2, block5\n\
             block2: brif sel, block3, block4\n\
             block3:\n  a = load.i64 notrap p+8\n  three = iconst.i64 3\n  b = iadd a, three\n  store notrap b, p+8\n  jump block4\n\
             block4:\n  one = iconst.i64 1\n  next = iadd i, one\n  store notrap next, p\n  c = load.i64 notrap p+8\n  d = iadd c, one\n  store notrap d, p+8\n  done = icmp uge next, n\n  switch done, block5 [0: block1]\n\
             block5:\n  r = load.i64 notrap p+8\n  return r\n}\n",
        );
        let f = body(&opt, "kernel");
        let sel = f.block_params(f.entry_block().unwrap())[1];
        let phs: Vec<Block> = f
            .layout
            .iter()
            .copied()
            .filter(|&b| f.terminator(b).is_some_and(|t| matches!(*f.inst(t), InstData::Brif { cond, .. } if f.resolve(cond) == sel)))
            .collect();
        assert_eq!(phs.len(), 1);
        let into_ph = f.layout.iter().filter_map(|&b| f.terminator(b)).filter(|&t| (0..num_edges(f, t)).any(|e| edge(f, t, e).block == phs[0])).count();
        assert_eq!(into_ph, 1);
        let ana = analyses_loops(f);
        assert_eq!(ana.li().loops.len(), 2);
        assert!(ana.li().loops.iter().all(|l| !l.blocks.contains(&phs[0])));

        // 3 & 4. Covered default (reachable & unreachable copy) and narrowed uext.i64 switch.
        let early_late = |select: &str, cases: &str| {
            format!(
                "func @kernel(i64, i8) -> i64 export {{\n\
                 block0(n: i64, sel: i8):\n  zero = iconst.i64 0\n  jump block1(zero, zero)\n\
                 block1(i: i64, acc: i64):\n  go = icmp ult i, n\n  brif go, block2, block11\n\
                 block2: brif sel, block3, block4\n\
                 block3: jump block4\n\
                 block4:\n  two = iconst.i64 2\n  early = icmp ult i, two\n  brif early, block5, block6\n\
                 block5:\n{select}\n  switch s, block9 [{cases}]\n\
                 block6: switch n, block9 [{cases}]\n\
                 block7:\n  k7 = iconst.i64 1\n  jump block10(k7)\n\
                 block8:\n  k8 = iconst.i64 10\n  jump block10(k8)\n\
                 block9:\n  k9 = iconst.i64 100\n  jump block10(k9)\n\
                 block10(add: i64):\n  acc2 = iadd acc, add\n  one = iconst.i64 1\n  next = iadd i, one\n  jump block1(next, acc2)\n\
                 block11: return acc\n}}\n"
            )
        };
        let covered = early_late("  mask = iconst.i64 1\n  s = band i, mask", "0: block7, 1: block8");
        let by_sel = covered.replace("block2: brif sel, block3, block4\n", "block2: brif sel, block6, block5\n");
        let narrowed = early_late("  s = uext.i64 sel", "0: block7, 300: block8");
        for src in [covered, by_sel, narrowed] {
            run_shared(&src);
        }
    }

    #[test]
    fn inner_loop_inside_outer_loop_still_unswitches_and_vectorizes() {
        let src = "\
func @kernel(i64, i64, i64, i64, i8) local {\n\
block0(buf: i64, rows: i64, cols: i64, a: i64, sel: i8):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  sh = iconst.i64 2\n  jump block1(zero)\n\
block1(r: i64):\n  rgo = icmp ult r, rows\n  brif rgo, block2, block8\n\
block2:\n  row_elems = imul r, cols\n  row_bytes = ishl row_elems, sh\n  row_ptr = iadd buf, row_bytes\n  jump block3(zero)\n\
block3(c: i64):\n  cgo = icmp ult c, cols\n  brif cgo, block4, block7\n\
block4:\n  off = ishl c, sh\n  brif sel, block5, block6\n\
block5:\n  pa = iadd a, off\n  va = load.f32 notrap pa\n  jump block9(va)\n\
block6:\n  ka = fconst.f32 0x3f800000\n  jump block9(ka)\n\
block9(x: f32):\n  pd = iadd row_ptr, off\n  prev = load.f32 notrap pd\n  sum = fadd prev, x\n  store notrap sum, pd\n  nc = iadd c, one\n  jump block3(nc)\n\
block7:\n  nr = iadd r, one\n  jump block1(nr)\n\
block8: return\n}\n";
        let (_, uns, _) = run_pass_fn(src, "kernel", "loop_unswitch", OptLevel::O2);
        assert_eq!(analyses_loops(body(&uns, "kernel")).li().loops.len(), 3);
        let (orig, opt) = run_passes_fn(src, "kernel", crate::pipeline_late(OptLevel::O2), OptLevel::O2);
        assert_eq!(count_vec_loops(&opt, true), 2);
        let (buf, a) = (f32_buf(64, |j| (j % 7) as f32 * 0.5 + 0.25), f32_buf(64, |j| ((j + 3) % 7) as f32 * 0.5 + 0.25));
        for sel in [0i8, 1] {
            for rows in [0i64, 1, 3] {
                for cols in [0i64, 1, 4, 8] {
                    check_buf_kernel(&orig, &opt, "kernel", &[&buf, &a], |p| {
                        vec![Val::u64(p[0]), Val::i64(rows), Val::i64(cols), Val::u64(p[1]), Val::i8(sel)]
                    });
                }
            }
        }
    }
}
