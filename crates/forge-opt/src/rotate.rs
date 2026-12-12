//! Loop rotation for loops whose test is decided on entry.
//!
//! ```text
//! p: jump h(0)                         p: jump h(0)
//! h(i): c = icmp slt i, 50             h(i): jump b
//!       brif c, b, exit(i)      =>     b: ...body...
//! b: ...body...                           i2 = i + 1
//!    i2 = i + 1                           c' = icmp slt i2, 50
//!    jump h(i2)                           brif c', h(i2), exit(i2)
//! ```
//! A `while` loop tests before its first iteration. When the test (a chain
//! of small pure blocks, each leaving the loop on one side: `i < 50 &&
//! tr + ti <= 4.0`) folds to "stay" with the values the loop is entered
//! with, or the loop is entered only on the side of a branch where the same
//! comparison of the same values stays (a copy of the test in front of the
//! loop, as `promote` makes), it moves to the end of the loop's single
//! latch, applied to the values of the next iteration. The first evaluation of the test is gone
//! and the loop has its test at the bottom without the entry jumping over
//! the body to reach it.
//!
//! Requirements: the loop is left only from the test chain, has one latch
//! ending in a plain jump, and the body uses no instruction of the chain
//! (it may use the header's params, which stay). Uses of the chain's values
//! past the loop become the latch's values: the exits are now only reached
//! through the copy of the test.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::fold;
use crate::util::*;

/// Test blocks rotated at once.
const MAX_CHAIN: usize = 3;
/// Instructions in the test chain.
const MAX_CHAIN_INSTS: usize = 12;
const MAX_ROUNDS: usize = 8;

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    let mut skip: Vec<Block> = Vec::new();
    for _ in 0..MAX_ROUNDS {
        if !rotate_one(f, &mut skip) {
            break;
        }
        changed = true;
    }
    for _ in 0..MAX_ROUNDS {
        if !rotate_trivial_nested_brif(f) {
            break;
        }
        changed = true;
    }
    changed
}

type Known = SmallVec<[(Value, Type, u128); 12]>;

/// Constant value of `v` on an entry edge: params of `h` are the entry
/// args, chain instructions are looked up in `known`.
fn entry_const(f: &Function, h: Block, entry_args: &[Value], known: &Known, v: Value) -> Option<(Type, u128)> {
    let v = f.resolve(v);
    if let Some(&(_, t, c)) = known.iter().find(|&&(k, _, _)| k == v) {
        return Some((t, c));
    }
    match f.values[v.index()].def {
        ValueDef::Param(pb, i) if pb == h => const_of(f, f.resolve(*entry_args.get(i as usize)?)),
        ValueDef::Param(..) => None,
        _ => const_of(f, v),
    }
}

fn fold_inst(f: &Function, i: Inst, get: &dyn Fn(Value) -> Option<(Type, u128)>) -> Option<(Type, u128)> {
    let rty = f.value_type(f.first_result(i));
    match *f.inst(i) {
        InstData::Iconst { .. } | InstData::Fconst { .. } => const_of(f, f.first_result(i)),
        InstData::Unary { op, ty, arg } => {
            let (at, x) = get(arg)?;
            Some((ty, fold::unary(op, at, ty, x)?))
        }
        InstData::Binary { op, args: [x, y] } => {
            let (_, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::binary(op, rty, a, b)?))
        }
        InstData::Icmp { cc, args: [x, y] } => {
            let (t, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::icmp(cc, t, a, b) as u128))
        }
        InstData::Fcmp { cc, args: [x, y] } => {
            let (t, a) = get(x)?;
            let (_, b) = get(y)?;
            Some((rty, fold::fcmp(cc, t, a, b) as u128))
        }
        InstData::Select { cond, args: [x, y] } => {
            let (_, c) = get(cond)?;
            get(if c != 0 { x } else { y })
        }
        _ => None,
    }
}

/// The test chain from `h` on which every test is decided to stay in the
/// loop when entered with `entry_args`: the blocks and, for each, whether
/// its `then` edge stays.
fn decided_chain(
    f: &Function,
    cfg: &forge_ir::analysis::Cfg,
    in_loop: &BitSet,
    h: Block,
    entry_args: &[Value],
    guards: [Option<(Value, bool)>; 2],
) -> SmallVec<[(Block, bool); 3]> {
    let mut chain: SmallVec<[(Block, bool); 3]> = SmallVec::new();
    let mut known: Known = SmallVec::new();
    let mut ninsts = 0;
    let mut cur = h;
    loop {
        let insts = f.block_insts(cur);
        let Some((&term, body)) = insts.split_last() else { break };
        ninsts += body.len();
        if ninsts > MAX_CHAIN_INSTS || !body.iter().all(|&i| f.inst(i).is_pure() && f.num_results(i) == 1) {
            break;
        }
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { break };
        let (tin, ein) = (in_loop.contains(then_dest.block.index()), in_loop.contains(else_dest.block.index()));
        if tin == ein {
            break;
        }
        for &i in body {
            let c = fold_inst(f, i, &|v| entry_const(f, h, entry_args, &known, v));
            if let Some((t, c)) = c {
                known.push((f.first_result(i), t, c));
            }
        }
        let c = entry_const(f, h, entry_args, &known, cond).map(|(_, c)| c != 0);
        let Some(c) = c.or_else(|| {
            if cur == h {
                guards.into_iter().flatten().find_map(|g| guarded(f, h, entry_args, cond, g))
            } else {
                None
            }
        }) else {
            break;
        };
        if c != tin {
            break;
        }
        let stay = if tin { then_dest } else { else_dest };
        let s = stay.block;
        if s == h || s == cur || chain.iter().any(|&(x, _)| x == s) || cfg.preds(s) != [cur] {
            break;
        }
        chain.push((cur, tin));
        if chain.len() < MAX_CHAIN && stay.args.is_empty() && f.block_params(s).is_empty() {
            cur = s;
        } else {
            break;
        }
    }
    chain
}

/// The value of the header's test `cond` on entry with `entry_args`, when
/// the block entering the loop is reached only on one side of a branch on
/// `guard` (its condition, and whether that side is where it holds), and
/// `cond` compares what the guard compared: the same `icmp` of the same
/// values, the header's params being the entry's arguments.
fn guarded(f: &Function, h: Block, entry_args: &[Value], cond: Value, (g, side): (Value, bool)) -> Option<bool> {
    let ValueDef::Result(i, 0) = f.values[f.resolve(cond).index()].def else { return None };
    let ValueDef::Result(gi, 0) = f.values[f.resolve(g).index()].def else { return None };
    let (&InstData::Icmp { cc, args }, &InstData::Icmp { cc: gcc, args: gargs }) = (f.inst(i), f.inst(gi)) else { return None };
    if !f.block_insts(h).contains(&i) {
        return None;
    }
    let on_entry = |v: Value| match f.values[f.resolve(v).index()].def {
        ValueDef::Param(pb, k) if pb == h => entry_args.get(k as usize).map(|&a| f.resolve(a)),
        ValueDef::Result(d, _) if f.block_insts(h).contains(&d) => None,
        _ => Some(f.resolve(v)),
    };
    let same = |a: Value, ga: Value| {
        let ga = f.resolve(ga);
        let ae = on_entry(a);
        if ae == Some(ga) {
            return true;
        }
        let cmp_a = ae.unwrap_or(a);
        let Some(c) = iconst_of(f, cmp_a) else { return false };
        iconst_of(f, ga) == Some(c) && f.value_type(cmp_a) == f.value_type(ga)
    };
    if same(args[0], gargs[0]) && same(args[1], gargs[1]) {
        if cc == gcc {
            return Some(side);
        }
        if cc == gcc.inverse() {
            return Some(!side);
        }
    }
    if same(args[0], gargs[1]) && same(args[1], gargs[0]) {
        let scc = gcc.swap();
        if cc == scc {
            return Some(side);
        }
        if cc == scc.inverse() {
            return Some(!side);
        }
    }
    None
}

/// The condition of the branch that alone leads to `p`, and whether `p`
/// is where it holds.
fn guard_of(f: &Function, cfg: &forge_ir::analysis::Cfg, p: Block) -> Option<(Value, bool)> {
    let &[g] = cfg.preds(p) else { return None };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(f.terminator(g)?) else { return None };
    match (then_dest.block == p, else_dest.block == p) {
        (true, false) => Some((cond, true)),
        (false, true) => Some((cond, false)),
        _ => None,
    }
}

fn rotate_one(f: &mut Function, skip: &mut Vec<Block>) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = crate::util::analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        let h = l.header;
        if h == entry || skip.contains(&h) {
            continue;
        }
        skip.push(h);
        // One latch ending in a jump, one block entering.
        let mut latches = cfg.preds(h).iter().copied().filter(|&p| dt.dominates(h, p));
        let (Some(latch), None) = (latches.next(), latches.next()) else { continue };
        let mut outside = cfg.preds(h).iter().copied().filter(|&p| !dt.dominates(h, p));
        let (Some(p), None) = (outside.next(), outside.next()) else { continue };
        if !dt.is_reachable(p) || latch == h {
            continue;
        }
        let Some(lterm) = f.terminator(latch) else { continue };
        let InstData::Jump { dest: latch_call } = *f.inst(lterm) else { continue };
        let Some(pterm) = f.terminator(p) else { continue };
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // The chain decided on every entry edge.
        let mut chain: Option<SmallVec<[(Block, bool); 3]>> = None;
        let pred_guard = guard_of(f, cfg, p);
        for e in 0..num_edges(f, pterm) {
            let bc = edge(f, pterm, e);
            if bc.block != h {
                continue;
            }
            let args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(bc.args));
            let edge_guard = match *f.inst(pterm) {
                InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => Some((cond, e == 0)),
                _ => None,
            };
            let c = decided_chain(f, cfg, &in_loop, h, &args, [edge_guard, pred_guard]);
            chain = Some(match chain {
                Some(prev) if prev.len() <= c.len() => prev,
                _ => c,
            });
        }
        let Some(chain) = chain else { continue };
        let Some(&(hk, hk_then)) = chain.last() else { continue };
        let in_chain = |b: Block| chain.iter().any(|&(x, _)| x == b);
        let rinsts: SmallVec<[Inst; 12]> = chain
            .iter()
            .flat_map(|&(x, _)| {
                let insts = f.block_insts(x);
                insts[..insts.len() - 1].iter().copied()
            })
            .collect();
        let body_call = edge(f, f.terminator(hk).unwrap(), if hk_then { 0 } else { 1 });
        let b = body_call.block;
        if in_chain(latch) || in_chain(b) {
            continue;
        }
        // The loop is left only from the chain.
        if l.blocks.iter().any(|&x| !in_chain(x) && f.successors(x).iter().any(|s| !in_loop.contains(s.index()))) {
            continue;
        }
        let is_param = |f: &Function, v: Value| matches!(f.values[v.index()].def, ValueDef::Param(pb, _) if pb == h);
        let is_chain_inst = |f: &Function, v: Value| matches!(f.values[v.index()].def, ValueDef::Result(d, _) if rinsts.contains(&d));
        // No chain instruction is used in the body (or on the edge into it).
        let mut bad = f.list(body_call.args).iter().any(|&v| is_chain_inst(f, f.resolve(v)));
        // Blocks past the loop using chain values.
        let mut past: SmallVec<[Block; 4]> = SmallVec::new();
        for &x in &f.layout {
            if in_chain(x) || !dt.is_reachable(x) {
                continue;
            }
            let inside = in_loop.contains(x.index());
            for &i in f.block_insts(x) {
                f.for_each_arg(i, |v| {
                    let v = f.resolve(v);
                    if inside {
                        bad |= is_chain_inst(f, v);
                    } else if (is_param(f, v) || is_chain_inst(f, v)) && !past.contains(&x) {
                        past.push(x);
                    }
                });
            }
            if bad {
                break;
            }
        }
        if bad {
            continue;
        }

        // Copy the chain to the end of the latch, on the latch's values.
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        let latch_args: SmallVec<[Value; 8]> = f.list(latch_call.args).iter().map(|&v| f.resolve(v)).collect();
        let mut sub: SmallVec<[(Value, Value); 16]> = params.iter().copied().zip(latch_args.iter().copied()).collect();
        let lookup = |sub: &[(Value, Value)], v: Value| sub.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n);
        f.blocks[latch.index()].insts.pop();
        let mut at = latch;
        for (k, &(x, then_stays)) in chain.iter().enumerate() {
            let insts: SmallVec<[Inst; 12]> = SmallVec::from_slice(f.block_insts(x));
            let (&term, body) = insts.split_last().unwrap();
            for &i in body {
                let data = *f.inst(i);
                let r = f.first_result(i);
                let (ni, nv) = make1(f, data, f.value_type(r));
                resolve_args(f, ni);
                f.map_args(ni, |a| lookup(&sub, a));
                f.blocks[at.index()].insts.push(ni);
                sub.push((r, nv));
            }
            let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { unreachable!() };
            let (stay, exit) = if then_stays { (then_dest, else_dest) } else { (else_dest, then_dest) };
            let next = if k + 1 < chain.len() {
                let nb = f.create_block();
                let pos = f.layout.iter().position(|&y| y == at).unwrap();
                f.layout.insert(pos + 1, nb);
                f.blocks[nb.index()].cold = f.blocks[stay.block.index()].cold;
                Some(nb)
            } else {
                None
            };
            let stay_call = match next {
                Some(nb) => BlockCall { block: nb, args: ValueList::default() },
                None => {
                    let args = f.make_list(&latch_args);
                    BlockCall { block: h, args }
                }
            };
            let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| lookup(&sub, f.resolve(v))).collect();
            let exit_call = f.block_call(exit.block, &exit_args);
            let cond = lookup(&sub, f.resolve(cond));
            let (then_dest, else_dest) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
            let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
            f.blocks[at.index()].insts.push(br);
            if let Some(nb) = next {
                at = nb;
            }
        }
        // The header goes straight to the body.
        let body_args: SmallVec<[Value; 8]> = f.list(body_call.args).iter().map(|&v| f.resolve(v)).collect();
        let dest = f.block_call(b, &body_args);
        let j = f.make_inst(InstData::Jump { dest }, &[]);
        f.blocks[h.index()].insts = vec![j];
        // Past the loop, the chain's values are those of the copy.
        for &x in &past {
            for k in 0..f.blocks[x.index()].insts.len() {
                let i = f.blocks[x.index()].insts[k];
                let mut hit = false;
                f.for_each_arg(i, |v| hit |= sub.iter().any(|&(o, _)| o == f.resolve(v)));
                if hit {
                    if f.inst(i).is_terminator() || f.inst(i).is_call() {
                        crate::thread::clone_lists(f, i);
                    }
                    resolve_args(f, i);
                    f.map_args(i, |v| lookup(&sub, v));
                }
            }
        }
        // The other chain blocks are dead now.
        remove_unreachable_blocks(f);
        return true;
    }
    false
}

/// Rotates a nested loop (`depth >= 2`) whose header is a bare `brif` (a single
/// instruction, e.g. `while mask != 0 { ... mask &= mask - 1; }` inside a SIMD
/// scan or hash-table probe loop) by duplicating that single `brif` into its
/// unconditional-jump predecessors (entry and latch).
///
/// The header becomes a plain `jump` to the loop body (merged by `cfg_simplify`),
/// eliminating the unconditional jump over the inner latch on every outer-loop
/// iteration when the inner loop runs zero times.
fn rotate_trivial_nested_brif(f: &mut Function) -> bool {
    let Some(entry) = f.entry_block() else { return false };
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    for l in &li.loops {
        if l.depth < 2 {
            continue;
        }
        let h = l.header;
        if h == entry {
            continue;
        }
        let &[term] = f.block_insts(h) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let mut in_loop = BitSet::new(f.blocks.len());
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        let then_in = in_loop.contains(then_dest.block.index());
        let else_in = in_loop.contains(else_dest.block.index());
        if then_in == else_in {
            continue;
        }
        let (stay, exit, then_stays) = if then_in { (then_dest, else_dest, true) } else { (else_dest, then_dest, false) };
        if stay.block == h {
            continue;
        }
        let preds: SmallVec<[Block; 4]> = cfg.preds(h).iter().copied().collect();
        if preds.len() < 2 || preds.len() > 4 {
            continue;
        }
        // Every predecessor must end in a plain `jump h(...)` and at least one
        // entry must come from outside `l`.
        let mut has_entry = false;
        let mut has_latch = false;
        let mut all_jumps = true;
        for &p in &preds {
            if in_loop.contains(p.index()) {
                has_latch = true;
            } else {
                has_entry = true;
            }
            if !matches!(f.terminator(p).map(|t| f.inst(t)), Some(InstData::Jump { dest }) if dest.block == h) {
                all_jumps = false;
                break;
            }
        }
        if !all_jumps || !has_entry || !has_latch {
            continue;
        }
        // No block outside `l` may directly reference `h`'s block parameters
        // (once entries can jump straight to `exit`, `h` no longer dominates `exit`).
        let params: SmallVec<[Value; 8]> = SmallVec::from_slice(f.block_params(h));
        if !params.is_empty() {
            let mut escapes = false;
            for &b in &f.layout {
                if in_loop.contains(b.index()) || !dt.is_reachable(b) {
                    continue;
                }
                for &i in f.block_insts(b) {
                    f.for_each_arg(i, |v| {
                        let v = f.resolve(v);
                        if params.contains(&v) {
                            escapes = true;
                        }
                    });
                    if escapes {
                        break;
                    }
                }
                if escapes {
                    break;
                }
            }
            if escapes {
                continue;
            }
        }
        let cond = f.resolve(cond);
        let exit_args: SmallVec<[Value; 8]> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
        let exit_block = exit.block;
        let stay_args: SmallVec<[Value; 8]> = f.list(stay.args).iter().map(|&v| f.resolve(v)).collect();
        let stay_block = stay.block;
        let subst_val = |v: Value, pargs: &[Value]| -> Value {
            params.iter().position(|&p| p == v).map_or(v, |idx| pargs[idx])
        };
        for &p in &preds {
            let pt = f.terminator(p).unwrap();
            let InstData::Jump { dest } = *f.inst(pt) else { unreachable!() };
            let pargs: SmallVec<[Value; 8]> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
            let pcond = subst_val(cond, &pargs);
            let pexit_args: SmallVec<[Value; 8]> = exit_args.iter().map(|&v| subst_val(v, &pargs)).collect();
            let stay_call = f.block_call(h, &pargs);
            let exit_call = f.block_call(exit_block, &pexit_args);
            let (td, ed) = if then_stays { (stay_call, exit_call) } else { (exit_call, stay_call) };
            f.insts[pt.index()] = InstData::Brif { cond: pcond, then_dest: td, else_dest: ed };
        }
        let stay_call = f.block_call(stay_block, &stay_args);
        f.insts[term.index()] = InstData::Jump { dest: stay_call };
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    #[test]
    fn rotates_trivial_nested_brif_header() {
        let orig = parse_module(
            r#"
func @scan_bits(i64, i32) -> i64 export {
block0(n: i64, seed: i32):
  z = iconst.i64 0
  jump block1(z, z)
block1(i: i64, acc: i64):
  done = icmp uge i, n
  brif done, block6(acc), block2
block2:
  i32v = trunc.i32 i
  mask0 = bxor i32v, seed
  jump block3(mask0, acc)
block3(mask: i32, a: i64):
  brif mask, block4, block5(a)
block4:
  one64 = iconst.i64 1
  a1 = iadd a, one64
  m1 = iconst.i32 -1
  pm = iadd mask, m1
  next_mask = band mask, pm
  jump block3(next_mask, a1)
block5(a_out: i64):
  one = iconst.i64 1
  i1 = iadd i, one
  jump block1(i1, a_out)
block6(res: i64):
  return res
}
"#,
        )
        .unwrap();
        verify_module(&orig).unwrap();
        let mut m = orig.clone();
        let id = m.decls.func_by_name("scan_bits").unwrap();
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        assert!(run(m.bodies[id.index()].as_mut().unwrap(), &cx));
        crate::run_pass("cfg_simplify", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(&m).unwrap();
        let ir = forge_ir::print::function_to_string(m.body(id).unwrap(), Some(&m.decls));
        // Entry block2 should now branch directly on mask0 instead of jumping to block3.
        assert!(ir.contains("brif "), "expected rotated direct brif:\n{ir}");
        for (n, seed) in [(0u64, 0u32), (1, 0), (5, 0b10101), (8, 0)] {
            let args = [Val::u64(n), Val::i32(seed as i32)];
            check_refines(&run_outcome(&orig, id, &args, 5000), &run_outcome(&m, id, &args, 5000)).unwrap();
        }
    }
}
