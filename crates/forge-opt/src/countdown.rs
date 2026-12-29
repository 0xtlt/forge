//! Counted upward loops become countdown loops.
//!
//! ```text
//! p: jump h(0, ..)                  p: jump h(end, ..)
//! h(i, ..): c = icmp ugt end, i     h(i, ..): c = icmp ne i, 0
//!           brif c, b, exit  =>               brif c, b, exit
//! b:        ...; i2 = iadd i, 1     b:        ...; i2 = isub i, 1
//!           jump h(i2, ..)                    jump h(i2, ..)
//! ```
//!
//! A `for i in 0..n` loop with a runtime bound compares the counter against
//! the bound every trip. Keeping the same header parameter as the trip
//! countdown (initialized with the bound, decremented on the back edge, and
//! tested against zero) makes the branch a single zero test on AArch64/x86
//! and lets the bound leave the loop header. Only two-block loops with a
//! single entry and back edge, a plain `Jump` latch, a header consisting of
//! the compare and `brif`, and a header counter used only by the compare
//! and increment are rewritten. The entry must pass the constant zero for
//! that counter, the bound must be invariant and dominate the preheader,
//! and the compare must be the unsigned `end > i` test in either operand
//! order and either branch polarity. Signed predicates, non-zero starts,
//! shared intermediates, multiple entries/latches, additional header
//! instructions, nested inner loops, aliases, and 64-bit loops on 32-bit
//! pointers (where `x != 0` is two wasm ops) are left alone.
//!
//! Unsigned `end > i` starting at zero runs exactly `end` iterations (zero
//! if `end == 0`, `2^bits - 1` at the maximum); decrementing from `end`
//! reaches zero after exactly `end` trips before wrapping, and the latch
//! still ends in zero or one decrement on the same path as before. The
//! decrement itself is pure and its result has no reader in the body, so
//! it is placed after the other latch updates (just before the jump) to
//! pair with the branch at the consumer's zero test.

mod latch;

use forge_ir::*;
use crate::PassCtx;
use crate::util::*;

#[derive(Clone, Copy)]
struct Plan {
    preheader_jump: Inst,
    compare: Inst,
    increment: Inst,
    body: Block,
    counter_index: usize,
    counter: Value,
    zero: Value,
    one: Value,
    end: Value,
    stay_true: bool,
}

fn is_const(f: &Function, v: Value, ty: Type, bits: u128) -> bool {
    iconst_of(f, v).is_some_and(|(t, x)| t == ty && x == bits)
}

fn match_end(f: &Function, cc: IntCC, args: [Value; 2], stay_true: bool, iv: Value) -> Option<Value> {
    let [a, b] = [f.resolve(args[0]), f.resolve(args[1])];
    if a != args[0] || b != args[1] {
        return None;
    }
    let end = if stay_true {
        match (cc, a == iv, b == iv) {
            (IntCC::Ugt, false, true) => a,
            (IntCC::Ult, true, false) => b,
            _ => return None,
        }
    } else {
        match (cc, a == iv, b == iv) {
            (IntCC::Ule, false, true) => a,
            (IntCC::Uge, true, false) => b,
            _ => return None,
        }
    };
    (end != iv).then_some(end)
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    if !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Icmp { .. })) {
        return false;
    }
    let ana = analyses_loops(f);
    let (dt, li) = (ana.dt(), ana.li());
    let iblock = inst_blocks(f);
    let uses = f.use_counts();
    let edge_list = incoming_edges(f);
    let mut plans: Vec<Plan> = Vec::new();
    let mut in_loop = BitSet::new(f.blocks.len());
    for (li_idx, l) in li.loops.iter().enumerate() {
        // Keep the transform to an innermost loop; an outer loop's latch
        // and params must not be obscured by an inner rewrite.
        if li.loops.iter().enumerate().any(|(j, o)| j != li_idx && l.blocks.contains(&o.header)) {
            continue;
        }
        if l.blocks.len() != 2 {
            continue;
        }
        let h = l.header;
        let Some(&b) = l.blocks.iter().find(|&&x| x != h) else { continue };
        if !dt.is_reachable(h) || !dt.is_reachable(b) {
            continue;
        }
        in_loop.clear();
        for &x in &l.blocks {
            in_loop.insert(x.index());
        }
        let insts = f.block_insts(h);
        let [cmp_i, term_i] = insts else { continue };
        let InstData::Icmp { cc, args: cmp_args } = *f.inst(*cmp_i) else { continue };
        let InstData::Brif { cond, then_dest, else_dest } = *f.inst(*term_i) else { continue };
        if then_dest.block == else_dest.block {
            continue;
        }
        let stay_true = then_dest.block == b;
        let exit = if stay_true { else_dest.block } else { then_dest.block };
        if in_loop.contains(exit.index()) {
            continue;
        }
        if (if stay_true { then_dest.block } else { else_dest.block }) != b {
            continue;
        }
        // The header is entered by exactly two edges: the preheader and the
        // latch. Use incoming edges rather than block predecessor lists so
        // duplicate/unreachable edges cannot slip through.
        let h_edges = &edge_list[h.index()];
        if h_edges.len() != 2 || edge_list[b.index()].len() != 1 {
            continue;
        }
        let Some((counter_index, &iv)) = f.block_params(h).iter().enumerate().find(|&(_, &p)| {
            f.resolve(p) == p && (f.resolve(cmp_args[0]) == p || f.resolve(cmp_args[1]) == p)
        }) else {
            continue;
        };
        let ty = f.value_type(iv);
        if !matches!(ty, Type::I32 | Type::I64) || (cx.decls.ptr_32 && ty == Type::I64) {
            continue;
        }
        let cmp_val = f.first_result(*cmp_i);
        if f.resolve(cmp_val) != cmp_val || cond != cmp_val || uses.get(cmp_val.index()).copied() != Some(1) {
            continue;
        }
        let Some(end) = match_end(f, cc, cmp_args, stay_true, iv) else { continue };
        if f.value_type(end) != ty || f.resolve(end) != end {
            continue;
        }
        let Some(end_block) = (match f.value_def(end) {
            ValueDef::Param(b, _) => Some(b),
            ValueDef::Result(i, _) => Some(iblock[i.index()]),
            ValueDef::Alias(_) => None,
        }) else {
            continue;
        };
        if !end_block.is_valid() || in_loop.contains(end_block.index()) {
            continue;
        }
        // Header branch edges carry no arguments; the body is entered from
        // the header alone, so the loop has a single entry and one latch.
        if !f.list(then_dest.args).is_empty() || !f.list(else_dest.args).is_empty() {
            continue;
        }
        let (b_edge_t, _) = edge_list[b.index()][0];
        if iblock.get(b_edge_t.index()).copied() != Some(h) {
            continue;
        }
        let mut pre = None;
        let mut latch = None;
        for &(t, _) in h_edges.iter() {
            let src = iblock[t.index()];
            if in_loop.contains(src.index()) {
                if latch.replace(src).is_some() {
                    latch = None;
                    break;
                }
            } else if pre.replace(src).is_some() {
                pre = None;
                break;
            }
        }
        let (Some(p), Some(latch)) = (pre, latch) else { continue };
        if latch != b || !dt.is_reachable(p) || !dt.dominates(p, h) || !dt.dominates(end_block, p) {
            continue;
        }
        let Some(pre_jump) = f.terminator(p) else { continue };
        let InstData::Jump { dest: pre_dest } = *f.inst(pre_jump) else { continue };
        if pre_dest.block != h || f.list(pre_dest.args).len() != f.block_params(h).len() {
            continue;
        }
        let init_raw = f.list(pre_dest.args)[counter_index];
        let zero = f.resolve(init_raw);
        if zero != init_raw || !is_const(f, zero, ty, 0) {
            continue;
        }
        let Some(back_jump) = f.terminator(b) else { continue };
        let InstData::Jump { dest: back_dest } = *f.inst(back_jump) else { continue };
        if back_dest.block != h || f.list(back_dest.args).len() != f.block_params(h).len() {
            continue;
        }
        let next_raw = f.list(back_dest.args)[counter_index];
        let next = f.resolve(next_raw);
        if next != next_raw {
            continue;
        }
        let ValueDef::Result(inc_i, 0) = f.value_def(next) else { continue };
        if iblock[inc_i.index()] != b || uses.get(next.index()).copied() != Some(1) {
            continue;
        }
        let InstData::Binary { op: BinaryOp::Iadd, args: [ia, ib] } = *f.inst(inc_i) else { continue };
        let (a, b_val) = (f.resolve(ia), f.resolve(ib));
        let one = if a == iv {
            b_val
        } else if b_val == iv {
            a
        } else {
            continue;
        };
        if !is_const(f, one, ty, 1) {
            continue;
        }
        if uses.get(iv.index()).copied() != Some(2) {
            continue;
        }
        plans.push(Plan {
            preheader_jump: pre_jump,
            compare: *cmp_i,
            increment: inc_i,
            body: b,
            counter_index,
            counter: iv,
            zero,
            one,
            end,
            stay_true,
        });
    }
    let mut folded = false;
    if cx.level >= crate::OptLevel::O2 && (cx.decls.aarch64 || cx.decls.x86_64) {
        for l in &li.loops {
            for &(term, _) in &edge_list[l.header.index()] {
                if dt.dominates(l.header, iblock[term.index()]) {
                    folded |= latch::fold(f, term, l.header, &uses);
                }
            }
        }
    }
    drop(ana);
    if plans.is_empty() {
        return folded;
    }
    for p in plans {
        let InstData::Jump { dest } = *f.inst(p.preheader_jump) else { unreachable!() };
        let mut args: Vec<Value> = f.list(dest.args).to_vec();
        args[p.counter_index] = p.end;
        let dest = f.block_call(dest.block, &args);
        *f.inst_mut(p.preheader_jump) = InstData::Jump { dest };
        let cc = if p.stay_true { IntCC::Ne } else { IntCC::Eq };
        *f.inst_mut(p.compare) = InstData::Icmp { cc, args: [p.counter, p.zero] };
        *f.inst_mut(p.increment) = InstData::Binary { op: BinaryOp::Isub, args: [p.counter, p.one] };
        // Keep the decrement last in the latch: it is not read by the body,
        // and placing it beside the backedge lets the target schedule the
        // loop's other carried updates first (and pair the decrement with
        // its branch).
        let insts = &mut f.blocks[p.body.index()].insts;
        if let Some(pos) = insts.iter().position(|&i| i == p.increment) {
            let inc = insts.remove(pos);
            let before_term = insts.len().saturating_sub(1);
            insts.insert(before_term, inc);
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::print::function_to_string;
    use forge_ir::verify::{verify_function, verify_module};

    const LOOP: &str = r#"
func @count(i64, i64) -> i64 export {
block0(n: i64, start: i64):
  z = iconst.i64 0
  jump block1(z, start)
block1(i: i64, acc: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;

    fn parse(src: &str) -> Module {
        let m = parse_module(src).unwrap_or_else(|e| panic!("parse: {e}\n{src}"));
        verify_module(&m).unwrap_or_else(|e| panic!("verify: {e}\n{src}"));
        m
    }

    fn apply(m: &mut Module) -> bool {
        let decls = m.decls.clone();
        let cx = PassCtx { decls: &decls, level: crate::OptLevel::O2, attrs: None };
        let mut changed = false;
        for b in m.bodies.iter_mut().flatten() {
            let did = run(b, &cx);
            if did {
                crate::dce::run(b, &cx);
            }
            changed |= did;
            assert!(find_aliased_operand(b).is_none());
            verify_function(b, Some(&decls)).unwrap_or_else(|e| panic!("verify after countdown: {e}\n{b}"));
        }
        changed
    }

    fn text(m: &Module, name: &str) -> String {
        let id = m.decls.func_by_name(name).unwrap();
        function_to_string(m.body(id).unwrap(), Some(&m.decls))
    }

    #[test]
    fn canonical_loop_becomes_countdown_and_refines() {
        let orig = parse(LOOP);
        let mut opt = orig.clone();
        assert!(apply(&mut opt));
        let t = text(&opt, "count");
        assert!(t.contains("icmp ne") && t.contains("isub"), "{t}");
        assert!(!t.contains("icmp ugt"), "{t}");
        let lines: Vec<&str> = t.lines().collect();
        let isub = lines.iter().rposition(|l| l.contains("isub")).expect("isub line");
        let next = lines[isub + 1..].iter().find(|l| !l.trim().is_empty()).expect("line after isub");
        assert!(next.trim_start().starts_with("jump block1"), "decrement is not last before the latch jump:\n{t}");
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 2, 3, 100, 1000] {
            let args = [Val::i64(n as i64), Val::i64(7)];
            let before = run_outcome(&orig, orig_id, &args, 1_000_000);
            assert!(before.result.is_ok(), "n={n}: {:?}", before.result);
            let after = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&before, &after).unwrap_or_else(|e| panic!("n={n}: {e}\n{opt}"));
            let want = Val::i64(7u64.wrapping_add(n) as i64);
            assert_eq!(after.result, Ok(vec![want]), "n={n}\n{opt}");
        }
        let mut again = opt.clone();
        assert!(!apply(&mut again), "countdown must be idempotent");
    }

    #[test]
    fn variants_swap_operands_branch_and_counter_position() {
        let src = LOOP.replace("icmp ugt n, i", "icmp ult i, n");
        let orig = parse(&src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{}", text(&opt, "count"));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 3, 10] {
            let args = [Val::i64(n as i64), Val::i64(5)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap();
            assert_eq!(b.result, Ok(vec![Val::i64((5 + n) as i64)]));
        }
        // Counter not first, and the loop body on the false branch.
        let src2 = r#"
func @count(i64, i64) -> i64 export {
block0(limit: i64, start: i64):
  z = iconst.i64 0
  jump block1(start, z)
block1(acc: i64, i: i64):
  c = icmp ule limit, i
  brif c, block3, block2
block2:
  one = iconst.i64 1
  ni = iadd one, i
  na = iadd acc, one
  jump block1(na, ni)
block3:
  return acc
}
"#;
        let orig = parse(src2);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{}", text(&opt, "count"));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 4] {
            let args = [Val::i64(n as i64), Val::i64(6)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap();
            assert_eq!(b.result, Ok(vec![Val::i64((6 + n) as i64)]));
        }
    }

    #[test]
    fn i32_and_constant_bound_shapes() {
        let src = r#"
func @count(i32, i32) -> i32 export {
block0(n: i32, start: i32):
  z = iconst.i32 0
  jump block1(z, start)
block1(i: i32, acc: i32):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i32 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        for n in [0u32, 1, 3, 100] {
            let args = [Val::i32(n as i32), Val::i32(5)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("n={n}: {e}"));
            assert_eq!(b.result, Ok(vec![Val::i32((5 + n) as i32)]));
        }
        // A constant bound defined in the preheader is still available at
        // the jump and can be passed to the header.
        let cst = r#"
func @count(i64) -> i64 export {
block0(start: i64):
  z = iconst.i64 0
  n = iconst.i64 4
  jump block1(z, start)
block1(i: i64, acc: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        let orig = parse(cst);
        let mut opt = orig.clone();
        assert!(apply(&mut opt), "{}", text(&opt, "count"));
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = opt.decls.func_by_name("count").unwrap();
        let args = [Val::i64(10)];
        let a = run_outcome(&orig, orig_id, &args, 1_000_000);
        let b = run_outcome(&opt, opt_id, &args, 1_000_000);
        check_refines(&a, &b).unwrap();
        assert_eq!(b.result, Ok(vec![Val::i64(14)]));
    }

    #[test]
    fn preserves_body_side_effects_and_zero_trip_skip() {
        let src = r#"
decl @log(i64) import
func @side(i64, i64) -> i64 export {
block0(n: i64, x: i64):
  z = iconst.i64 0
  jump block1(z, x)
block1(i: i64, acc: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  call @log(acc)
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(ni, na)
block3:
  return acc
}
"#;
        let orig = parse(src);
        let mut opt = orig.clone();
        assert!(apply(&mut opt));
        let orig_id = orig.decls.func_by_name("side").unwrap();
        let opt_id = opt.decls.func_by_name("side").unwrap();
        for n in [0u64, 1, 3] {
            let args = [Val::i64(n as i64), Val::i64(11)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&opt, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("n={n}: {e}"));
            assert_eq!(b.result, Ok(vec![Val::i64((11 + n) as i64)]));
        }
    }

    #[test]
    fn skips_non_matching_shapes() {
        let mut cases = vec![
            ("non-zero entry", LOOP.replace("jump block1(z, start)", "jump block1(start, start)")),
            ("signed", LOOP.replace("icmp ugt n, i", "icmp sgt n, i")),
            ("inclusive", LOOP.replace("icmp ugt n, i", "icmp uge n, i")),
            ("ne", LOOP.replace("icmp ugt n, i", "icmp ne n, i")),
            ("reversed", LOOP.replace("icmp ugt n, i", "icmp ugt i, n")),
            ("step 2", LOOP.replace("iadd i, one", "iadd i, two").replace("  one = iconst.i64 1", "  one = iconst.i64 1\n  two = iconst.i64 2")),
            ("uses next", LOOP.replace("na = iadd acc, one", "na = iadd acc, ni")),
            ("extra header inst", LOOP.replace("  c = icmp ugt n, i\n", "  c = icmp ugt n, i\n  x = iadd n, n\n")),
            ("shared compare", LOOP.replace("  na = iadd acc, one\n", "  x = select c, n, i\n  na = iadd acc, x\n")),
            ("step -1", LOOP.replace("iadd i, one", "isub i, one")),
        ];
        // Conditional preheader.
        let brif_pre = r#"
func @f(i64, i8) -> i64 export {
block0(n: i64, cond: i8):
  z = iconst.i64 0
  brif cond, block1(z), block4
block1(i: i64):
  c = icmp ugt n, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  jump block1(ni)
block3:
  return i
block4:
  r = iconst.i64 0
  return r
}
"#;
        cases.push(("conditional preheader", brif_pre.to_string()));
        // Bound as a header parameter passed unchanged.
        let bound_param = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z, z, n)
block1(acc: i64, i: i64, bound: i64):
  c = icmp ugt bound, i
  brif c, block2, block3
block2:
  one = iconst.i64 1
  ni = iadd i, one
  na = iadd acc, one
  jump block1(na, ni, bound)
block3:
  return acc
}
"#;
        cases.push(("bound header param", bound_param.to_string()));
        // More than two loop blocks (a latch and an extra body block).
        let three_block = r#"
func @f(i64) -> i64 export {
block0(n: i64):
  z = iconst.i64 0
  jump block1(z)
block1(i: i64):
  c = icmp ugt n, i
  brif c, block2, block4
block2:
  one = iconst.i64 1
  ni = iadd i, one
  jump block3
block3:
  jump block1(ni)
block4:
  return i
}
"#;
        cases.push(("three blocks", three_block.to_string()));
        for (label, src) in cases {
            let orig = parse(&src);
            let mut opt = orig.clone();
            assert!(!apply(&mut opt), "{label} unexpectedly changed:\n{}", text(&opt, "count"));
        }
    }

    #[test]
    fn pipelines_place_countdown_after_rotate() {
        for level in [crate::OptLevel::O1, crate::OptLevel::O2, crate::OptLevel::O3] {
            let early = crate::pipeline_early(level);
            let late = crate::pipeline_late(level);
            assert!(!early.contains(&"countdown"), "{level:?} early: {early:?}");
            let r = late.iter().position(|&n| n == "rotate").expect("rotate in late");
            assert_eq!(late[r + 1], "countdown", "{level:?} late: {late:?}");
            assert!(crate::pipeline_sized(late, 2).contains(&"countdown"));
        }
        assert!(!crate::pipeline_late(crate::OptLevel::O0).contains(&"countdown"));
    }

    #[test]
    fn full_o2_pipeline_refines() {
        let orig = parse(LOOP);
        let mut m = orig.clone();
        crate::optimize_module_hooked_for_target(
            &mut m,
            crate::OptLevel::O2,
            None,
            "aarch64-apple-darwin",
            crate::InlinePolicy::Default,
        );
        verify_module(&m).unwrap();
        let orig_id = orig.decls.func_by_name("count").unwrap();
        let opt_id = m.decls.func_by_name("count").unwrap();
        for n in [0u64, 1, 4, 100] {
            let args = [Val::i64(n as i64), Val::i64(9)];
            let a = run_outcome(&orig, orig_id, &args, 1_000_000);
            let b = run_outcome(&m, opt_id, &args, 1_000_000);
            check_refines(&a, &b).unwrap_or_else(|e| panic!("n={n}: {e}\n{m}"));
        }
    }
}
