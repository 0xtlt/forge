//! Break the loop-carried load-to-address dependency in a two-way merge.
//!
//! A compare selects both the value to store and which input to advance.
//! With selects, both loads on the next trip must wait for that compare.
//! Branch on it once instead. On a run of wins from either input the
//! predictor can start the next loads before the comparison completes.
//! Alternating or irregular data can make the branch more expensive.

use crate::PassCtx;
use forge_ir::*;

struct Step {
    position: usize,
    base: Value,
    stride: i64,
    when: bool,
}

/// Recognize p + (zext(c) << k) on a backedge to p, with c the same
/// integer comparison as the select or its exact complement.
fn step(f: &Function, header: Block, position: usize, value: Value, cc: IntCC, pair: [Value; 2]) -> Option<Step> {
    let &InstData::Binary { op: BinaryOp::Iadd, args: [base, scaled] } = f.value_inst_data(value)? else { return None };
    if !matches!(f.value_def(base), ValueDef::Param(h, i) if h == header && i as usize == position) {
        return None;
    }
    let &InstData::Binary { op: BinaryOp::Ishl, args: [n, shift] } = f.value_inst_data(scaled)? else { return None };
    let &InstData::Unary { op: UnaryOp::Uext, arg, ty: Type::I64 } = f.value_inst_data(n)? else { return None };
    let &InstData::Icmp { cc: test, args } = f.value_inst_data(arg)? else { return None };
    if args != pair || (test != cc && test != cc.inverse()) {
        return None;
    }
    // A small positive stride can be folded into an address on either arm.
    let shift @ 0..=4 = f.iconst_value(shift)? else { return None };
    Some(Step { position, base, stride: 1 << shift, when: test == cc })
}

pub fn run(f: &mut Function, _: &PassCtx) -> bool {
    let mut changed = false;
    for idx in 0..f.layout.len() {
        let b = f.layout[idx];
        let Some((&j, body)) = f.block_insts(b).split_last() else { continue };
        let InstData::Jump { dest } = *f.inst(j) else { continue };
        if dest.args.len() < 2 || body.len() > 32 {
            continue;
        }
        let Some(k) = body.iter().rposition(|&i| matches!(f.inst(i), InstData::Store { .. })) else { continue };
        let InstData::Store { flags, value, addr, offset } = *f.inst(body[k]) else { continue };
        let Some(&InstData::Select { cond, args: options }) = f.value_inst_data(value) else { continue };
        let Some(&InstData::Icmp { cc, args: pair }) = f.value_inst_data(cond) else { continue };
        // Never delay the store past another memory operation or a trap.
        if !body[k + 1..].iter().all(|&i| {
            matches!(
                f.inst(i),
                InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. }
                    | InstData::Unary { op: UnaryOp::Uext, .. }
                    | InstData::Iconst { .. }
            )
        }) {
            continue;
        }
        let mut steps = f.list(dest.args).iter().enumerate().filter_map(|(p, &a)| step(f, dest.block, p, a, cc, pair));
        let (Some(first), Some(second), None) = (steps.next(), steps.next(), steps.next()) else { continue };
        if first.when == second.when {
            continue;
        }
        // Only split a genuine dependency cycle. Both cursors feed the
        // comparison through loads and the store selects one of those loads.
        let loads = |v| match f.value_inst_data(v) {
            Some(InstData::Load { addr, .. }) => Some(f.resolve(*addr)),
            _ => None,
        };
        let (Some(x), Some(y)) = (loads(pair[0]), loads(pair[1])) else { continue };
        let bases = [f.resolve(first.base), f.resolve(second.base)];
        if (bases != [x, y] && bases != [y, x]) || (options != pair && options != [pair[1], pair[0]]) {
            continue;
        }
        f.blocks[b.index()].insts.remove(k);
        f.blocks[b.index()].insts.pop();
        // Keep the original computations if another use needs them. Each
        // arm owns a fresh argument list, even if the old jump shared one.
        let mut arm = |take: &Step, keep: &Step, value| {
            let block = f.append_block();
            let st = f.make_inst(InstData::Store { flags, value, addr, offset }, &[]);
            f.append_inst(block, st);
            let c = f.make_inst(InstData::Iconst { ty: Type::I64, imm: take.stride }, &[Type::I64]);
            f.append_inst(block, c);
            let inc = f.make_inst(InstData::Binary { op: BinaryOp::Iadd, args: [take.base, f.first_result(c)] }, &[Type::I64]);
            f.append_inst(block, inc);
            let mut args = f.list(dest.args).to_vec();
            args[take.position] = f.first_result(inc);
            args[keep.position] = keep.base;
            let args = f.make_list(&args);
            let jump = f.make_inst(InstData::Jump { dest: BlockCall { block: dest.block, args } }, &[]);
            f.append_inst(block, jump);
            BlockCall { block, args: ValueList::EMPTY }
        };
        let (yes, no) = if first.when { (&first, &second) } else { (&second, &first) };
        let then_dest = arm(yes, no, options[0]);
        let else_dest = arm(no, yes, options[1]);
        let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
        f.append_inst(b, br);
        changed = true;
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    // Consume two elements. Return the second value and the distance the
    // left cursor advanced, so an incorrect tie break is observable.
    const PICK: &str = r#"
func @pick(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 40 align 8
block0(a: i64, b: i64, c: i64, d: i64):
  base = stack_addr ss0
  store a, base
  store b, base+8
  store c, base+16
  store d, base+24
  sixteen = iconst.i64 16
  thirtytwo = iconst.i64 32
  start = iadd base, sixteen
  out = iadd base, thirtytwo
  n = iconst.i64 2
  shift = iconst.i64 3
  jump block1(base, start, n)
block1(left: i64, right: i64, count: i64):
  brif count, block2, block3
block2:
  x = load.i64 left
  y = load.i64 right
  lt = icmp ult x, y
  ge = icmp uge x, y
  v = select ge, y, x
  store v, out
  l = uext.i64 lt
  ls = ishl l, shift
  next_l = iadd left, ls
  r = uext.i64 ge
  rs = ishl r, shift
  next_r = iadd right, rs
  neg = iconst.i64 -1
  next = iadd count, neg
  jump block1(next_l, next_r, next)
block3:
  last = load.i64 out
  delta = isub left, base
  result = bxor delta, last
  return result
}
"#;

    fn transform(source: &str, expected: bool) -> (Module, Module, FuncId) {
        let before = parse_module(source).unwrap();
        verify_module(&before).unwrap();
        let id = before.decls.func_by_name("pick").unwrap();
        let mut after = before.clone();
        let f = after.bodies[id.index()].as_mut().unwrap();
        let cx = PassCtx { decls: &after.decls, level: crate::OptLevel::O3, attrs: None };
        assert_eq!(run(f, &cx), expected, "{source}");
        if expected {
            crate::dce::dce(f);
            assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Select { .. })));
        }
        verify_module(&after).unwrap();
        (before, after, id)
    }

    #[test]
    fn splits_dependent_steps_and_preserves_ties() {
        for source in [PICK.to_owned(), PICK.replace("select ge, y, x", "select lt, x, y")] {
            let (before, after, id) = transform(&source, true);
            for bits in 0usize..256 {
                let args = [0usize, 2, 4, 6].map(|s| Val::u64([0, 1, 2, u64::MAX][(bits >> s) & 3]));
                let orig = run_outcome(&before, id, &args, 1000);
                assert!(orig.result.is_ok(), "{:?}", orig.result);
                check_refines(&orig, &run_outcome(&after, id, &args, 1000)).unwrap();
            }
        }
    }

    #[test]
    fn requires_complementary_steps_and_keeps_store_order() {
        for (from, to) in [
            ("uext.i64 lt", "uext.i64 ge"),
            ("icmp ult x, y", "icmp ult y, x"),
            ("icmp ult x, y", "icmp ule x, y"),
            ("ishl l, shift", "ishl l, a"),
            ("iadd left, ls", "iadd right, ls"),
            ("load.i64 left", "load.i64 base"),
            ("store v, out", "store v, out\n  seen = load.i64 out"),
        ] {
            transform(&PICK.replace(from, to), false);
        }
    }
}
