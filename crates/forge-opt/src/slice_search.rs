//! Reject a candidate with a mismatching first byte before dispatching
//! to the different load widths of a small slice comparison. Restrict
//! this to searches that already branch back to a loop on a miss.

use crate::util::{make_const, make1};
use crate::{OptLevel, PassCtx};
use forge_ir::analysis::{Cfg, DomTree};
use forge_ir::*;
use smallvec::SmallVec;

fn guard(f: &Function, b: Block, max: i64) -> Option<(Value, Block, Block)> {
    let &InstData::Brif { cond, then_dest, else_dest } = f.inst(f.terminator(b)?) else { return None };
    if !then_dest.args.is_empty() || !else_dest.args.is_empty() {
        return None;
    }
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(cond)? else { return None };
    let n = match cc {
        IntCC::Ult if f.iconst_value(y) == Some(max + 1) => x,
        IntCC::Ugt if f.iconst_value(x) == Some(max + 1) => y,
        IntCC::Ule if f.iconst_value(y) == Some(max) => x,
        IntCC::Uge if f.iconst_value(x) == Some(max) => y,
        _ => return None,
    };
    Some((n, then_dest.block, else_dest.block))
}

#[derive(PartialEq, Eq)]
struct Leaf {
    bases: [Value; 2],
    join: Block,
    pos: usize,
    other: SmallVec<[Value; 4]>,
}

// Inspect the leftmost XOR in an OR of differences. A nonzero
// difference here forces the final equality to fail, regardless
// of any overlap between the remaining loads.
fn leaf(f: &Function, block: Block, width: Type) -> Option<Leaf> {
    let &[ref rest @ .., cmp, jump] = f.block_insts(block) else { return None };
    if rest.len() > 24
        || !rest.iter().all(|&i| match f.inst(i) {
            InstData::Load { flags, .. } => !flags.contains(MemFlags::VOLATILE),
            InstData::Iconst { .. }
            | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ushr | BinaryOp::Bxor | BinaryOp::Bor, .. } => true,
            _ => false,
        })
    {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(jump) else { return None };
    let InstData::Icmp { cc: IntCC::Eq, args: [x, y] } = *f.inst(cmp) else { return None };
    let v = if f.iconst_value(x) == Some(0) {
        y
    } else if f.iconst_value(y) == Some(0) {
        x
    } else {
        return None;
    };
    let &InstData::Binary { op: BinaryOp::Bor, args: [mut first, _] } = f.value_inst_data(v)? else { return None };
    if let Some(&InstData::Binary { op: BinaryOp::Bor, args: [a, _] }) = f.value_inst_data(first) {
        first = a;
    }
    let &InstData::Binary { op: BinaryOp::Bxor, args } = f.value_inst_data(first)? else { return None };
    let base = |v| {
        let &InstData::Load { ty, addr, offset: 0, .. } = f.value_inst_data(v)? else { return None };
        (ty == width && rest.contains(&f.value_inst(v)?)).then_some(addr)
    };
    let bases = [base(args[0])?, base(args[1])?];
    let cond = f.first_result(cmp);
    if f.value_type(cond) != Type::I8 || bases[0] == bases[1] {
        return None;
    }
    let mut other = SmallVec::from_slice(f.list(dest.args));
    let pos = other.iter().position(|&v| v == cond)?;
    other.remove(pos);
    Some(Leaf { bases, join: dest.block, pos, other })
}

fn search(f: &Function, b: Block) -> Option<(Value, Leaf)> {
    let (n, x, p) = guard(f, b, 3)?;
    let (m, y, q) = guard(f, p, 7)?;
    let (k, z, _) = guard(f, q, 16)?;
    if n != m || k != n || f.value_type(n) != Type::I64 || f.blocks[b.index()].cold {
        return None;
    }
    for arm in [p, q] {
        if f.block_insts(arm)
            .iter()
            .any(|&i| !matches!(f.inst(i), InstData::Iconst { .. } | InstData::Icmp { .. } | InstData::Brif { .. }))
        {
            return None;
        }
    }
    // Disjoint, argument-free arms use identical addresses and carry
    // identical values to the join. Those values must dominate the
    // dispatch. No instructions with side effects can be bypassed.
    let a = leaf(f, x, Type::I8)?;
    if a != leaf(f, y, Type::I32)? || a != leaf(f, z, Type::I64)? {
        return None;
    }
    // An arm can also be the entry of the loop and dominate the dispatch.
    // What it defines is still the value of the previous trip there. No
    // arm has parameters, as the guards pass no arguments.
    let in_arms = |v: Value| f.value_inst(v).is_some_and(|i| [x, p, y, q, z].iter().any(|&b| f.block_insts(b).contains(&i)));
    if a.bases.iter().chain(&a.other).any(|&v| in_arms(v)) {
        return None;
    }
    let cfg = Cfg::compute(f);
    let &[pred] = cfg.preds(b) else { return None };
    let &InstData::Brif { cond, then_dest, else_dest } = f.inst(f.terminator(pred)?) else { return None };
    if cond != n || then_dest.block != b || else_dest.block == b {
        return None;
    }
    let result = *f.block_params(a.join).get(a.pos)?;
    let dom = DomTree::compute(f, &cfg);
    let backedge = f.layout.iter().any(|&test| {
        let Some(&InstData::Brif { cond, then_dest, else_dest }) = f.terminator(test).map(|t| f.inst(t)) else {
            return false;
        };
        cond == result
            && dom.dominates(else_dest.block, b)
            && dom.dominates(else_dest.block, test)
            && !dom.dominates(then_dest.block, b)
    });
    backedge.then_some((n, a))
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if cx.level != OptLevel::O3
        || !cx.decls.x86_64
        || f.opt_size != OptSize::None
        || f.pgo_entry_count.is_some()
        || f.layout.len() < 9
    {
        return false;
    }
    let Some((b, n, mut a)) = f.layout.iter().find_map(|&b| search(f, b).map(|(n, a)| (b, n, a))) else { return false };
    // Larger inputs may have a completely different access pattern.
    // Keep that path intact. Share the original dispatch on a hit.
    let check = f.append_block();
    let dispatch = f.append_block();
    let branch = f.blocks[b.index()].insts.pop().unwrap();
    f.append_inst(dispatch, branch);
    let (i, zero) = make_const(f, Type::I8, 0).unwrap();
    f.append_inst(b, i);
    let (i, max) = make_const(f, Type::I64, 16).unwrap();
    f.append_inst(b, i);
    let (t, cond) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [n, max] }, Type::I8);
    f.append_inst(b, t);
    let then_dest = f.block_call(check, &[]);
    let else_dest = f.block_call(dispatch, &[]);
    let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    f.append_inst(b, br);
    let args = a.bases.map(|addr| {
        let (i, v) = make1(f, InstData::Load { ty: Type::I8, addr, offset: 0, flags: MemFlags::default() }, Type::I8);
        f.copy_loc(branch, i);
        f.append_inst(check, i);
        v
    });
    let (cmp, cond) = make1(f, InstData::Icmp { cc: IntCC::Ne, args }, Type::I8);
    f.append_inst(check, cmp);
    a.other.insert(a.pos, zero);
    let then_dest = f.block_call(a.join, &a.other);
    let else_dest = f.block_call(dispatch, &[]);
    let br = f.make_inst(InstData::Brif { cond, then_dest, else_dest }, &[]);
    f.append_inst(check, br);
    f.emit_order.clear();
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
func @find(i64, i64, i64, i64) -> i64 export {
  ss0 = slot 16 align 8
  ss1 = slot 16 align 8
block0(n: i64, a: i64, b: i64, high: i64):
  x = stack_addr ss0
  y = stack_addr ss1
  zero = iconst.i64 0
  no = iconst.i8 0
  one = iconst.i64 1
  two = iconst.i64 2
  store a, x
  store b, y
  store zero, x+8
  store high, y+8
  jump block1(two)
block1(left: i64):
  next = isub left, one
  brif left, block2, block11
block2:
  brif n, block3, block11
block3:
  four = iconst.i64 4
  lt = icmp ugt four, n
  brif lt, block4, block5
block4:
  minus = iconst.i64 -1
  end = iadd n, minus
  al = load.i8 x
  bl = load.i8 y
  lo = bxor al, bl
  ax = iadd x, end
  by = iadd y, end
  ah = load.i8 ax
  bh = load.i8 by
  hi = bxor ah, bh
  v = bor lo, hi
  eq = icmp eq no, v
  jump block10(eq, next)
block5:
  eight = iconst.i64 8
  lt8 = icmp ult n, eight
  brif lt8, block6, block7
block6:
  z4 = iconst.i32 0
  o4 = iconst.i64 -4
  end4 = iadd n, o4
  l4 = load.i32 x
  r4 = load.i32 y
  lo4 = bxor l4, r4
  ax4 = iadd x, end4
  by4 = iadd y, end4
  ah4 = load.i32 ax4
  bh4 = load.i32 by4
  hi4 = bxor ah4, bh4
  v4 = bor lo4, hi4
  eq4 = icmp eq v4, z4
  jump block10(eq4, next)
block7:
  limit = iconst.i64 16
  le = icmp ule n, limit
  brif le, block8, block9
block8:
  o8 = iconst.i64 -8
  end8 = iadd n, o8
  l8 = load.i64 x
  r8 = load.i64 y
  lo8 = bxor l8, r8
  ax8 = iadd x, end8
  by8 = iadd y, end8
  ah8 = load.i64 ax8
  bh8 = load.i64 by8
  hi8 = bxor ah8, bh8
  v8 = bor lo8, hi8
  eq8 = icmp eq zero, v8
  jump block10(eq8, next)
block9:
  return two
block10(hit: i8, remaining: i64):
  brif hit, block12, block1(remaining)
block11:
  return zero
block12:
  return left
}
"#;

    // A search in a table whose short comparison is also the loop entry.
    // It reads the position, so the dispatch, which it dominates, only sees
    // the address (`p`) and the join value (`at`) of the previous trip.
    const ENTRY: &str = r#"
func @walk(i64, i64) -> i64 export {
  ss0 = slot 80 align 8
  ss1 = slot 16 align 8
  ss2 = slot 8 align 8
  ss3 = slot 8 align 8
block0(n: i64, misses: i64):
  table = stack_addr ss0
  key = stack_addr ss1
  state = stack_addr ss2
  log = stack_addr ss3
  zero = iconst.i64 0
  one = iconst.i64 1
  end = iconst.i64 64
  m0 = band misses, one
  s1 = ushr misses, one
  m1 = band s1, one
  s2 = ushr s1, one
  m2 = band s2, one
  s3 = ushr s2, one
  m3 = band s3, one
  s4 = ushr s3, one
  m4 = band s4, one
  store m0, table
  store zero, table+8
  store m1, table+16
  store zero, table+24
  store m2, table+32
  store zero, table+40
  store m3, table+48
  store zero, table+56
  store m4, table+64
  store zero, table+72
  store zero, key
  store zero, key+8
  store zero, state
  store zero, log
  jump block1
block1:
  head = load.i64 state
  first = iadd table, head
  more = icmp ult head, end
  brif more, block2, block13
block2:
  at = load.i64 state
  p = iadd table, at
  no = iconst.i8 0
  minus = iconst.i64 -1
  last = iadd n, minus
  al = load.i8 p
  bl = load.i8 key
  lo = bxor al, bl
  ax = iadd p, last
  by = iadd key, last
  ah = load.i8 ax
  bh = load.i8 by
  hi = bxor ah, bh
  v = bor lo, hi
  eq = icmp eq v, no
  jump block3(eq, at)
block3(hit: i8, seen: i64):
  step = iconst.i64 16
  old = load.i64 state
  next = iadd old, step
  store next, state
  sum = load.i64 log
  total = iadd sum, seen
  store total, log
  odd = band next, step
  brif odd, block4, block5
block4:
  brif hit, block12, block1
block5:
  brif n, block6, block13
block6:
  four = iconst.i64 4
  lt = icmp ult n, four
  brif lt, block2, block7
block7:
  eight = iconst.i64 8
  lt8 = icmp ult n, eight
  brif lt8, block8, block9
block8:
  z4 = iconst.i32 0
  o4 = iconst.i64 -4
  end4 = iadd n, o4
  l4 = load.i32 p
  r4 = load.i32 key
  lo4 = bxor l4, r4
  ax4 = iadd p, end4
  by4 = iadd key, end4
  ah4 = load.i32 ax4
  bh4 = load.i32 by4
  hi4 = bxor ah4, bh4
  v4 = bor lo4, hi4
  eq4 = icmp eq v4, z4
  jump block3(eq4, at)
block9:
  limit = iconst.i64 16
  le = icmp ule n, limit
  brif le, block10, block11
block10:
  o8 = iconst.i64 -8
  end8 = iadd n, o8
  l8 = load.i64 p
  r8 = load.i64 key
  lo8 = bxor l8, r8
  ax8 = iadd p, end8
  by8 = iadd key, end8
  ah8 = load.i64 ax8
  bh8 = load.i64 by8
  hi8 = bxor ah8, bh8
  v8 = bor lo8, hi8
  eq8 = icmp eq v8, zero
  jump block3(eq8, at)
block11:
  return minus
block12:
  return seen
block13:
  whole = load.i64 log
  none = iadd whole, end
  return none
}
"#;

    fn optimize(m: &mut Module) -> bool {
        verify_module(m).unwrap();
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let changed = run(m.bodies[0].as_mut().unwrap(), &cx);
        verify_module(m).unwrap();
        changed
    }

    #[test]
    fn search_miss_hit_and_wide_fallback() {
        let mut m = parse_module(SOURCE).unwrap();
        m.decls.x86_64 = true;
        let before = m.clone();
        let id = m.decls.func_by_name("find").unwrap();
        assert!(optimize(&mut m));
        assert!(!optimize(&mut m));
        for n in (0..=17).chain([-1, i64::MIN]) {
            for (a, b, high) in [(0, 0, 0), (1, 3, 0), (1, 257, 0), (-1, -1, 1), (255, 255, i64::MIN)] {
                let args = [n, a, b, high].map(Val::i64);
                let orig = run_outcome(&before, id, &args, 200);
                assert!(orig.result.is_ok(), "{orig:?}");
                assert_eq!(orig, run_outcome(&m, id, &args, 200), "{args:?}");
            }
        }
    }

    #[test]
    fn keep_effects_and_other_search_shapes() {
        for (old, new) in [
            ("l4 = load.i32 x", "l4 = load.i32 volatile x"),
            ("limit = iconst.i64 16", "limit = iconst.i64 15"),
            ("o8 = iconst", "store a, x\n  o8 = iconst"),
            ("r8 = load.i64 y", "r8 = load.i64 x"),
            ("eq4, next", "eq4, zero"),
            ("eq8 = icmp eq", "eq8 = icmp ne"),
            ("lt8 = icmp ult n", "lt8 = icmp ult b"),
            ("lt8 = icmp", "store b, y\n  lt8 = icmp"),
            ("brif hit, block12, block1(remaining)", "brif hit, block12, block11"),
            ("brif n, block3", "brif b, block3"),
        ] {
            let mut m = parse_module(&SOURCE.replace(old, new)).unwrap();
            m.decls.x86_64 = true;
            assert!(!optimize(&mut m), "{new}");
        }
        // Read before the arms in the same trip, the address and the join
        // value allow the check. Each of them alone is not enough.
        for (address, value) in [(false, false), (false, true), (true, false), (true, true)] {
            let mut src = ENTRY.to_string();
            if address {
                src = src.replace("  p = iadd table, at\n", "").replace("first =", "p =");
            }
            if value {
                src = src.replace(", at)", ", head)");
            }
            let mut m = parse_module(&src).unwrap();
            m.decls.x86_64 = true;
            let before = m.clone();
            let id = m.decls.func_by_name("walk").unwrap();
            let changed = optimize(&mut m);
            for n in 1..=16 {
                for misses in 0..32 {
                    let args = [n, misses].map(Val::i64);
                    let orig = run_outcome(&before, id, &args, 500);
                    assert!(orig.result.is_ok(), "{orig:?}");
                    assert_eq!(orig, run_outcome(&m, id, &args, 500), "address={address} value={value} {args:?}");
                }
            }
            assert_eq!(changed, address && value, "address={address} value={value}");
        }
    }
}
