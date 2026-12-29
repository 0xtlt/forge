//! Reuse an affine reduction over invariant bytes in a surrounding loop.
//!
//! Each step h = h * k + byte is affine in the incoming accumulator,
//! including when the arithmetic wraps. The composition over the whole
//! input is seed * factor + bias. Compute these two coefficients on the
//! first visit, with exactly the original guarded loads. Pass an invalid
//! factor along every path that might change the input. The next visit
//! then recomputes both coefficients in place.

use forge_ir::analysis::{Cfg, DomTree, Loop};
use forge_ir::*;
use rustc_hash::FxHashMap;

use crate::util::{analyses_loops, append_edge_args, edge, edge_mut, iconst_of, inst_blocks, make_const, make1};
use crate::{OptLevel, PassCtx};

const MAX_PATH: usize = 64;
const MAX_PARAMS: usize = 64;

fn binary(f: &Function, v: Value, want: BinaryOp) -> Option<[Value; 2]> {
    let &InstData::Binary { op, args } = f.value_inst_data(v)? else { return None };
    (want == op).then_some(args)
}

fn other(pair: [Value; 2], v: Value) -> Option<Value> {
    if v == pair[0] { Some(pair[1]) } else { (v == pair[1]).then_some(pair[0]) }
}

fn multiplier(f: &Function, v: Value, h: Value) -> Option<u128> {
    if let Some(args) = binary(f, v, BinaryOp::Imul) {
        return Some(iconst_of(f, other(args, h)?)?.1);
    }
    let sh = other(binary(f, v, BinaryOp::Iadd)?, h)?;
    let [base, k] = binary(f, sh, BinaryOp::Ishl)?;
    let bits = iconst_of(f, k)?.1;
    (base == h && (1..u128::from(f.value_type(h).bits())).contains(&bits)).then(|| 1 + (1u128 << bits))
}

fn limit(f: &Function, cond: Value, i: Value) -> Option<Value> {
    let &InstData::Icmp { cc, args: [a, b] } = f.value_inst_data(cond)? else { return None };
    match cc {
        IntCC::Ult if a == i => Some(b),
        IntCC::Ugt if b == i => Some(a),
        _ => None,
    }
}

// Treat calls, writes (through any pointer), atomics and volatile
// accesses as barriers. Pure arithmetic and ordinary reads stay put.
fn unchanged(d: &InstData) -> bool {
    d.is_pure() || matches!(d, InstData::Load { flags, .. } if !flags.contains(MemFlags::VOLATILE))
}

struct Fold {
    inner: Block,
    exit: Block,
    test: Block,
    seed: Value,
    zero_index: Value,
    limit: Value,
    pointer: Value,
    scale: u128,
}

fn pattern(f: &Function, cfg: &Cfg, inner: Block, exit: Block) -> Option<Fold> {
    let &[h, i] = f.block_params(inner) else { return None };
    if !matches!(f.value_type(h), Type::I32 | Type::I64) || f.value_type(i) != Type::I64 || f.block_params(exit).len() != 1 {
        return None;
    }
    let &[p, q] = cfg.preds(inner) else { return None };
    let test = if p == inner { q } else { p };
    let InstData::Brif { cond: entry, then_dest: go, else_dest: skip } = *f.inst(f.terminator(test)?) else { return None };
    let InstData::Brif { cond: again, then_dest: back, else_dest: done } = *f.inst(f.terminator(inner)?) else { return None };
    let &[seed, zero_index] = f.list(go.args) else { return None };
    let &[next, j] = f.list(back.args) else { return None };
    if test == inner
        || go.block != inner
        || skip.block != exit
        || back.block != inner
        || done.block != exit
        || f.list(skip.args) != [seed]
        || f.list(done.args) != [next]
        || cfg.preds(exit).len() != 2
        || iconst_of(f, zero_index)?.1 != 0
        || iconst_of(f, other(binary(f, j, BinaryOp::Iadd)?, i)?)?.1 != 1
    {
        return None;
    }
    let bound = limit(f, again, j)?;
    // The unsigned range starting at zero is nonempty iff the bound is nonzero.
    if entry != bound && limit(f, entry, zero_index)? != bound {
        return None;
    }
    // Only the multiplier may depend on the accumulator. The other
    // input must be exactly an extension of the indexed byte.
    let [a, b] = binary(f, next, BinaryOp::Iadd)?;
    let (scale, element) = if let Some(s) = multiplier(f, a, h) { (s, b) } else { (multiplier(f, b, h)?, a) };
    // An odd multiplier remains odd after any number of steps.
    if scale < 3 || scale.is_multiple_of(2) {
        return None;
    }
    let &InstData::Unary { op: UnaryOp::Sext | UnaryOp::Uext, arg, .. } = f.value_inst_data(element)? else { return None };
    let &InstData::Load { addr, ty: Type::I8, flags, .. } = f.value_inst_data(arg)? else { return None };
    if flags.contains(MemFlags::VOLATILE) {
        return None;
    }
    let pointer = other(binary(f, addr, BinaryOp::Iadd)?, i)?;
    for &inst in f.block_insts(inner).split_last()?.1 {
        if !f.inst(inst).is_pure() && (!matches!(f.inst(inst), InstData::Load { .. }) || f.first_result(inst) != arg) {
            return None;
        }
    }
    Some(Fold { inner, exit, test, seed, zero_index, limit: bound, pointer, scale })
}

struct Plan {
    fold: Fold,
    header: Block,
    pre: Block,
    path: Vec<(Block, bool)>,
}

fn plan(f: &Function, cfg: &Cfg, dt: &DomTree, placed: &[Block], outer: &Loop, fold: Fold) -> Option<Plan> {
    let header = outer.header;
    let &[p, q] = cfg.preds(header) else { return None };
    let pre = if p == fold.exit { q } else { p };
    let is_jump = |b| matches!(f.terminator(b).map(|i| f.inst(i)), Some(InstData::Jump { dest }) if dest.block == header);
    let available = |v| {
        let b = match f.value_def(v) {
            ValueDef::Result(i, _) => placed[i.index()],
            ValueDef::Param(b, _) => b,
            ValueDef::Alias(_) => return false,
        };
        b.is_valid() && dt.dominates(b, pre)
    };
    if pre == header
        || !dt.dominates(pre, header)
        || !is_jump(pre)
        || !is_jump(fold.exit)
        || !outer.blocks.contains(&fold.test)
        || !outer.blocks.contains(&fold.exit)
        || !available(fold.limit)
        || !available(fold.pointer)
        || f.block_insts(fold.exit).split_last()?.1.iter().any(|&i| !unchanged(f.inst(i)))
    {
        return None;
    }
    let mut path = outer.blocks.clone();
    path.sort_unstable_by_key(|b| dt.rpo_index[b.index()]);
    let mut clean_path = FxHashMap::default();
    let mut ordered = Vec::new();
    for b in path {
        if b == fold.inner || b == fold.exit {
            continue;
        }
        let (&term, body) = f.block_insts(b).split_last()?;
        if f.block_params(b).len() > MAX_PARAMS - 2
            || cfg.preds(b).len() > 12
            || b == f.entry_block()?
            || !matches!(f.inst(term), InstData::Jump { .. } | InstData::Brif { .. })
            || matches!(f.inst(term), InstData::Brif { then_dest, else_dest, .. } if then_dest.block == else_dest.block)
        {
            return None;
        }
        let preds = cfg.preds(b);
        // Require a DAG after excluding the two known backedges. This
        // also excludes side entrances and paths around the latch.
        if b != header && (preds.is_empty() || preds.iter().any(|p| !clean_path.contains_key(p))) {
            return None;
        }
        let dirty = body.iter().any(|&i| !unchanged(f.inst(i)));
        let reusable = !dirty && (b == header || preds.iter().any(|p| clean_path[p]));
        clean_path.insert(b, reusable);
        ordered.push((b, dirty));
    }
    if clean_path.get(&fold.test) != Some(&true) {
        return None;
    }
    Some(Plan { fold, header, pre, path: ordered })
}

fn apply(f: &mut Function, cfg: &Cfg, plan: Plan) {
    let Plan { fold, pre, header, path } = plan;
    let Fold { inner, exit, test, seed, zero_index, scale, limit, .. } = fold;
    let ty = f.value_type(seed);
    let (z, zero) = make_const(f, ty, 0).unwrap();
    let (o, one) = make_const(f, ty, 1).unwrap();
    let (s, k) = make_const(f, ty, scale).unwrap();
    let pt = f.terminator(pre).unwrap();
    let end = f.block_insts(pre).len() - 1;
    f.blocks[pre.index()].insts.splice(end..end, [z, o, s]);
    append_edge_args(f, pt, 0, &[zero, zero]);
    let factor = f.append_block_param(header, ty);
    let bias = f.append_block_param(header, ty);
    // A nonzero factor doubles as the validity flag. Only merges of
    // different factors need an additional parameter. The original
    // bias dominates every path, and is ignored on a miss.
    let mut tag = vec![zero; f.blocks.len()];
    for (b, dirty) in path {
        if dirty {
            continue;
        }
        if b == header {
            tag[b.index()] = factor;
            continue;
        }
        let preds = cfg.preds(b);
        let first = tag[preds[0].index()];
        if preds.iter().all(|p| tag[p.index()] == first) {
            tag[b.index()] = first;
        } else {
            tag[b.index()] = f.append_block_param(b, ty);
            for &p in preds {
                let t = f.terminator(p).unwrap();
                let e = usize::from(edge(f, t, 0).block != b);
                append_edge_args(f, t, e, &[tag[p.index()]]);
            }
        }
    }

    // Recheck the unsigned range on a miss only. Leave the original
    // entry condition available to any other uses.
    let fresh = f.append_block();
    let calc = f.append_block();
    let test_term = f.terminator(test).unwrap();
    let then_dest = f.block_call(calc, &[bias, tag[test.index()]]);
    let else_dest = f.block_call(fresh, &[]);
    *f.inst_mut(test_term) = InstData::Brif { cond: tag[test.index()], then_dest, else_dest };
    let then_dest = f.block_call(inner, &[zero, zero_index, one]);
    let else_dest = f.block_call(calc, &[zero, one]);
    let t = f.make_inst(InstData::Brif { cond: limit, then_dest, else_dest }, &[]);
    f.append_inst(fresh, t);

    // Run the original recurrence from zero for the bias and accumulate
    // the factor in parallel, starting at one even for an empty range.
    let product = f.append_block_param(inner, ty);
    let back = f.terminator(inner).unwrap();
    let (m, next) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [product, k] }, ty);
    let pos = f.block_insts(inner).len() - 1;
    f.blocks[inner.index()].insts.insert(pos, m);
    append_edge_args(f, back, 0, &[next]);
    edge_mut(f, back, 1).block = calc;
    append_edge_args(f, back, 1, &[next]);

    // Both paths reach the original latch with the real reduction.
    let b = f.append_block_param(calc, ty);
    let a = f.append_block_param(calc, ty);
    let (mul, scaled) = make1(f, InstData::Binary { op: BinaryOp::Imul, args: [seed, a] }, ty);
    let (add, result) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [scaled, b] }, ty);
    let dest = f.block_call(exit, &[result]);
    let jump = f.make_inst(InstData::Jump { dest }, &[]);
    f.blocks[calc.index()].insts.extend([mul, add, jump]);
    let et = f.terminator(exit).unwrap();
    append_edge_args(f, et, 0, &[a, b]);
    f.emit_order.clear();
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if !cx.decls.x86_64
        || cx.level < OptLevel::O2
        || f.opt_size.level() != 0
        || f.pgo_entry_count.is_some()
        || !f.pgo_block_counts.is_empty()
    {
        return false;
    }
    let mut info = None;
    for &b in &f.layout {
        if f.block_params(b).len() != 2 || f.blocks[b.index()].cold || !(6..=24).contains(&f.block_insts(b).len()) {
            continue;
        }
        let Some(t) = f.terminator(b) else { continue };
        let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t) else { continue };
        if then_dest.block != b || else_dest.block == b {
            continue;
        }
        let (a, placed) = info.get_or_insert_with(|| (analyses_loops(f), inst_blocks(f)));
        let Some(fold) = pattern(f, &a.cfg, b, else_dest.block) else { continue };
        let Some(id) = a.li().block_loop[b.index()] else { continue };
        let l = &a.li().loops[id as usize];
        let Some(outer_id) = l.parent else { continue };
        let outer = &a.li().loops[outer_id as usize];
        if l.header != b
            || l.blocks.len() != 1
            || outer.blocks.len() > MAX_PATH
            || outer.blocks.iter().any(|&v| f.block_insts(v).len() > 128)
        {
            continue;
        }
        let Some(p) = plan(f, &a.cfg, a.dt(), placed, outer, fold) else { continue };
        // Scan external uses at most once per function, regardless of
        // the number of loops, and never reuse analyses after editing.
        let mut members = BitSet::new(f.blocks.len());
        members.insert(b.index());
        if crate::unroll::loop_values_used_outside(f, &[b], &members) {
            return false;
        }
        apply(f, &a.cfg, p);
        return true;
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const INPUT: &str = r#"
func @write(i64, i8) local noinline {
block0(p: i64, v: i8):
  store v, p
  return
}
func @scan(i64, i64, i64, i64, T) -> T export {
  ss0 = slot 8 align 8
block0(n: i64, count: i64, change: i64, data: i64, initial: T):
  p = stack_addr ss0
  store data, p
  z = iconst.i64 0
  one = iconst.i64 1
  shift = iconst.T 5
  c = iconst.T 33
  byte = iconst.i8 42
  jump block1(z, initial)
block1(row: i64, acc: T):
  active = icmp ult row, count
  brif active, block2, block7
block2:
  hit = icmp eq row, change
  brif hit, block3, block4
block3:
  alias = iadd p, z
  call @write(alias, byte)
  jump block4
block4:
  seed = iadd acc, c
  enter = icmp ult z, n
  brif enter, block5(seed, z), block6(seed)
block5(h: T, i: i64):
  scaled = imul h, c
  ptr = iadd i, p
  x = load.i8 ptr
  wide = sext.T x
  value = iadd wide, scaled
  j = iadd one, i
  cont = icmp ugt n, j
  brif cont, block5(value, j), block6(value)
block6(result: T):
  next = iadd row, one
  total = bxor result, acc
  jump block1(next, total)
block7:
  return acc
}"#;

    fn transform(src: &str, expected: bool) -> (Module, Module, FuncId) {
        let mut orig = parse_module(src).unwrap();
        orig.decls.x86_64 = true;
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("scan").unwrap();
        let mut m = orig.clone();
        let cx = PassCtx { decls: &orig.decls, level: OptLevel::O2, attrs: None };
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert_eq!(crate::run_pass("repeated_fold", f, &cx), expected, "{src}");
        verify_module(&m).unwrap();
        (orig, m, id)
    }

    #[test]
    fn affine_bytes_wrap_and_recompute_after_aliases() {
        for ty in ["i32", "i64"] {
            for template in [
                INPUT.to_string(),
                INPUT
                    .replace("sext.T", "uext.T")
                    .replace("call @write(alias, byte)", "store byte, alias")
                    .replace("scaled = imul h, c", "hi = ishl h, shift\n  scaled = iadd hi, h"),
            ] {
                let (orig, m, id) = transform(&template.replace('T', ty), true);
                for n in [0, 1, 2, 7, 8] {
                    for (count, change) in [(0, 0), (1, 0), (5, 1), (7, 3), (8, 9)] {
                        for start in [-1, 0, i64::MIN, i64::MAX, i64::from(i32::MIN)] {
                            let seed = if ty == "i32" { Val::i32(start as i32) } else { Val::i64(start) };
                            let args = [Val::i64(n), Val::i64(count), Val::i64(change), Val::i64(0x7ffe_0080_d103_81ff), seed];
                            let before = run_outcome(&orig, id, &args, 10_000);
                            assert!(before.result.is_ok(), "{before:?}");
                            assert_eq!(before, run_outcome(&m, id, &args, 10_000), "{args:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn affine_bytes_require_guarded_stable_input_and_exact_edges() {
        let src = INPUT.replace('T', "i64");
        for (from, to) in [
            ("load.i8 ptr", "load.i8 volatile ptr"),
            ("x = load.i8 ptr", "store byte, ptr\n  x = load.i8 ptr"),
            ("ptr = iadd i, p", "ptr = iadd i, acc"),
            ("icmp ult z, n", "icmp slt z, n"),
            ("icmp ugt n, j", "icmp uge n, j"),
            ("enter = icmp ult z, n", "enter = icmp ult z, row"),
            ("one = iconst.i64 1", "one = iconst.i64 2"),
            ("block6(value)", "block6(h)"),
            ("block6(seed)", "block6(acc)"),
            ("imul h, c", "imul h, seed"),
            ("iconst.i64 33", "iconst.i64 32"),
            ("next = iadd row, one", "store byte, p\n  next = iadd row, one"),
            ("seed = iadd acc, c", "call @write(p, byte)\n  seed = iadd acc, c"),
        ] {
            transform(&src.replace(from, to), false);
        }
        transform(&src.replace("icmp ult z, n", "icmp ult z, row").replace("icmp ugt n, j", "icmp ugt row, j"), false);
    }
}
