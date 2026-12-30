//! Widen a row of independent integer dot products across columns.
//!
//! The outer loop stores one result per column. Its inner loop reads
//! a[k] and b[k * stride + column] in order, starting at zero. Version
//! the loop on the complete ranges: a store can affect a later column if
//! either input overlaps the destination. Keep the scalar loop intact on
//! that edge, including the original load and store order.
use crate::PassCtx;
use BinaryOp as B;
use forge_ir::analysis::Cfg;
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::*;

struct Product {
    entry: Block,
    header: Block,
    exit: Block,
    left: Value,
    rows: Value,
    output: Value,
    update: B,
    columns: i64,
    terms: i64,
    stride: i64,
    span: i64,
}

fn binary(f: &Function, v: Value, op: B) -> Option<[Value; 2]> {
    match *f.value_inst_data(v)? {
        InstData::Binary { op: got, args } if got == op => Some(args.map(|x| f.resolve(x))),
        _ => None,
    }
}

fn zero(f: &Function, v: Value) -> bool {
    let v = match f.value_inst_data(v) {
        Some(&InstData::Unary {
            op: UnaryOp::Uext | UnaryOp::Sext,
            arg,
            ..
        }) => arg,
        _ => v,
    };
    f.iconst_value(v) == Some(0)
}

fn step(f: &Function, v: Value, iv: Value) -> bool {
    binary(f, v, B::Iadd).is_some_and(|[x, y]| {
        (x == iv && f.iconst_value(y) == Some(1)) || (y == iv && f.iconst_value(x) == Some(1))
    })
}

// Only recognize counts with a nonwrapping increment and a bounded byte extent.
fn test(f: &Function, h: Block, iv: Value) -> Option<(i64, Block, Block)> {
    let InstData::Brif {
        cond,
        then_dest,
        else_dest,
    } = *f.inst(f.terminator(h)?)
    else {
        return None;
    };
    if !then_dest.args.is_empty() || !else_dest.args.is_empty() {
        return None;
    }
    let InstData::Icmp { cc, args: [x, y] } = *f.value_inst_data(cond)? else {
        return None;
    };
    let end = match cc {
        IntCC::Ult if f.resolve(x) == iv => y,
        IntCC::Ugt if f.resolve(y) == iv => x,
        _ => return None,
    };
    let limit = f.iconst_value(end)?;
    (1..=i64::from(i32::MAX))
        .contains(&limit)
        .then_some((limit, then_dest.block, else_dest.block))
}

fn jump(f: &Function, b: Block) -> Option<(Block, &[Value])> {
    let InstData::Jump { dest } = *f.inst(f.terminator(b)?) else {
        return None;
    };
    Some((dest.block, f.list(dest.args)))
}

fn load(f: &Function, v: Value) -> Option<Value> {
    let InstData::Load {
        ty: Type::I32,
        flags,
        addr,
        offset: 0,
    } = *f.value_inst_data(v)?
    else {
        return None;
    };
    (!flags.contains(MemFlags::VOLATILE)).then_some(addr)
}

// Extract an invariant base and a positive fixed byte stride.
fn indexed(f: &Function, addr: Value, iv: Value) -> Option<(Value, i64)> {
    let [a, b] = binary(f, addr, B::Iadd)?;
    for (base, offset) in [(a, b), (b, a)] {
        if let Some([x, y]) = binary(f, offset, B::Ishl)
            && x == iv
            && let Some(n @ 0..=60) = f.iconst_value(y)
        {
            return Some((base, 1 << n));
        }
        if let Some([x, y]) = binary(f, offset, B::Imul) {
            let stride = if x == iv {
                f.iconst_value(y)
            } else if y == iv {
                f.iconst_value(x)
            } else {
                None
            };
            if let Some(n @ 1..) = stride {
                return Some((base, n));
            }
        }
    }
    None
}

fn inputs(f: &Function, a: Value, b: Value, k: Value, col: Value) -> Option<(Value, Value, i64)> {
    let (left, 4) = indexed(f, a, k)? else {
        return None;
    };
    let (row, 4) = indexed(f, b, col)? else {
        return None;
    };
    let (rows, stride) = indexed(f, row, k)?;
    Some((left, rows, stride))
}

fn plan(f: &Function, cfg: &Cfg, inner: Block) -> Option<Product> {
    let &[x, y] = f.block_params(inner) else {
        return None;
    };
    let (sum, k) = match (f.value_type(x), f.value_type(y)) {
        (Type::I32, Type::I64) => (x, y),
        (Type::I64, Type::I32) => (y, x),
        _ => return None,
    };
    let (terms, body, store) = test(f, inner, k)?;
    let &[p, q] = cfg.preds(inner) else {
        return None;
    };
    let pre = if p == body {
        q
    } else if q == body {
        p
    } else {
        return None;
    };
    let &[header] = cfg.preds(pre) else {
        return None;
    };
    let &[col] = f.block_params(header) else {
        return None;
    };
    if f.value_type(col) != Type::I64 {
        return None;
    }
    let (columns, yes, exit) = test(f, header, col)?;
    if yes != pre || columns % 4 != 0 || cfg.preds(store) != [inner] || cfg.preds(body) != [inner] {
        return None;
    }
    let &[p, q] = cfg.preds(header) else {
        return None;
    };
    let entry = if p == store {
        q
    } else if q == store {
        p
    } else {
        return None;
    };
    let region = [header, pre, inner, body, store];
    if region.contains(&entry)
        || region.contains(&exit)
        || region
            .iter()
            .enumerate()
            .any(|(i, b)| region[..i].contains(b))
    {
        return None;
    }
    let (to, &[start]) = jump(f, entry)? else {
        return None;
    };
    if to != header || !zero(f, start) {
        return None;
    }
    let (to, initial) = jump(f, pre)?;
    if to != inner || !initial.iter().all(|&v| zero(f, v)) {
        return None;
    }
    let (to, &[advance]) = jump(f, store)? else {
        return None;
    };
    if to != header || !step(f, advance, col) {
        return None;
    }
    let (to, &[v, w]) = jump(f, body)? else {
        return None;
    };
    let (acc, next) = if sum == x { (v, w) } else { (w, v) };
    if to != inner || !step(f, next, k) {
        return None;
    }
    let InstData::Binary {
        op: update @ (B::Iadd | B::Isub),
        args: [l, r],
    } = *f.value_inst_data(acc)?
    else {
        return None;
    };
    let product = if f.resolve(l) == sum {
        r
    } else if update == B::Iadd && f.resolve(r) == sum {
        l
    } else {
        return None;
    };
    let [x, y] = binary(f, product, B::Imul)?;
    let (a, b) = (load(f, x)?, load(f, y)?);
    let (left, rows, stride) = inputs(f, a, b, k, col).or_else(|| inputs(f, b, a, k, col))?;
    let span = (terms - 1).checked_mul(stride)?.checked_add(4 * columns)?;

    // No effects beyond those two reads and the one write. A value from
    // the scalar path must never be needed after the vector path rejoins.
    let mut output = None;
    for block in region {
        for &i in f.block_insts(block) {
            match *f.inst(i) {
                InstData::Jump { .. }
                | InstData::Brif { .. }
                | InstData::Iconst { .. }
                | InstData::Icmp { .. }
                | InstData::Binary {
                    op: B::Iadd | B::Isub | B::Imul | B::Ishl,
                    ..
                }
                | InstData::Unary {
                    op: UnaryOp::Uext | UnaryOp::Sext,
                    ..
                } => {}
                InstData::Load { .. } if block == body && [x, y].contains(&f.first_result(i)) => {}
                InstData::Store {
                    value,
                    addr,
                    flags,
                    offset: 0,
                } if block == store
                    && f.resolve(value) == sum
                    && output.is_none()
                    && !flags.contains(MemFlags::VOLATILE) =>
                {
                    let (base, 4) = indexed(f, addr, col)? else {
                        return None;
                    };
                    output = Some(base);
                }
                _ => return None,
            }
        }
    }
    let output = output?;
    let defined_here = |v| match f.value_def(v) {
        ValueDef::Param(b, _) => region.contains(&b),
        ValueDef::Result(i, _) => region.iter().any(|&b| f.block_insts(b).contains(&i)),
        _ => false,
    };
    if [left, rows, output].into_iter().any(defined_here) {
        return None;
    }
    for (block, i) in f.layout_insts() {
        if !region.contains(&block) && f.inst_args(i).into_iter().any(defined_here) {
            return None;
        }
    }
    Some(Product {
        entry,
        header,
        exit,
        left,
        rows,
        output,
        update,
        columns,
        terms,
        stride,
        span,
    })
}

// Compare unsigned distances both ways so no end pointer can overflow.
fn disjoint(b: &mut FunctionBuilder<'_>, dst: Value, size: i64, src: Value, len: i64) -> Value {
    let forward = b.isub(dst, src);
    let backward = b.isub(src, dst);
    let after = b.icmp_imm(IntCC::Uge, forward, len);
    let before = b.icmp_imm(IntCC::Uge, backward, size);
    b.band(after, before)
}

fn emit(f: &mut Function, p: Product, arm: bool) {
    use VecShape::I32x4;
    let max = if arm { 8 } else { 4 };
    let groups = [8, 4, 2, 1]
        .into_iter()
        .find(|&n| n <= max && p.columns % (4 * n) == 0)
        .unwrap();
    let mut ssa = SsaState::default();
    f.blocks[p.entry.index()].insts.pop();
    let mut b = FunctionBuilder::new(f, &mut ssa);
    let columns = b.create_block();
    let reduce = b.create_block();
    let write = b.create_block();
    b.switch_to_block(p.entry);
    let zero = b.iconst(Type::I64, 0);
    let empty = b.vconst(0);
    let left = disjoint(&mut b, p.output, p.columns * 4, p.left, p.terms * 4);
    let right = disjoint(&mut b, p.output, p.columns * 4, p.rows, p.span);
    let safe = b.band(left, right);
    b.brif(safe, columns, &[zero], p.header, &[zero]);

    b.switch_to_block(columns);
    let col = b.append_block_param(columns, Type::I64);
    let base = b.iadd(p.rows, col);
    let out = b.iadd(p.output, col);
    let mut args = [empty; 9];
    args[0] = zero;
    let args = &mut args[..=groups as usize];
    b.jump(reduce, args);

    b.switch_to_block(reduce);
    let k = b.append_block_param(reduce, Type::I64);
    let idx = b.imul_imm(k, 4);
    let a = b.iadd(p.left, idx);
    let factor = b.load(Type::I32, MemFlags(0), a, 0);
    let scalar = b.splat(I32x4, factor);
    let stride = b.imul_imm(k, p.stride);
    let row = b.iadd(base, stride);
    for (i, dst) in args[1..].iter_mut().enumerate() {
        let sum = b.append_block_param(reduce, Type::V128);
        let v = b.load(Type::V128, MemFlags(0), row, i as i32 * 16);
        let mul = b.vbinary(B::Imul, I32x4, scalar, v);
        *dst = b.vbinary(p.update, I32x4, sum, mul);
    }
    args[0] = b.iadd_imm(k, 1);
    let more = b.icmp_imm(IntCC::Ult, args[0], p.terms);
    b.brif(more, reduce, args, write, &[]);

    b.switch_to_block(write);
    for (i, &v) in args[1..].iter().enumerate() {
        b.store(MemFlags(0), v, out, i as i32 * 16);
    }
    let next = b.iadd_imm(col, 16 * groups);
    let more = b.icmp_imm(IntCC::Ult, next, 4 * p.columns);
    b.brif(more, columns, &[next], p.exit, &[]);
}

pub(super) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32
        || f.opt_size != OptSize::None
        || cx.level < crate::OptLevel::O2
        || !(cx.decls.aarch64 || cx.decls.x86_64)
        || f.layout.len() < 7
    {
        return false;
    }
    // A wide IV and one i32 accumulator are much less common than loops.
    let mut cfg = None;
    for &h in &f.layout {
        let &[x, y] = f.block_params(h) else { continue };
        if !matches!(
            (f.value_type(x), f.value_type(y)),
            (Type::I32, Type::I64) | (Type::I64, Type::I32)
        ) {
            continue;
        }
        let ana = cfg.get_or_insert_with(|| crate::util::analyses(f));
        if let Some(p) = plan(f, &ana.cfg, h) {
            emit(f, p, cx.decls.aarch64);
            crate::util::pipe_fast_mark_cfg_dirty();
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
func @kernel(i64, i64, i64) export {
block0(a: i64, b: i64, out: i64):
  zero = iconst.i64 0
  z = iconst.i32 0
  n = iconst.i64 32
  terms = iconst.i64 9
  two = iconst.i64 2
  shift = iconst.i64 7
  one = iconst.i64 1
  jump block1(zero)
block1(col: i64):
  more = icmp ult col, n
  brif more, block2, block6
block2:
  offset = ishl col, two
  jump block3(z, zero)
block3(sum: i32, k: i64):
  again = icmp ugt terms, k
  brif again, block4, block5
block4:
  pos = ishl k, two
  ca = iadd a, pos
  x = load.i32 aligned ca
  step = ishl k, shift
  row = iadd b, step
  cb = iadd row, offset
  y = load.i32 aligned cb
  prod = imul x, y
  acc = iadd sum, prod
  k1 = iadd k, one
  jump block3(acc, k1)
block5:
  addr = iadd out, offset
  store aligned sum, addr
  next = iadd col, one
  jump block1(next)
block6:
  return
}
"#;

    fn optimize(source: &str, arm: bool, level: crate::OptLevel) -> (Module, Module, bool) {
        let m = parse_module(source).unwrap();
        verify_module(&m).unwrap();
        let mut candidate = m.clone();
        candidate.decls.aarch64 = arm;
        candidate.decls.x86_64 = !arm;
        let cx = crate::PassCtx {
            decls: &candidate.decls,
            level,
            attrs: None,
        };
        let idx = candidate.decls.func_by_name("kernel").unwrap().index();
        let changed = run(candidate.bodies[idx].as_mut().unwrap(), &cx);
        verify_module(&candidate).unwrap();
        (m, candidate, changed)
    }

    fn result(m: &Module, out: u64) -> (Vec<u8>, u64) {
        let mut vm = Interpreter::new(m);
        let p = vm.mem.malloc(2048).unwrap();
        for (i, b) in vm.mem.slice_mut(p, 2048).unwrap().iter_mut().enumerate() {
            *b = (i.wrapping_mul(13) ^ (i >> 5)) as u8;
        }
        vm.call(
            "kernel",
            &[Val::ptr(p + 8), Val::ptr(p + 192), Val::ptr(p + out)],
        )
        .unwrap();
        (vm.mem.slice_mut(p, 2048).unwrap().to_vec(), vm.steps)
    }

    #[test]
    fn disjoint_and_overlapping_columns() {
        for arm in [true, false] {
            for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
                for src in [
                    SOURCE.to_string(),
                    SOURCE.replace("iadd sum, prod", "isub sum, prod"),
                    SOURCE
                        .replace("imul x, y", "imul y, x")
                        .replace("iadd sum, prod", "iadd prod, sum"),
                ] {
                    let (original, optimized, changed) = optimize(&src, arm, level);
                    assert!(changed);
                    for out in [0, 8, 24, 44, 68, 128, 188, 192, 260, 1200, 1344, 1600] {
                        let (want, before) = result(&original, out);
                        let (got, after) = result(&optimized, out);
                        assert_eq!(want, got, "arm={arm} out={out}");
                        if out == 1600 {
                            assert!(after < before / 2);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_tails_volatile_accesses_other_updates_and_live_outs() {
        for src in [
            SOURCE.replace("iconst.i64 32", "iconst.i64 31"),
            SOURCE.replace("load.i32 aligned ca", "load.i32 volatile ca"),
            SOURCE.replace("store aligned sum", "store volatile sum"),
            SOURCE.replace("jump block3(z, zero)", "jump block3(z, one)"),
            SOURCE.replace("iadd col, one", "iadd col, two"),
            SOURCE.replace("iadd k, one", "iadd k, two"),
            SOURCE.replace("imul x, y", "iadd x, y"),
            SOURCE.replace("iadd sum, prod", "isub prod, sum"),
            SOURCE.replace(
                "jump block3(acc, k1)",
                "store x, ca\n  jump block3(acc, k1)",
            ),
            SOURCE.replace("block6:\n  return", "block6:\n  store col, out\n  return"),
            SOURCE.replace("step = ishl k, shift", "step = ishl col, shift"),
        ] {
            assert!(!optimize(&src, true, crate::OptLevel::O3).2, "{src}");
        }
        assert!(!optimize(SOURCE, true, crate::OptLevel::O1).2);
    }
}
