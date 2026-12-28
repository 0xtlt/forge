//! Vectorize unsigned prefix minima with a constant increment.
//!
//! ```text
//! h(i, y):  brif (icmp ult i, end), b, exit
//! b:        x = ... loads and lane-wise arithmetic, without y ...
//!           z = umin x, (iadd y, c)
//!           store z, out + 4 * i
//!           jump h(i + 1, z)
//! ```
//! Each step needs the previous one, so the loop vectorizer declines this
//! row of an edit distance or of a shortest path. For four consecutive
//! steps, add `[3c, 2c, c, 0]` to the four `x`. Their prefix minima and the
//! incoming `y + 4c` now all refer to the end of the chunk, and subtracting
//! the same ramp gives the four results.
//!
//! What makes this exact:
//! * A guard bounds `y + c * iterations`, which `y` can never exceed, so the
//!   carried sum cannot wrap in the vector loop.
//! * The `x` are clamped before the ramp is added: one near the top of the
//!   range saturates instead of wrapping, and cannot win against the carry.
//! * The arithmetic inside `x` keeps its wrapping semantics.
//! * The same guard checks that the destination overlaps no source. The
//!   original loop runs when it fails, for short inputs, and for the rest of
//!   the last chunk.

use crate::PassCtx;
use crate::carry::{Lin, MAX_WALK, lin};
use crate::util::{edge, edge_mut, iconst_of, num_edges};
use forge_ir::builder::{FunctionBuilder, SsaState};
use forge_ir::*;

const SHAPE: VecShape = VecShape::I32x4;
/// Four lanes of one, to repeat a constant by multiplication.
const ONES: u128 = 0x1_0000_0001_0000_0001_0000_0001;
/// Fewer iterations stay in the original loop.
const MIN_TRIPS: i64 = 16;
/// Loads in the body, each of which costs the guard an overlap test.
const MAX_READS: usize = 6;

/// One load or the store: `start` is its address as a function of the header
/// parameters, which moves by `stride` bytes per iteration.
struct Access {
    start: Lin,
    stride: u64,
    ty: Type,
}

/// An operand of the minimum. `Invariant` and `Load` are indices into
/// `fixed` and `reads`.
enum Input {
    Constant(u32),
    Invariant(usize),
    Load(usize),
    Binary(BinaryOp, Box<[Input; 2]>),
    Compare(IntCC, Box<[Input; 2]>),
}

struct Scan {
    header: Block,
    entry: (Inst, usize),
    start: Vec<Value>,
    count: usize,
    end: Value,
    carry: usize,
    increment: u32,
    reads: Vec<Access>,
    fixed: Vec<Value>,
    write: Access,
    terms: Vec<Input>,
    /// How often the profile ran the original body.
    turns: Option<u64>,
}

struct Matcher<'a> {
    f: &'a Function,
    h: Block,
    body: Block,
    carry: usize,
    reads: Vec<Access>,
    fixed: Vec<Value>,
    budget: u32,
}

/// `v` without the marker that says it is not zero.
fn bare(f: &Function, v: Value) -> Value {
    let v = f.resolve(v);
    if let Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) = f.value_inst_data(v) { f.resolve(arg) } else { v }
}

/// `Some(c)` if `v` is `p + c`.
fn increment(f: &Function, v: Value, p: Value) -> Option<u32> {
    if bare(f, v) == p {
        return Some(0);
    }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } = f.value_inst_data(f.resolve(v))? else {
        return None;
    };
    let other = if bare(f, a) == p {
        b
    } else if bare(f, b) == p {
        a
    } else {
        return None;
    };
    u32::try_from(iconst_of(f, f.resolve(other))?.1).ok()
}

impl Matcher<'_> {
    fn invariant(&self, v: Value) -> bool {
        match self.f.values[self.f.resolve(v).index()].def {
            ValueDef::Param(b, _) => b != self.h && b != self.body,
            ValueDef::Result(i, _) => {
                !self.f.block_insts(self.h).contains(&i) && !self.f.block_insts(self.body).contains(&i)
            }
            ValueDef::Alias(_) => false,
        }
    }

    fn access(&self, addr: Value, offset: i32, ty: Type) -> Option<Access> {
        if self.f.value_type(addr) != Type::I64 || !matches!(ty, Type::I32 | Type::I8) {
            return None;
        }
        let mut budget = MAX_WALK;
        let mut start = lin(self.f, addr, &mut budget)?;
        start.k = start.k.wrapping_add(i64::from(offset) as u64);
        let mut stride = 0u64;
        for &(v, coefficient) in &start.terms {
            if self.f.value_type(v) != Type::I64 {
                return None;
            }
            if self.f.block_params(self.h).contains(&v) {
                stride = stride.wrapping_add(coefficient);
            } else if !self.invariant(v) {
                return None;
            }
        }
        (stride == 0 || stride == u64::from(ty.bits() / 8)).then_some(Access { start, stride, ty })
    }

    /// `v` as a tree of lane-wise operations. A byte is widened as it is
    /// loaded. That is the same for a comparison of bytes, and would not be
    /// for arithmetic at byte width, which is refused.
    fn expr(&mut self, v: Value) -> Option<Input> {
        self.budget = self.budget.checked_sub(1)?;
        let f = self.f;
        let v = f.resolve(v);
        let ty = f.value_type(v);
        if !matches!(ty, Type::I32 | Type::I8) {
            return None;
        }
        if let Some((_, n)) = iconst_of(f, v) {
            return Some(Input::Constant(if ty == Type::I8 { u32::from(n as u8) } else { n as u32 }));
        }
        if self.invariant(v) {
            let at = self.fixed.iter().position(|&x| x == v).unwrap_or_else(|| {
                self.fixed.push(v);
                self.fixed.len() - 1
            });
            return Some(Input::Invariant(at));
        }
        match *f.value_inst_data(v)? {
            InstData::Load { addr, offset, .. } => {
                let read = self.access(addr, offset, ty)?;
                self.reads.push(read);
                Some(Input::Load(self.reads.len() - 1))
            }
            InstData::Binary { op, args: [a, b] }
                if ty == Type::I32
                    && matches!(
                        op,
                        BinaryOp::Iadd
                            | BinaryOp::Isub
                            | BinaryOp::Umin
                            | BinaryOp::Umax
                            | BinaryOp::Band
                            | BinaryOp::Bor
                            | BinaryOp::Bxor
                    ) =>
            {
                Some(Input::Binary(op, Box::new([self.expr(a)?, self.expr(b)?])))
            }
            InstData::Unary { op: UnaryOp::Uext, arg, .. } if ty == Type::I32 && f.value_type(arg) == Type::I8 => {
                self.expr(arg)
            }
            InstData::Icmp { cc: cc @ (IntCC::Eq | IntCC::Ne), args: [a, b] } => {
                Some(Input::Compare(cc, Box::new([self.expr(a)?, self.expr(b)?])))
            }
            _ => None,
        }
    }

    /// Splits a tree of minima into the step of the carry, met exactly once,
    /// and the operands that do not depend on it.
    fn collect(&mut self, v: Value, step: &mut Option<u32>, terms: &mut Vec<Input>) -> Option<()> {
        self.budget = self.budget.checked_sub(1)?;
        let f = self.f;
        let v = f.resolve(v);
        if let Some(c) = increment(f, v, f.block_params(self.h)[self.carry]) {
            if c > u32::MAX / 4 || step.replace(c).is_some() {
                return None;
            }
        } else if let Some(&InstData::Binary { op: BinaryOp::Umin, args: [a, b] }) = f.value_inst_data(v)
            && !self.invariant(v)
        {
            self.collect(a, step, terms)?;
            self.collect(b, step, terms)?;
        } else {
            terms.push(self.expr(v)?);
        }
        Some(())
    }
}

fn plan(f: &Function, h: Block, body: Block) -> Option<Scan> {
    let params = f.block_params(h);
    if h == f.entry_block()?
        || body == f.entry_block()?
        || !f.block_params(body).is_empty()
        || !(2..=6).contains(&params.len())
        || f.block_insts(body).len() > 48
        || f.block_insts(h).len() > 8
        || f.blocks[h.index()].cold
        || f.blocks[body.index()].cold
    {
        return None;
    }
    let &InstData::Jump { dest } = f.inst(f.terminator(body)?) else { return None };
    let latch = f.list(dest.args);
    let mut carry = None;
    for (i, &param) in params.iter().enumerate() {
        match f.value_type(param) {
            Type::I32 if carry.is_none() => carry = Some(i),
            Type::I64 if increment(f, latch[i], param) == Some(1) => {}
            _ => return None,
        }
    }
    let carry = carry?;
    let result = f.resolve(latch[carry]);
    if !matches!(f.value_inst_data(result), Some(InstData::Binary { op: BinaryOp::Umin, .. })) {
        return None;
    }
    let mut m = Matcher { f, h, body, carry, reads: Vec::new(), fixed: Vec::new(), budget: 40 };
    let &InstData::Brif { cond, then_dest, .. } = f.inst(f.terminator(h)?) else { return None };
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let cc = if then_dest.block == body { cc } else { cc.inverse() };
    let (a, end) = match cc {
        IntCC::Ne if m.invariant(y) => (x, y),
        IntCC::Ne | IntCC::Ugt => (y, x),
        IntCC::Ult => (x, y),
        _ => return None,
    };
    let count = params.iter().position(|&p| p == bare(f, a))?;
    if count == carry || !m.invariant(end) {
        return None;
    }
    let mut write = None;
    for block in [h, body] {
        let insts = f.block_insts(block);
        for &i in &insts[..insts.len() - 1] {
            match *f.inst(i) {
                InstData::Iconst { .. }
                | InstData::Icmp { .. }
                | InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Uext, .. }
                | InstData::Binary {
                    op:
                        BinaryOp::Iadd
                        | BinaryOp::Isub
                        | BinaryOp::Imul
                        | BinaryOp::Ishl
                        | BinaryOp::Umin
                        | BinaryOp::Umax
                        | BinaryOp::Band
                        | BinaryOp::Bor
                        | BinaryOp::Bxor,
                    ..
                } => {}
                InstData::Load { flags, .. }
                    if block == body
                        && write.is_none()
                        && flags.contains(MemFlags::NOTRAP)
                        && !flags.contains(MemFlags::VOLATILE) => {}
                InstData::Store { value, flags, addr, offset }
                    if block == body
                        && write.is_none()
                        && f.resolve(value) == result
                        && flags.contains(MemFlags::NOTRAP)
                        && !flags.contains(MemFlags::VOLATILE) =>
                {
                    write = Some(m.access(addr, offset, Type::I32)?);
                }
                _ => return None,
            }
        }
    }
    let write = write?;
    if write.stride != 4 {
        return None;
    }
    let mut terms = Vec::new();
    let mut step = None;
    m.collect(result, &mut step, &mut terms)?;
    if terms.is_empty() || m.reads.len() > MAX_READS || !m.reads.iter().any(|a| a.stride != 0) {
        return None;
    }
    let mut entry = None;
    for &p in &f.layout {
        if p == body {
            continue;
        }
        let Some(t) = f.terminator(p) else { continue };
        for j in 0..num_edges(f, t) {
            if edge(f, t, j).block == h
                && (!matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. })
                    || entry.replace((t, j)).is_some())
            {
                return None;
            }
        }
    }
    let entry = entry?;
    let start = f.list(edge(f, entry.0, entry.1).args).to_vec();
    let turns = crate::vectorize::counted_turns(f, &[h, body]);
    let (increment, reads, fixed) = (step?, m.reads, m.fixed);
    Some(Scan { header: h, entry, start, count, end, carry, increment, reads, fixed, write, terms, turns })
}

/// The address of the first access of the loop.
fn address(b: &mut FunctionBuilder<'_>, a: &Access, params: &[Value], init: &[Value]) -> Value {
    let mut start = b.iconst(Type::I64, a.start.k as i64);
    for &(v, scale) in &a.start.terms {
        let v = params.iter().position(|p| *p == v).map_or(v, |i| init[i]);
        let term = if scale == 1 { v } else { b.imul_imm(v, scale as i64) };
        start = b.iadd(start, term);
    }
    start
}

fn widen(b: &mut FunctionBuilder<'_>, value: Value) -> Value {
    if b.func.value_type(value) == Type::I8 { b.unary(UnaryOp::Uext, Type::I32, value) } else { value }
}

fn expression(b: &mut FunctionBuilder<'_>, input: &Input, loads: &[Value], fixed: &[Value]) -> Value {
    match input {
        Input::Constant(k) => b.vconst(u128::from(*k) * ONES),
        Input::Invariant(i) => fixed[*i],
        Input::Load(i) => loads[*i],
        Input::Compare(cc, args) => {
            let a = expression(b, &args[0], loads, fixed);
            let d = expression(b, &args[1], loads, fixed);
            let mask = b.vicmp(*cc, SHAPE, a, d);
            let zero = b.vconst(0);
            b.vbinary(BinaryOp::Isub, SHAPE, zero, mask)
        }
        Input::Binary(op, args) => {
            // A true vector comparison is an all-ones lane. Subtract
            // that mask to add an unsigned predicate directly.
            if *op == BinaryOp::Iadd {
                for (value, pred) in [(&args[0], &args[1]), (&args[1], &args[0])] {
                    if let Input::Compare(cc, operands) = pred {
                        let x = expression(b, value, loads, fixed);
                        let a = expression(b, &operands[0], loads, fixed);
                        let d = expression(b, &operands[1], loads, fixed);
                        let mask = b.vicmp(*cc, SHAPE, a, d);
                        return b.vbinary(BinaryOp::Isub, SHAPE, x, mask);
                    }
                }
            }
            let a = expression(b, &args[0], loads, fixed);
            let d = expression(b, &args[1], loads, fixed);
            b.vbinary(*op, SHAPE, a, d)
        }
    }
}

/// `[3c, 2c, c, 0]`, which cannot wrap (`collect` limits `c`).
fn ramp(step: u32) -> u128 {
    u128::from(3 * step) | (u128::from(2 * step) << 32) | (u128::from(step) << 64)
}

fn apply(f: &mut Function, p: Scan) {
    let params = f.block_params(p.header).to_vec();
    let mut ssa = SsaState::default();
    let mut b = FunctionBuilder::new(f, &mut ssa);
    let check = b.create_block();
    let init = b.create_block();
    let body = b.create_block();
    let tail = b.create_block();
    *edge_mut(b.func, p.entry.0, p.entry.1) = BlockCall { block: check, args: ValueList::EMPTY };
    b.switch_to_block(check);
    let n = b.isub(p.end, p.start[p.count]);
    let first = b.icmp(IntCC::Ult, p.start[p.count], p.end);
    let enough = b.icmp_imm(IntCC::Uge, n, MIN_TRIPS);
    let mut valid = b.band(first, enough);
    let short = b.icmp_imm(IntCC::Ule, n, i64::from(u32::MAX));
    valid = b.band(valid, short);
    let seed = b.unary(UnaryOp::Uext, Type::I64, p.start[p.carry]);
    let grows = b.imul_imm(n, i64::from(p.increment));
    let bound = b.iadd(seed, grows);
    let fits = b.icmp_imm(IntCC::Ule, bound, i64::from(u32::MAX));
    valid = b.band(valid, fits);
    let dest = address(&mut b, &p.write, &params, &p.start);
    let bytes = b.imul_imm(n, 4);
    let mut sources = Vec::new();
    // Reject overlapping ranges in either direction, including addresses
    // that straddle the end of the machine's address space.
    for a in &p.reads {
        let src = address(&mut b, a, &params, &p.start);
        let width = if a.stride == 0 {
            b.iconst(Type::I64, i64::from(a.ty.bits() / 8))
        } else if a.stride == 4 {
            bytes
        } else {
            n
        };
        let dl = b.isub(dest, src);
        let dr = b.isub(src, dest);
        let before = b.icmp(IntCC::Uge, dl, width);
        let after = b.icmp(IntCC::Uge, dr, bytes);
        let separate = b.band(before, after);
        valid = b.band(valid, separate);
        sources.push(src);
    }
    b.brif(valid, init, &[], p.header, &p.start);
    b.switch_to_block(init);
    // Whole chunks only: the original loop takes the last `n % 4`.
    let end = b.band_imm(n, -4);
    let zero = b.iconst(Type::I64, 0);
    let pad = b.vconst(ramp(p.increment));
    let cap = b.vconst(!ramp(p.increment));
    let delta = b.vconst(u128::from(4 * p.increment) * ONES);
    let start = b.splat(SHAPE, p.start[p.carry]);
    let first = b.vbinary(BinaryOp::Iadd, SHAPE, start, delta);
    let top = b.vconst(u128::MAX);
    let mut loads = vec![top; p.reads.len()];
    for (j, a) in p.reads.iter().enumerate() {
        if a.stride == 0 {
            let x = b.load(a.ty, MemFlags::NOTRAP, sources[j], 0);
            let x = widen(&mut b, x);
            loads[j] = b.splat(SHAPE, x);
        }
    }
    let fixed: Vec<Value> = p
        .fixed
        .iter()
        .map(|&v| {
            let x = widen(&mut b, v);
            b.splat(SHAPE, x)
        })
        .collect();
    b.jump(body, &[zero, first]);
    b.switch_to_block(body);
    let i = b.append_block_param(body, Type::I64);
    let carry = b.append_block_param(body, Type::V128);
    let offset = b.imul_imm(i, 4);
    for (j, a) in p.reads.iter().enumerate() {
        if a.stride == 0 {
            continue;
        }
        let addr = b.iadd(sources[j], if a.stride == 4 { offset } else { i });
        loads[j] = if a.stride == 4 {
            b.load(Type::V128, MemFlags::NOTRAP, addr, 0)
        } else {
            let x = b.load(Type::I32, MemFlags::NOTRAP, addr, 0);
            let zero = b.vconst(0);
            let x = b.insert_lane(SHAPE, zero, 0, x);
            b.shuffle(x, zero, [0, 16, 16, 16, 1, 16, 16, 16, 2, 16, 16, 16, 3, 16, 16, 16])
        };
    }
    let mut x = expression(&mut b, &p.terms[0], &loads, &fixed);
    for term in &p.terms[1..] {
        let v = expression(&mut b, term, &loads, &fixed);
        x = b.vbinary(BinaryOp::Umin, SHAPE, x, v);
    }
    let x = b.vbinary(BinaryOp::Umin, SHAPE, x, cap);
    let mut scan = b.vbinary(BinaryOp::Iadd, SHAPE, x, pad);
    // Prefix minima: with the lane before, then with the two before that.
    // The lanes shifted in are the neutral element.
    for skip in [4usize, 8] {
        let idx = std::array::from_fn(|j| (16 - skip + j) as u8);
        let shifted = b.shuffle(top, scan, idx);
        scan = b.vbinary(BinaryOp::Umin, SHAPE, scan, shifted);
    }
    let combined = b.vbinary(BinaryOp::Umin, SHAPE, carry, scan);
    let output = b.vbinary(BinaryOp::Isub, SHAPE, combined, pad);
    let target = b.iadd(dest, offset);
    b.store(MemFlags::NOTRAP, output, target, 0);
    let last = b.shuffle(scan, scan, std::array::from_fn(|j| (12 + j % 4) as u8));
    let next = b.vbinary(BinaryOp::Umin, SHAPE, carry, last);
    let next = b.vbinary(BinaryOp::Iadd, SHAPE, next, delta);
    let next_i = b.iadd_imm(i, 4);
    let more = b.icmp(IntCC::Ult, next_i, end);
    b.brif(more, body, &[next_i, next], tail, &[]);
    b.switch_to_block(tail);
    let mut rest = p.start;
    for (k, v) in rest.iter_mut().enumerate() {
        *v = if k == p.carry { b.extract_lane(SHAPE, combined, 3) } else { b.iadd(*v, end) };
    }
    b.jump(p.header, &rest);
    // As for the loop vectorizer: a guess, since the guard may turn some
    // iterations away.
    if let Some(turns) = p.turns {
        f.pgo_block_counts.resize(f.blocks.len(), crate::pgo::PGO_COUNT_UNKNOWN);
        f.pgo_block_counts[body.index()] = turns.div_ceil(4);
        f.blocks[body.index()].pgo_trust = PgoTrust::Guess;
    }
}

pub(crate) fn run(f: &mut Function, cx: &PassCtx) -> bool {
    if f.ptr_32
        || !(cx.decls.aarch64 || cx.decls.x86_64)
        || cx.level != crate::OptLevel::O3
        || !f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Binary { op: BinaryOp::Umin, .. }))
    {
        return false;
    }
    let mut changed = false;
    for (h, body) in crate::vectorize::two_block_loops(f) {
        if let Some(p) = plan(f, h, body) {
            apply(f, p);
            changed = true;
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::{parse::parse_module, verify::verify_module};

    const SOURCE: &str = r#"
func @scan(i64, i64, i64, i64, i32, i64) -> i32 export {
block0(out: i64, src: i64, begin: i64, end: i64, seed: i32, flags: i64):
  jump block1(begin, seed)
block1(i: i64, carry: i32):
  again = icmp ult i, end
  brif again, block2, block3
block2:
  one = iconst.i64 1
  shift = iconst.i64 2
  offset = ishl i, shift
  from = iadd src, offset
  to = iadd out, offset
  x = load.i32 notrap from
  step = iconst.i32 3
  y = iadd carry, step
  result = umin x, y
  store notrap result, to
  next = iadd i, one
  jump block1(next, result)
block3:
  return carry
}
"#;

    fn transformed(source: &str, expected: bool) -> (Module, Module) {
        let original = parse_module(source).unwrap_or_else(|e| panic!("{e}\n{source}"));
        verify_module(&original).unwrap();
        let mut optimized = original.clone();
        optimized.decls.aarch64 = true;
        let id = optimized.decls.func_by_name("scan").unwrap();
        let cx = PassCtx { decls: &optimized.decls, level: crate::OptLevel::O3, attrs: None };
        let f = optimized.bodies[id.index()].as_mut().unwrap();
        assert_eq!(run(f, &cx), expected, "{source}");
        verify_module(&optimized).unwrap();
        (original, optimized)
    }

    fn eval(m: &Module, n: u64, seed: u32, dst: u64, flag: u64, fill_high: bool) -> (Vec<Val>, Vec<u8>) {
        let mut vm = Interpreter::new(m);
        let buf = vm.mem.malloc(1024).unwrap();
        let bytes = vm.mem.slice_mut(buf, 1024).unwrap();
        for (i, w) in bytes.as_chunks_mut::<4>().0.iter_mut().enumerate() {
            let v = if fill_high || i % 6 < 3 { u32::MAX - (i % 3) as u32 } else { (i as u32 * 37) % 109 };
            w.copy_from_slice(&v.to_le_bytes());
        }
        let args = [
            Val::u64(buf + dst),
            Val::u64(buf + 96),
            Val::u64(3),
            Val::u64(3 + n),
            Val::i32(seed as i32),
            Val::u64(buf + flag),
        ];
        let result = vm.call("scan", &args).unwrap();
        (result, vm.mem.slice(buf, 1024).unwrap().to_vec())
    }

    #[test]
    fn matches_wrapping_scalar_steps_and_partial_chunks() {
        for step in [0u32, 1, 3, 121, 65535, 100_000_000] {
            let source = SOURCE.replace("iconst.i32 3", &format!("iconst.i32 {step}"));
            let (before, after) = transformed(&source, true);
            for n in [0u64, 1, 3, 4, 8, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 31, 32, 49, 67] {
                let max = u32::MAX.saturating_sub((n as u32).saturating_mul(step));
                // The last seeds wrap within the first chunk, where an
                // independent input is still the smaller one.
                let within = u32::MAX.saturating_sub(step.saturating_mul(2));
                for seed in [0, 77, max, max.saturating_add(1), within, u32::MAX] {
                    for high in [false, true] {
                        let go = |m| eval(m, n, seed, 480, 800, high);
                        assert_eq!(go(&before), go(&after), "step={step} n={n} seed={seed} high={high}");
                    }
                }
            }
        }
    }

    #[test]
    fn widens_bytes_and_preserves_every_alias_direction() {
        let source = SOURCE.replace(
            "result = umin x, y",
            r#"at = iadd flags, i
  byte = load.i8 notrap at
  first = load.i8 notrap flags
  different = icmp ne byte, first
  bump = uext.i32 different
  plus = iadd x, bump
  result = umin plus, y"#,
        );
        for source in [source.clone(), source.replace("icmp ne", "icmp eq").replace("icmp ult", "icmp ne")] {
            let (before, after) = transformed(&source, true);
            for dst in [0u64, 92, 96, 100, 148, 480, 768, 795, 810] {
                for n in [15, 16, 19, 32, 37] {
                    let go = |m| eval(m, n, 375, dst, 800, false);
                    assert_eq!(go(&before), go(&after), "dst={dst} n={n}");
                }
            }
        }
    }

    #[test]
    fn evaluates_invariants_and_lane_arithmetic_once_per_lane() {
        let source = SOURCE.replace(
            "result = umin x, y",
            r#"at = iadd flags, i
  byte = load.i8 notrap at
  same = icmp eq byte, low
  bump = uext.i32 same
  more = iadd bump, x
  mask = iconst.i32 1023
  a = band more, mask
  b = bxor a, seed
  c = umax b, bump
  d = isub c, bump
  e = bor d, bump
  first = umin e, y
  result = umin seed, first"#,
        );
        let source = source.replace("  jump block1(begin", "  low = trunc.i8 seed\n  jump block1(begin");
        let (before, after) = transformed(&source, true);
        for seed in [0, 5, 0x1234, 70_000] {
            for n in [16, 18, 40] {
                let go = |m| eval(m, n, seed, 480, 800, false);
                assert_eq!(go(&before), go(&after), "n={n} seed={seed}");
            }
        }
    }

    #[test]
    fn an_empty_range_across_the_wrap_runs_no_step() {
        let (before, after) = transformed(SOURCE, true);
        for (begin, end) in [(u64::MAX - 7, 24), (40, 8), (3, 3)] {
            let args = [Val::u64(4096), Val::u64(8192), Val::u64(begin), Val::u64(end), Val::i32(9), Val::u64(0)];
            for m in [&before, &after] {
                assert_eq!(Interpreter::new(m).call("scan", &args).unwrap(), [Val::i32(9)]);
            }
        }
    }

    #[test]
    fn follows_the_profile_and_leaves_cold_loops_alone() {
        let count = |cold: bool| {
            let mut m = parse_module(SOURCE).unwrap();
            m.decls.aarch64 = true;
            let id = m.decls.func_by_name("scan").unwrap();
            let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
            let f = m.bodies[id.index()].as_mut().unwrap();
            (f.pgo_entry_count, f.pgo_block_counts) = (Some(10), vec![10, 1010, 1000, 10]);
            f.blocks[2].cold = cold;
            let changed = run(f, &cx);
            let known = f.pgo_block_counts.iter().skip(4).filter(|&&c| c != crate::pgo::PGO_COUNT_UNKNOWN);
            (changed, known.copied().collect::<Vec<_>>())
        };
        assert_eq!(count(false), (true, vec![250]));
        assert_eq!(count(true), (false, vec![]));
    }

    #[test]
    fn rejects_another_recurrence_nonunit_stride_or_observable_access() {
        for (needle, replacement) in [
            ("iadd carry, step", "iadd carry, x"),
            ("umin x, y", "umin carry, y"),
            ("load.i32 notrap", "load.i32"),
            ("store notrap", "store notrap volatile"),
            ("load.i32 notrap", "load.i32 notrap volatile"),
            ("iconst.i64 2", "iconst.i64 1"),
            ("iconst.i64 1", "iconst.i64 2"),
            ("icmp ult", "icmp slt"),
            ("from = iadd src, offset", "wide = ishl offset, one\n  from = iadd src, wide"),
            ("iconst.i32 3", "iconst.i32 1100000000"),
            ("store notrap result, to", "store notrap result, to\n  store notrap x, to"),
        ] {
            transformed(&SOURCE.replace(needle, replacement), false);
        }
    }
}
