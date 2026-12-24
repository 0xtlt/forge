//! Hoists a constant-length byte fill out of a counted loop into a preheader
//! `memset` (`loop_fill`).
//!
//! ```text
//! p: jump h(0)                            p: memset a, 0, 64
//! h(i): store.i8 0, a + i                    jump h(0)
//!       n = load a+64                =>   h(i): n = load a+64
//!       store n + 1, a+64                       store n + 1, a+64
//!       brif (i == 63), e, h(i + 1)             brif (i == 63), e, h(i + 1)
//! ```
//!
//! Unlike [`crate::idiom`], the loop itself may do other work (e.g. an array
//! builder updating a count in memory); hoisting the fill lets `sroa` and
//! `deadloop` simplify what remains.
//!
//! Requirements for a single-block loop `h`:
//! * single jump preheader, exiting only via `h`'s `brif`; no non-intrinsic
//!   calls, atomics, fences, volatiles, or trapping ops (for `ptr32`, all
//!   loads/stores must be `notrap` and no `MemOp`s);
//! * latch test yields a constant non-wrapping trip count `t`;
//! * stores write one loop-invariant byte covering `s` adjacent bytes per turn
//!   at stride `+s`, and no other memory op in `h` may alias the `t * s` range.
//!
//! Soundness: with constant `t * s`, the hoisted `memset` writes only bytes
//! the loop already wrote; a faulting unfinished loop does not return either way.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, decompose, loc};
use crate::idiom::FillByte;
use crate::util::*;

/// Instructions of a loop that is looked at.
const MAX_BODY: usize = 256;
/// Bytes of a fill at most (a length that fits every offset computed here).
const MAX_FILL: u64 = 1 << 30;
/// Fills taken out of one loop per run (each recomputes the alias facts).
const MAX_FILLS: usize = 4;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    // Single-block loops whose `brif` loops back and that contain a store.
    let heads: SmallVec<[Block; 4]> = f
        .layout
        .iter()
        .copied()
        .filter(|&b| {
            let insts = f.block_insts(b);
            let Some(&t) = insts.last() else { return false };
            insts.len() <= MAX_BODY
                && matches!(*f.inst(t), InstData::Brif { then_dest, else_dest, .. } if (then_dest.block == b) != (else_dest.block == b))
                && insts.iter().any(|&i| matches!(f.inst(i), InstData::Store { .. }))
        })
        .collect();
    if heads.is_empty() {
        return false;
    }
    let mut changed: SmallVec<[Block; 4]> = SmallVec::new();
    for h in heads {
        for _ in 0..MAX_FILLS {
            let Some(fill) = find(f, cx, h) else { break };
            apply(f, h, &fill);
            if !changed.contains(&h) {
                changed.push(h);
            }
        }
    }
    if changed.is_empty() {
        return false;
    }
    // Drop dead address arithmetic so freed stack slots can promote via `sroa`.
    let mut uses = f.use_counts();
    for h in changed {
        let insts = f.block_insts(h).to_vec();
        let mut dead: SmallVec<[Inst; 8]> = SmallVec::new();
        for &i in insts.iter().rev() {
            if f.inst(i).is_pure() && f.num_results(i) == 1 && uses[f.first_result(i).index()] == 0 {
                f.for_each_arg(i, |v| uses[f.resolve(v).index()] -= 1);
                dead.push(i);
            }
        }
        f.blocks[h.index()].insts.retain(|i| !dead.contains(i));
    }
    true
}

/// Loop-linear value `base + first + turn * step` (wrapping at value width).
#[derive(Copy, Clone)]
struct Linear {
    base: Option<Value>,
    first: i64,
    step: i64,
}

struct Counted<'a> {
    h: Block,
    params: &'a [Value],
    /// What the loop passes itself for each param.
    back: &'a [Value],
    /// What the entering block passes.
    entry: &'a [Value],
}

impl Counted<'_> {
    fn in_loop(&self, f: &Function, v: Value) -> bool {
        match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => b == self.h,
            ValueDef::Result(i, _) => f.block_insts(self.h).contains(&i),
            ValueDef::Alias(_) => true,
        }
    }

    fn linear(&self, f: &Function, v: Value, fuel: &mut u32) -> Option<Linear> {
        *fuel = fuel.checked_sub(1)?;
        let v = f.resolve(v);
        let konst = |v: Value| iconst_sext(f, v).map(|k| Linear { base: None, first: k, step: 0 });
        if let Some(k) = self.params.iter().position(|&p| p == v) {
            let step = crate::idiom::step_from(f, self.back[k], v)?;
            let e = f.resolve(self.entry[k]);
            return Some(konst(e).map_or(Linear { base: Some(e), first: 0, step }, |l| Linear { step, ..l }));
        }
        if let Some(l) = konst(v) {
            return Some(l);
        }
        if !self.in_loop(f, v) {
            return Some(Linear { base: Some(v), first: 0, step: 0 });
        }
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.linear(f, arg, fuel),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => {
                let (x, y) = (self.linear(f, x, fuel)?, self.linear(f, y, fuel)?);
                let base = match (x.base, y.base) {
                    (Some(_), Some(_)) => return None,
                    (b, None) | (None, b) => b,
                };
                Some(Linear { base, first: x.first.wrapping_add(y.first), step: x.step.wrapping_add(y.step) })
            }
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => {
                let (x, y) = (self.linear(f, x, fuel)?, self.linear(f, y, fuel)?);
                y.base.is_none().then_some(Linear {
                    base: x.base,
                    first: x.first.wrapping_sub(y.first),
                    step: x.step.wrapping_sub(y.step),
                })
            }
            InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } => {
                let c = iconst_of(f, f.resolve(c))?.1;
                let x = self.linear(f, x, fuel)?;
                (c < u128::from(f.value_type(v).bits()) && x.base.is_none()).then_some(Linear {
                    base: None,
                    first: x.first.wrapping_shl(c as u32),
                    step: x.step.wrapping_shl(c as u32),
                })
            }
            _ => None,
        }
    }
}

/// Constant trip count for a latch-tested `x cc y` loop (`step` per turn,
/// `diff = y - x0` or constant `(x0, y)`), or `None` if unknown or wrapping.
fn trips(ty: Type, cc: IntCC, step: i64, diff: Option<i64>, consts: Option<(i64, i64)>) -> Option<u64> {
    if !ty.is_int() || ty.bits() > 64 || step == 0 {
        return None;
    }
    let step = sext(ty, step as u128);
    let mag = step.unsigned_abs();
    match cc {
        // Exits when `x == y`: modular distance in step direction must divide evenly.
        IntCC::Ne => {
            let d = diff?;
            let ahead = mask(ty, if step > 0 { d as u128 } else { (d as u128).wrapping_neg() });
            ahead.is_multiple_of(mag).then(|| u64::try_from(ahead / mag + 1).ok())?
        }
        IntCC::Eq => None,
        _ => {
            let (x0, y) = consts?;
            let val = |k: i64| if cc.is_signed() { sext(ty, k as u128) } else { mask(ty, k as u128) as i128 };
            let (x0, y) = (val(x0), val(y));
            let (lo, hi) = if cc.is_signed() {
                let smax = crate::fold::signed_max_bits(ty) as i128;
                (-smax - 1, smax)
            } else {
                (0, mask(ty, u128::MAX) as i128)
            };
            // First failing value `limit` must be reached without wrapping.
            let (up, limit) = match cc {
                IntCC::Ult | IntCC::Slt => (true, y),
                IntCC::Ule | IntCC::Sle => (true, y + 1),
                IntCC::Ugt | IntCC::Sgt => (false, y),
                IntCC::Uge | IntCC::Sge => (false, y - 1),
                IntCC::Eq | IntCC::Ne => unreachable!(),
            };
            if up != (step > 0) {
                return None;
            }
            let gap = if up { limit - x0 } else { x0 - limit };
            if gap <= 0 {
                return Some(1);
            }
            let more = (gap as u128).div_ceil(mag);
            let last = if up { x0 + (more * mag) as i128 } else { x0 - (more * mag) as i128 };
            (lo..=hi).contains(&last).then(|| u64::try_from(more + 1).ok())?
        }
    }
}

struct Fill {
    /// The entering block.
    pre: Block,
    stores: SmallVec<[Inst; 8]>,
    byte: FillByte,
    base: Value,
    /// Where the bytes start, from `base`.
    off: i64,
    len: u64,
}

fn find(f: &Function, cx: &PassCtx, h: Block) -> Option<Fill> {
    if f.entry_block() == Some(h) {
        return None;
    }
    let insts = f.block_insts(h);
    let (&term, body) = insts.split_last()?;
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(term) else { return None };
    let (stay_true, back) = if then_dest.block == h { (true, then_dest) } else { (false, else_dest) };
    // One block enters, by a jump.
    let ana = analyses(f);
    let mut outside = ana.cfg.preds(h).iter().copied().filter(|&p| p != h);
    let pre = outside.next()?;
    if outside.any(|p| p != pre) {
        return None;
    }
    let InstData::Jump { dest } = *f.inst(f.terminator(pre)?) else { return None };
    let params = f.block_params(h);
    let (back, entry) = (f.list(back.args), f.list(dest.args));
    if dest.block != h || back.len() != params.len() || entry.len() != params.len() {
        return None;
    }
    let lp = Counted { h, params, back, entry };
    // Loop may only exit via latch and contain no volatile, trapping, or sync ops.
    let mut mem: SmallVec<[Inst; 16]> = SmallVec::new();
    for &i in body {
        match *f.inst(i) {
            InstData::Load { flags, .. } | InstData::Store { flags, .. } => {
                if flags.contains(MemFlags::VOLATILE) || (f.ptr_32 && !flags.contains(MemFlags::NOTRAP)) {
                    return None;
                }
                mem.push(i);
            }
            InstData::MemOp { .. } if !f.ptr_32 => mem.push(i),
            InstData::Call { callee, .. } if is_pure_backend_intrinsic(cx.decls.func(callee)) => {}
            ref d if d.is_pure() => {}
            _ => return None,
        }
    }
    // The number of turns.
    let &InstData::Icmp { cc, args: [x, y] } = f.value_inst_data(f.resolve(cond))? else { return None };
    let cc = if stay_true { cc } else { cc.inverse() };
    let ty = f.value_type(x);
    let pty = f.ptr_ty();
    let count = [(x, y, cc), (y, x, cc.swap())].into_iter().find_map(|(x, y, cc)| {
        let mut fuel = 32;
        let (lx, ly) = (lp.linear(f, x, &mut fuel)?, lp.linear(f, y, &mut fuel)?);
        if lx.step == 0 || ly.step != 0 {
            return None;
        }
        // Initial value: constant or pointer-width base+offset via `decompose`.
        let place = |l: Linear| match l.base {
            None => Some((None, l.first)),
            Some(b) if f.value_type(b) == pty => match decompose(f, b, l.first) {
                (Base::Unknown, _) => None,
                (base, off) => Some((Some(base), off)),
            },
            Some(b) => Some((Some(Base::Val(f.resolve(b))), l.first)),
        };
        let (px, py) = (place(lx)?, place(ly)?);
        let diff = (px.0 == py.0).then(|| py.1.wrapping_sub(px.1));
        let consts = (px.0.is_none() && py.0.is_none()).then_some((px.1, py.1));
        trips(ty, cc, lx.step, diff, consts)
    })?;
    // Candidate stores writing a loop-invariant byte at positive stride.
    struct Cand {
        inst: Inst,
        byte: FillByte,
        base: Value,
        step: i64,
        off: i64,
        size: i64,
    }
    let mut cands: SmallVec<[Cand; 8]> = SmallVec::new();
    for &i in &mem {
        let InstData::Store { value, addr, offset, .. } = *f.inst(i) else { continue };
        let vty = f.value_type(value);
        if !matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64) {
            continue;
        }
        let Some(byte) = FillByte::from_store(f, value, !lp.in_loop(f, value)) else { continue };
        let mut fuel = 32;
        let Some(l) = lp.linear(f, addr, &mut fuel) else { continue };
        let step = sext(pty, l.step as u128) as i64;
        let (Some(base), true) = (l.base, step > 0) else { continue };
        let off = sext(pty, l.first.wrapping_add(i64::from(offset)) as u128) as i64;
        cands.push(Cand { inst: i, byte, base, step, off, size: i64::from(vty.bytes()) });
    }
    if cands.is_empty() {
        return None;
    }
    let alias = AliasInfo::compute_cx(f, cx);
    'groups: for k in 0..cands.len() {
        let c = &cands[k];
        let same = |o: &Cand| o.byte == c.byte && o.base == c.base && o.step == c.step;
        if cands[..k].iter().any(same) {
            continue;
        }
        // Together they write `step` adjacent bytes per turn.
        let mut group: SmallVec<[&Cand; 8]> = cands[k..].iter().filter(|o| same(o)).collect();
        group.sort_by_key(|o| o.off);
        let mut end = group[0].off;
        for o in &group {
            if o.off != end {
                continue 'groups;
            }
            end = o.off.checked_add(o.size)?;
        }
        let Some(len) = u64::try_from(c.step).ok().and_then(|s| s.checked_mul(count)).filter(|&n| n <= MAX_FILL) else { continue };
        if end - group[0].off != c.step || !(-(MAX_FILL as i64)..=MAX_FILL as i64).contains(&group[0].off) {
            continue;
        }
        let range = loc(f, c.base, group[0].off, len);
        if range.base == Base::Unknown {
            continue;
        }
        // Reject if any other memory op in the loop may alias the filled range.
        let apart = |i: Inst, addr: Value, off: i64, size: u64| !alias.may_alias_at(h, i, &loc(f, addr, off, size), &range);
        let (lo, hi) = (i128::from(group[0].off), i128::from(group[0].off) + i128::from(len));
        let beside = |o: &Cand| {
            let (from, to) = (i128::from(o.off), i128::from(o.off) + i128::from(count - 1) * i128::from(o.step) + i128::from(o.size));
            o.base == c.base && (to <= lo || hi <= from) && to - from <= i128::from(MAX_FILL)
        };
        for &i in &mem {
            if group.iter().any(|o| o.inst == i) || cands.iter().any(|o| o.inst == i && beside(o)) {
                continue;
            }
            let ok = match *f.inst(i) {
                InstData::Load { ty, addr, offset, .. } => apart(i, addr, i64::from(offset), u64::from(ty.bytes())),
                InstData::Store { value, addr, offset, .. } => apart(i, addr, i64::from(offset), u64::from(f.value_type(value).bytes())),
                InstData::MemOp { kind, args: [d, s, n] } => {
                    let n = iconst_of(f, f.resolve(n)).map_or(u64::MAX, |(_, k)| k as u64);
                    apart(i, d, 0, n) && (kind == MemOpKind::Set || apart(i, s, 0, n))
                }
                _ => unreachable!(),
            };
            if !ok {
                continue 'groups;
            }
        }
        return Some(Fill { pre, stores: group.iter().map(|o| o.inst).collect(), byte: c.byte, base: c.base, off: group[0].off, len });
    }
    None
}

fn apply(f: &mut Function, h: Block, fill: &Fill) {
    let pty = f.ptr_ty();
    let mut pre: Vec<Inst> = Vec::new();
    let byte = fill.byte.materialize(f, &mut pre);
    let konst = |f: &mut Function, pre: &mut Vec<Inst>, k: u64| {
        let (i, v) = make_const(f, pty, mask(pty, u128::from(k))).unwrap();
        pre.push(i);
        v
    };
    let dst = if fill.off == 0 {
        fill.base
    } else {
        let off = konst(f, &mut pre, fill.off as u64);
        let (i, v) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [fill.base, off] }, pty);
        pre.push(i);
        v
    };
    let len = konst(f, &mut pre, fill.len);
    pre.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [dst, byte, len] }, &[]));
    let insts = &mut f.blocks[fill.pre.index()].insts;
    let term = insts.pop().unwrap();
    insts.extend(pre);
    insts.push(term);
    f.blocks[h.index()].insts.retain(|i| !fill.stores.contains(i));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::OptLevel;
    use crate::test_util::{body, check_shared_buf_kernel, fill_bytes, opt, parse, run_pass_fn};
    use forge_interp::Val;

    const BUILDER: &str = "\
decl @sink(i64) import nounwind\nfunc @f(ptr, i8) -> i64 export {\n  ss0 = slot 8 align 8\n\
block0(base: ptr, byte: i8):\n  zero = iconst.i64 0\n  c64 = iconst.i64 64\n  cnt = stack_addr ss0\n  store notrap zero, cnt\n  jump block1(zero)\n\
block1(i: i64):\n  k = iconst.i8 0\n  addr = iadd base, i\n  store notrap k, addr\n  one = iconst.i64 1\n  n = load.i64 notrap cnt\n  n1 = iadd n, one\n  store notrap n1, cnt\n  last = iconst.i64 63\n  done = icmp eq i, last\n  next = iadd i, one\n  brif done, block2, block1(next)\n\
block2:\n  r = load.i64 notrap cnt\n  return r\n}";

    const WALK: &str = "\
func @f(ptr, i8) -> i64 export {\n  ss0 = slot 8 align 8\n\
block0(base: ptr, byte: i8):\n  cnt = stack_addr ss0\n  zero = iconst.i64 0\n  c64 = iconst.i64 64\n  end = iadd base, c64\n  store notrap zero, cnt\n  jump block1(base)\n\
block1(p: ptr):\n  store notrap zero, p\n  store notrap zero, p+8\n  one = iconst.i64 1\n  n = load.i64 notrap cnt\n  n1 = iadd n, one\n  store notrap n1, cnt\n  c16 = iconst.i64 16\n  q = iadd p, c16\n  more = icmp ne q, end\n  brif more, block1(q), block2\n\
block2:\n  r = load.i64 notrap cnt\n  return r\n}";

    fn ops(m: &Module, op: &str) -> usize {
        body(m, "f").layout_insts().filter(|&(_, i)| body(m, "f").inst(i).opcode_name() == op).count()
    }

    fn check_buf(before: &Module, after: &Module, bytes: &[u8]) {
        let init = fill_bytes(1, 160);
        for &b in bytes {
            check_shared_buf_kernel(before, after, "f", &init, |p| vec![Val::ptr(p + 32), Val::i8(b as i8)]);
        }
    }

    fn filled(src: &str, len: u64) -> Module {
        let (orig, m, changed) = run_pass_fn(src, "f", "loop_fill", OptLevel::O3);
        assert!(changed, "{src}");
        let f = body(&m, "f");
        let lens: Vec<u128> = f.block_insts(f.layout[0]).iter().filter_map(|&i| match *f.inst(i) {
            InstData::MemOp { kind: MemOpKind::Set, args: [_, _, n] } => Some(iconst_of(f, n).unwrap().1),
            _ => None,
        }).collect();
        assert_eq!(lens, [u128::from(len)], "{f}");
        check_buf(&orig, &m, &[0, 0x5a, 0xff]);
        m
    }

    fn kept(src: &str) {
        assert!(!run_pass_fn(src, "f", "loop_fill", OptLevel::O3).2, "{src}");
    }

    #[test]
    fn fills_and_rejections() {
        let m = filled(BUILDER, 64);
        assert_eq!((ops(&m, "store"), ops(&m, "load"), ops(&m, "brif"), ops(&m, "iadd")), (2, 2, 1, 2));
        assert_eq!(ops(&filled(WALK, 64), "store"), 2);

        let scaled = BUILDER
            .replace("k = iconst.i8 0\n  addr = iadd base, i", "k = iconst.i16 0x0707\n  sh = iconst.i64 1\n  idx = ishl i, sh\n  addr = iadd base, idx")
            .replace("done = icmp eq i, last\n  next = iadd i, one\n  brif done, block2, block1(next)", "next = iadd i, one\n  ten = iconst.i64 10\n  more = icmp ult next, ten\n  brif more, block1(next), block2");
        let down = WALK
            .replace("jump block1(base)", "jump block1(base, c64)")
            .replace("block1(p: ptr):", "block1(p: ptr, left: i64):")
            .replace("more = icmp ne q, end\n  brif more, block1(q), block2", "c8 = iconst.i64 8\n  rest = isub left, c8\n  more = icmp ne rest, zero\n  brif more, block1(q, rest), block2");
        for (src, len) in [
            (BUILDER.replace("store notrap k, addr", "store notrap byte, addr"), 64),
            (BUILDER.replace("cnt = stack_addr ss0", "cnt = iadd base, c64"), 64),
            (BUILDER.replace("n1 = iadd n, one", "old = load.i8 notrap base+70\n  n1 = iadd n, one"), 64),
            (scaled.clone(), 20),
            (down, 128),
            (WALK.replace("jump block1(base)", "c32 = iconst.i64 32\n  from = iadd base, c32\n  jump block1(from)"), 32),
        ] {
            filled(&src, len);
        }

        // Remaining count-only loop disappears at O2; two disjoint fills emit two memsets.
        let zero_ret = BUILDER.replace("return r", "return zero");
        let m_o2 = opt(&zero_ret, OptLevel::O2);
        assert_eq!((ops(&m_o2, "brif"), ops(&m_o2, "load")), (0, 0));
        check_buf(&parse(&zero_ret), &m_o2, &[0]);
        let apart = BUILDER.replace("store notrap k, addr", "store notrap k, addr\n  store notrap byte, addr+64");
        let (orig_apart, m_apart, changed) = run_pass_fn(&apart, "f", "loop_fill", OptLevel::O3);
        assert!(changed);
        assert_eq!((ops(&m_apart, "memset"), ops(&m_apart, "store")), (2, 2));
        check_buf(&orig_apart, &m_apart, &[0, 0x5a]);

        // Reject unknown/misaligned bounds, aliasing, effects, traps, multi-entry, gaps, and mixed bytes.
        for bad in [
            BUILDER.replace("  last = iconst.i64 63\n", "").replace("  jump block1(zero)", "  last = load.i64 notrap base+80\n  jump block1(zero)"),
            BUILDER.replace("next = iadd i, one", "two = iconst.i64 2\n  next = iadd i, two"),
            WALK.replace("end = iadd base, c64", "c60 = iconst.i64 60\n  end = iadd base, c60"),
            scaled.replace("icmp ult next, ten", "icmp ugt next, ten"),
            WALK.replace("end = iadd base, c64", "end = load.i64 notrap base+80"),
            BUILDER.replace("cnt = stack_addr ss0", "c56 = iconst.i64 57\n  cnt = iadd base, c56"),
            BUILDER.replace("cnt = stack_addr ss0", "cnt = load.i64 notrap base+72"),
            BUILDER.replace("n1 = iadd n, one", "old = load.i8 notrap base+63\n  n1 = iadd n, one"),
            BUILDER.replace("n1 = iadd n, one", "memcpy cnt, base, one\n  n1 = iadd n, one"),
            BUILDER.replace("n1 = iadd n, one", "memset base, byte, n\n  n1 = iadd n, one"),
            BUILDER.replace("store notrap k, addr", "store volatile k, addr"),
            BUILDER.replace("load.i64 notrap cnt\n  n1", "load.i64 volatile cnt\n  n1"),
            BUILDER.replace("n1 = iadd n, one", "call @sink(n)\n  n1 = iadd n, one"),
            BUILDER.replace("n1 = iadd n, one", "t = udiv n, i\n  n1 = iadd n, one"),
            BUILDER.replace("jump block1(zero)", "brif byte, block1(zero), block1(c64)"),
            BUILDER.replace("addr = iadd base, i", "idx = ishl i, one0\n  addr = iadd base, idx").replace("  jump block1(zero)", "  one0 = iconst.i64 1\n  jump block1(zero)"),
            BUILDER.replace("store notrap k, addr", "store notrap i, addr"),
            WALK.replace("store notrap zero, p+8", "store notrap zero, p+4"),
            WALK.replace("store notrap zero, p+8", "store.i32 notrap zero32, p+12").replace("  jump block1(base)", "  zero32 = iconst.i32 0\n  jump block1(base)"),
            WALK.replace("store notrap zero, p+8", "store notrap c64, p+8"),
            WALK.replace("store notrap zero, p+8", "store notrap ones, p+8").replace("  jump block1(base)", "  ones = iconst.i64 -1\n  jump block1(base)"),
        ] {
            kept(&bad);
        }
    }

    #[test]
    fn ptr32_fills_need_accesses_that_cannot_trap() {
        let src = "ptr32\nfunc @f(i32, i8) -> i32 export {\n  ss0 = slot 4 align 4\n\
            block0(base: i32, byte: i8):\n  cnt = stack_addr ss0\n  zero = iconst.i32 0\n  store notrap zero, cnt\n  jump block1(zero)\n\
            block1(i: i32):\n  addr = iadd base, i\n  store notrap byte, addr-2\n  one = iconst.i32 1\n\
              n = load.i32 notrap cnt\n  n1 = iadd n, one\n  store notrap n1, cnt\n  last = iconst.i32 15\n\
              done = icmp eq i, last\n  next = iadd i, one\n  brif done, block2, block1(next)\n\
            block2:\n  r = load.i32 notrap cnt\n  return r\n}";
        let (_, m, changed) = run_pass_fn(src, "f", "loop_fill", OptLevel::O3);
        assert!(changed);
        let f = body(&m, "f");
        let [dst, _, len] = f.layout_insts().find_map(|(_, i)| match *f.inst(i) {
            InstData::MemOp { kind: MemOpKind::Set, args } => Some(args),
            _ => None,
        }).unwrap();
        assert_eq!((f.value_type(dst), f.value_type(len), iconst_of(f, len).unwrap().1), (Type::I32, Type::I32, 16));
        assert!(f.layout_insts().any(|(_, i)| matches!(*f.inst(i), InstData::Iconst { ty: Type::I32, imm: 0xffff_fffe })), "{f}");
        for bad in [
            src.replace("store notrap byte", "store byte"),
            src.replace("n = load.i32 notrap cnt", "n = load.i32 cnt"),
            // Offset wrapping 2^32 aliases `base + i`; i64 counter must not truncate bound.
            src.replace("  store notrap byte, addr-2", "  min = iconst.i32 -2147483648\n  far = iadd addr, min\n  k = iconst.i8 0\n  store notrap k, far-2147483648\n  store notrap byte, addr-2"),
            "ptr32\nfunc @f(i32, i64) export {\nblock0(base: i32, n: i64):\n  delta = iconst.i64 4294967312\n  bound = iadd n, delta\n  jump block1(n, base)\nblock1(i: i64, p: i32):\n  k = iconst.i8 0\n  store notrap k, p\n  one32 = iconst.i32 1\n  p1 = iadd p, one32\n  one64 = iconst.i64 1\n  i1 = iadd i, one64\n  done = icmp eq i, bound\n  brif done, block2, block1(i1, p1)\nblock2:\n  return\n}".to_string(),
        ] {
            kept(&bad);
        }
    }

    #[test]
    fn trip_counts() {
        use IntCC::*;
        for (ty, step, diff, want) in [
            (Type::I64, 1, 63, Some(64)), (Type::I64, 16, 48, Some(4)), (Type::I64, -1, -64, Some(65)),
            (Type::I64, 1, 0, Some(1)), (Type::I64, 2, 63, None), (Type::I64, -16, 60, None),
            (Type::I8, 1, 4 - 250, Some(11)),
        ] {
            assert_eq!(trips(ty, Ne, step, Some(diff), None), want);
        }
        assert_eq!(trips(Type::I64, Ne, 1, None, Some((0, 63))), None);
        assert_eq!(trips(Type::I64, Eq, 1, Some(3), Some((0, 3))), None);
        for (ty, cc, step, x0, y, want) in [
            (Type::I64, Ult, 1, 1, 10, Some(10)), (Type::I64, Ult, 3, 0, 10, Some(5)),
            (Type::I64, Ule, 3, 0, 9, Some(5)), (Type::I64, Slt, 1, -3, 2, Some(6)),
            (Type::I64, Ugt, -1, 10, 0, Some(11)), (Type::I64, Sge, -2, 5, -5, Some(7)),
            (Type::I64, Ult, 1, 10, 5, Some(1)), (Type::I8, Ult, 100, 0, 250, None),
            (Type::I8, Ult, 100, 0, 150, Some(3)), (Type::I64, Ule, 1, 0, -1, None),
            (Type::I8, Sle, 1, 0, 127, None), (Type::I64, Uge, -1, 10, 0, None),
            (Type::I8, Sgt, -100, 100, -120, None), (Type::I64, Ult, -1, 5, 10, None),
            (Type::I64, Ugt, 1, 5, 0, None), (Type::I64, Ult, 0, 0, 10, None),
        ] {
            assert_eq!(trips(ty, cc, step, None, Some((x0, y))), want);
        }
    }
}
