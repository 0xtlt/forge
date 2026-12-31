//! Loops on bytes and half words that compute in `i32` do so in lanes of
//! their own width (for `loop_vectorize`).
//!
//! C promotes a `uint8_t` to `int` before it computes with it, so
//! `d[i] = (a[i] * 3) >> 2` on bytes is
//!
//! ```text
//! x = uext.i32 a ; y = imul x, 3 ; z = sshr y, 2 ; r = trunc.i8 z
//! ```
//!
//! and four lanes of 32 bits hold what sixteen of 8 would. Only the low bits
//! of the result are stored. The low bits of a sum or a product depend on the
//! low bits of the operands alone, and a shift right, a comparison, a minimum
//! or a maximum gives the same in 16 bits when the numbers it reads fit
//! there, which the ranges of the extended elements show (`x * 3` is at most
//! 765): the expression is computed in `i8` or `i16` from the start.
//!
//! The scalar loop gains nothing from it, so the vectorizer tries the change
//! on a copy of the function and keeps it only with a vector loop on narrower
//! lanes.

use forge_ir::*;
use rustc_hash::{FxHashMap, FxHashSet};
use smallvec::SmallVec;

use crate::util::{iconst_of, make_const, make1, mask, resolve_aliases, sext};

/// Most values of one expression.
const MAX_VALUES: usize = 48;

/// `f` with the `i32` expressions of the loop of `blocks` (in dominance
/// order) that end in a truncation computed in narrower integers, or `None`
/// when there is none, or not all of an expression can be.
pub(crate) fn narrowed(f: &Function, blocks: &[Block], x86_64: bool) -> Option<Function> {
    let mut in_loop: FxHashMap<Inst, Block> = FxHashMap::default();
    let (mut extends, mut roots) = (false, SmallVec::<[(Inst, Type, Value); 4]>::new());
    for &b in blocks {
        for &i in f.block_insts(b) {
            in_loop.insert(i, b);
            match *f.inst(i) {
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, ty: Type::I32, .. } => extends = true,
                InstData::Unary { op: UnaryOp::Trunc, ty: ty @ (Type::I8 | Type::I16), arg } if f.value_type(arg) == Type::I32 => {
                    roots.push((i, ty, f.resolve(arg)));
                }
                _ => {}
            }
        }
    }
    if !extends || roots.is_empty() {
        return None;
    }
    let mut e = Expr { f, in_loop: &in_loop, x86_64, ranges: FxHashMap::default(), lanes: Type::I8, seen: FxHashSet::default() };
    // The narrowest lanes that do for every expression that can be narrowed.
    let mut chosen: SmallVec<[(Inst, Type, Value); 4]> = SmallVec::new();
    for lanes in [Type::I8, Type::I16] {
        (e.lanes, e.seen) = (lanes, FxHashSet::default());
        chosen = roots.iter().copied().filter(|&(_, ty, _)| ty.bits() <= lanes.bits()).collect();
        if chosen.len() == roots.len() && chosen.iter().all(|&(_, _, v)| e.fits(v)) && !e.read_elsewhere(&chosen) {
            break;
        }
        chosen.clear();
    }
    if chosen.is_empty() {
        return None;
    }
    let lanes = e.lanes;
    let old: Vec<Value> = e.seen.iter().copied().collect();
    let ranges = std::mem::take(&mut e.ranges);
    let mut dead: FxHashSet<Inst> = old.iter().filter_map(|&v| f.value_inst(v)).filter(|i| in_loop.contains_key(i)).collect();
    let mut g = f.clone();
    let mut n = Narrow { f: &mut g, in_loop: &in_loop, ranges: &ranges, lanes, made: FxHashMap::default(), new: Vec::new() };
    for (root, ty, v) in chosen {
        let low = n.low_bits(v);
        let new = std::mem::take(&mut n.new);
        let b = in_loop[&root];
        let at = n.f.block_insts(b).iter().position(|&i| i == root).expect("an instruction of the block");
        n.f.blocks[b.index()].insts.splice(at..at, new);
        if ty == lanes {
            let r = n.f.first_result(root);
            n.f.replace_uses(r, low);
            dead.insert(root);
        } else {
            *n.f.inst_mut(root) = InstData::Unary { op: UnaryOp::Trunc, ty, arg: low };
        }
    }
    resolve_aliases(&mut g);
    // What only the old expressions read is gone with them.
    for (_, i) in g.layout_insts().filter(|&(_, i)| !dead.contains(&i)).collect::<Vec<_>>() {
        g.for_each_arg(i, |v| {
            if let ValueDef::Result(d, _) = g.value_def(v) {
                dead.remove(&d);
            }
        });
    }
    // (An extension with another reader stays, and what it reads is a load.)
    for &b in blocks {
        g.blocks[b.index()].insts.retain(|i| !dead.contains(i));
    }
    Some(g)
}

/// A range of `i32` numbers, as signed ones.
type Range = (i64, i64);

struct Expr<'a> {
    f: &'a Function,
    in_loop: &'a FxHashMap<Inst, Block>,
    x86_64: bool,
    ranges: FxHashMap<Value, Option<Range>>,
    /// The type to compute in.
    lanes: Type,
    /// The `i32` values of the expressions, and the comparisons in them.
    seen: FxHashSet<Value>,
}

fn i32_range(lo: i64, hi: i64) -> Option<Range> {
    (lo >= i64::from(i32::MIN) && hi <= i64::from(i32::MAX)).then_some((lo, hi))
}

/// Whether the numbers of `r` are all unsigned or all signed ones of `lanes`.
fn unsigned_fit(r: Range, lanes: Type) -> bool {
    r.0 >= 0 && r.1 < 1 << lanes.bits()
}
fn signed_fit(r: Range, lanes: Type) -> bool {
    let half = 1i64 << (lanes.bits() - 1);
    r.0 >= -half && r.1 < half
}

/// Both are numbers of one kind: `Some(true)` for unsigned ones.
fn common_fit(a: Option<Range>, b: Option<Range>, lanes: Type) -> Option<bool> {
    let (a, b) = (a?, b?);
    if signed_fit(a, lanes) && signed_fit(b, lanes) {
        Some(false)
    } else {
        (unsigned_fit(a, lanes) && unsigned_fit(b, lanes)).then_some(true)
    }
}

impl Expr<'_> {
    /// The range of the `i32` value `v`, if it is known not to be all of them.
    fn range(&mut self, v: Value, depth: u32) -> Option<Range> {
        let v = self.f.resolve(v);
        if let Some(&r) = self.ranges.get(&v) {
            return r;
        }
        let r = if depth > 32 { None } else { self.find_range(v, depth + 1) };
        self.ranges.insert(v, r);
        r
    }

    fn find_range(&mut self, v: Value, depth: u32) -> Option<Range> {
        let f = self.f;
        if let Some((_, k)) = iconst_of(f, v) {
            let k = sext(Type::I32, k) as i64;
            return Some((k, k));
        }
        let constant = |v: Value| iconst_of(f, v).map(|(_, k)| (k % 32) as u32);
        match *f.value_inst_data(v)? {
            InstData::Unary { op, arg, .. } => {
                let bits = f.value_type(arg).bits();
                match op {
                    UnaryOp::Uext if bits <= 16 => Some((0, (1 << bits) - 1)),
                    UnaryOp::Sext if bits <= 16 => Some((-(1 << (bits - 1)), (1 << (bits - 1)) - 1)),
                    UnaryOp::Ineg => self.range(arg, depth).and_then(|(lo, hi)| i32_range(-hi, -lo)),
                    UnaryOp::Bnot => self.range(arg, depth).map(|(lo, hi)| (!hi, !lo)),
                    _ => None,
                }
            }
            InstData::Binary { op: BinaryOp::Ushr, args: [a, k] } => {
                let k = constant(k)?;
                match self.range(a, depth) {
                    Some((lo, hi)) if lo >= 0 => Some((lo >> k, hi >> k)),
                    _ => (k > 0).then(|| (0, i64::from(u32::MAX >> k))),
                }
            }
            InstData::Binary { op, args: [a, b] } => {
                let (ra, rb) = (self.range(a, depth), self.range(b, depth));
                let shift = constant(b);
                let positive = |r: Option<Range>| r.filter(|r| r.0 >= 0);
                match op {
                    BinaryOp::Band => match (positive(ra), positive(rb)) {
                        (Some(a), Some(b)) => Some((0, a.1.min(b.1))),
                        (a, b) => a.or(b).map(|r| (0, r.1)),
                    },
                    BinaryOp::Umin if positive(ra).is_none() || positive(rb).is_none() => positive(ra).or(positive(rb)).map(|r| (0, r.1)),
                    _ => {
                        let ((al, ah), (bl, bh)) = (ra?, rb?);
                        let positive = al >= 0 && bl >= 0;
                        match op {
                            BinaryOp::Iadd => i32_range(al + bl, ah + bh),
                            BinaryOp::Isub => i32_range(al - bh, ah - bl),
                            BinaryOp::Imul => {
                                let p = [al * bl, al * bh, ah * bl, ah * bh];
                                i32_range(*p.iter().min().unwrap(), *p.iter().max().unwrap())
                            }
                            BinaryOp::Bor | BinaryOp::Bxor if positive => Some((0, ((ah.max(bh) + 1) as u64).next_power_of_two() as i64 - 1)),
                            BinaryOp::Ishl => shift.and_then(|k| i32_range(al << k, ah << k)),
                            BinaryOp::Sshr => shift.map(|k| (al >> k, ah >> k)),
                            BinaryOp::Smin => Some((al.min(bl), ah.min(bh))),
                            BinaryOp::Smax => Some((al.max(bl), ah.max(bh))),
                            BinaryOp::Umin if positive => Some((al.min(bl), ah.min(bh))),
                            BinaryOp::Umax if positive => Some((al.max(bl), ah.max(bh))),
                            _ => None,
                        }
                    }
                }
            }
            InstData::Select { args: [a, b], .. } => {
                let ((al, ah), (bl, bh)) = (self.range(a, depth)?, self.range(b, depth)?);
                Some((al.min(bl), ah.max(bh)))
            }
            _ => None,
        }
    }

    /// The low bits of `v` can be computed in `lanes`.
    fn fits(&mut self, v: Value) -> bool {
        let f = self.f;
        let v = f.resolve(v);
        // A constant, or a value of no lanes: truncated.
        let Some(i) = f.value_inst(v).filter(|i| self.in_loop.contains_key(i)) else { return true };
        if matches!(f.inst(i), InstData::Iconst { .. }) || !self.seen.insert(v) {
            return true;
        }
        if self.seen.len() > MAX_VALUES {
            return false;
        }
        let lanes = self.lanes;
        match *f.inst(i) {
            InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, arg, .. } => f.value_type(arg).bits() <= 16,
            InstData::Unary { op: UnaryOp::Ineg | UnaryOp::Bnot, arg, .. } => self.fits(arg),
            InstData::Binary { op, args: [a, b] } => {
                let legal = match op {
                    BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor | BinaryOp::Bxor => true,
                    // x86-64 multiplies no bytes.
                    BinaryOp::Imul => !(self.x86_64 && lanes == Type::I8),
                    BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr => {
                        let Some((_, k)) = iconst_of(f, b) else { return false };
                        let room = k % 32 < u128::from(lanes.bits());
                        let r = self.range(a, 0);
                        // (The value's shift is the lane's, too: no copy of the amount.)
                        return room
                            && match op {
                                BinaryOp::Ishl => true,
                                BinaryOp::Ushr => r.is_some_and(|r| unsigned_fit(r, lanes)),
                                // (Nor does it shift signed ones.)
                                _ => r.is_some_and(|r| unsigned_fit(r, lanes) || (signed_fit(r, lanes) && !(self.x86_64 && lanes == Type::I8))),
                            }
                            && self.fits(a);
                    }
                    BinaryOp::Smin | BinaryOp::Smax | BinaryOp::Umin | BinaryOp::Umax => {
                        let (ra, rb) = (self.range(a, 0), self.range(b, 0));
                        common_fit(ra, rb, lanes).is_some()
                    }
                    _ => false,
                };
                legal && self.fits(a) && self.fits(b)
            }
            InstData::Select { cond, args: [a, b] } => self.condition_fits(cond) && self.fits(a) && self.fits(b),
            _ => false,
        }
    }

    /// A comparison of `i32` numbers becomes one of `lanes`; any other stays.
    fn condition_fits(&mut self, cond: Value) -> bool {
        let f = self.f;
        let cond = f.resolve(cond);
        match f.value_inst_data(cond) {
            Some(&InstData::Icmp { args: [a, b], .. }) if f.value_type(a) == Type::I32 => {
                let (ra, rb) = (self.range(a, 0), self.range(b, 0));
                self.seen.insert(cond);
                common_fit(ra, rb, self.lanes).is_some() && self.fits(a) && self.fits(b)
            }
            _ => true,
        }
    }

    /// Whether something else than the expressions of `roots` reads a value
    /// computed in them: the wide lanes would be needed as well. (Not so for
    /// the extended elements themselves.)
    fn read_elsewhere(&self, roots: &[(Inst, Type, Value)]) -> bool {
        let f = self.f;
        let computed = |v: Value| {
            let v = f.resolve(v);
            self.seen.contains(&v) && !matches!(f.value_inst_data(v), Some(InstData::Unary { op: UnaryOp::Uext | UnaryOp::Sext, .. }))
        };
        f.layout_insts().any(|(_, i)| {
            let own = roots.iter().any(|r| r.0 == i) || (f.num_results(i) == 1 && self.seen.contains(&f.first_result(i)));
            let mut reads = false;
            f.for_each_arg(i, |v| reads |= computed(v));
            reads && !own
        })
    }
}

/// Makes the expressions that [`Expr::fits`] accepted.
struct Narrow<'a> {
    f: &'a mut Function,
    in_loop: &'a FxHashMap<Inst, Block>,
    ranges: &'a FxHashMap<Value, Option<Range>>,
    lanes: Type,
    made: FxHashMap<Value, Value>,
    new: Vec<Inst>,
}

impl Narrow<'_> {
    fn push(&mut self, d: InstData, ty: Type) -> Value {
        let (i, v) = make1(self.f, d, ty);
        self.new.push(i);
        v
    }

    fn constant(&mut self, k: u128) -> Value {
        let (i, v) = make_const(self.f, self.lanes, mask(self.lanes, k)).expect("integer constant");
        self.new.push(i);
        v
    }

    fn unsigned(&self, a: Value, b: Value) -> bool {
        let range = |v: Value| self.ranges.get(&self.f.resolve(v)).copied().flatten();
        common_fit(range(a), range(b), self.lanes).expect("checked to fit")
    }

    /// The low bits of `v`, all that `v` is where its range fits.
    fn low_bits(&mut self, v: Value) -> Value {
        let v = self.f.resolve(v);
        if let Some(&n) = self.made.get(&v) {
            return n;
        }
        let ty = self.lanes;
        let inside = self.f.value_inst(v).is_some_and(|i| self.in_loop.contains_key(&i));
        let n = if let Some((_, k)) = iconst_of(self.f, v) {
            self.constant(k)
        } else if !inside {
            self.push(InstData::Unary { op: UnaryOp::Trunc, ty, arg: v }, ty)
        } else {
            match *self.f.value_inst_data(v).expect("an instruction") {
                InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } => {
                    let from = self.f.value_type(arg).bits();
                    let op = match from.cmp(&ty.bits()) {
                        std::cmp::Ordering::Less => op,
                        std::cmp::Ordering::Equal => return arg,
                        std::cmp::Ordering::Greater => UnaryOp::Trunc,
                    };
                    self.push(InstData::Unary { op, ty, arg }, ty)
                }
                InstData::Unary { op, arg, .. } => {
                    let arg = self.low_bits(arg);
                    self.push(InstData::Unary { op, ty, arg }, ty)
                }
                InstData::Binary { op: op @ (BinaryOp::Ishl | BinaryOp::Ushr | BinaryOp::Sshr), args: [a, k] } => {
                    let (_, k) = iconst_of(self.f, k).expect("checked to be a constant");
                    // `Sshr` of numbers that are unsigned ones of the lane.
                    let unsigned = op == BinaryOp::Sshr && self.ranges[&self.f.resolve(a)].is_some_and(|r| unsigned_fit(r, ty));
                    let args = [self.low_bits(a), self.constant(k % 32)];
                    self.push(InstData::Binary { op: if unsigned { BinaryOp::Ushr } else { op }, args }, ty)
                }
                InstData::Binary { op, args: [a, b] } => {
                    let op = match op {
                        BinaryOp::Smin | BinaryOp::Umin | BinaryOp::Smax | BinaryOp::Umax => {
                            // The order of sign-extended numbers as unsigned
                            // ones is that of the numbers themselves.
                            let to_unsigned = self.unsigned(a, b);
                            match op {
                                BinaryOp::Smin if to_unsigned => BinaryOp::Umin,
                                BinaryOp::Smax if to_unsigned => BinaryOp::Umax,
                                _ => op,
                            }
                        }
                        _ => op,
                    };
                    let args = [self.low_bits(a), self.low_bits(b)];
                    self.push(InstData::Binary { op, args }, ty)
                }
                InstData::Select { cond, args: [a, b] } => {
                    let cond = self.condition(cond);
                    let args = [self.low_bits(a), self.low_bits(b)];
                    self.push(InstData::Select { cond, args }, ty)
                }
                _ => unreachable!("checked to fit"),
            }
        };
        self.made.insert(v, n);
        n
    }

    fn condition(&mut self, cond: Value) -> Value {
        let cond = self.f.resolve(cond);
        if let Some(&n) = self.made.get(&cond) {
            return n;
        }
        match self.f.value_inst_data(cond) {
            Some(&InstData::Icmp { cc, args: [a, b] }) if self.f.value_type(a) == Type::I32 => {
                let cc = match cc {
                    IntCC::Slt if self.unsigned(a, b) => IntCC::Ult,
                    IntCC::Sle if self.unsigned(a, b) => IntCC::Ule,
                    IntCC::Sgt if self.unsigned(a, b) => IntCC::Ugt,
                    IntCC::Sge if self.unsigned(a, b) => IntCC::Uge,
                    _ => cc,
                };
                let args = [self.low_bits(a), self.low_bits(b)];
                let n = self.push(InstData::Icmp { cc, args }, Type::I8);
                self.made.insert(cond, n);
                n
            }
            _ => cond,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Interpreter, Val};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    /// Narrows `body`, which computes the `i32` `z` from the bytes `p` and `q`
    /// and stands for a loop, and compares the low bits of `z` (or what `end`
    /// returns) for every `p`. Returns the type computed in.
    #[track_caller]
    fn check_end(body: &str, end: &str, x86_64: bool) -> Option<Type> {
        let src = format!("func @f(i8, i8, i32) -> i32 export {{\nblock0(p: i8, q: i8, t: i32):\n  jump block1\nblock1:\n  {}\n  {end}\n}}\n", body.replace("; ", "\n  "));
        let before = parse_module(&src).unwrap_or_else(|e| panic!("{e}\n{src}"));
        verify_module(&before).unwrap();
        let f = before.bodies[0].as_ref().unwrap();
        let g = narrowed(f, &f.layout[1..], x86_64)?;
        // Nothing is left of the wide expression.
        let widest = |f: &Function| {
            let computed = f.block_insts(f.layout[1]).iter().filter(|&&i| matches!(f.inst(i), InstData::Binary { .. } | InstData::Select { .. }));
            computed.map(|&i| f.value_type(f.first_result(i))).max_by_key(|ty| ty.bits())
        };
        let lanes = widest(&g);
        let mut after = before.clone();
        after.bodies[0] = Some(Box::new(g));
        verify_module(&after).unwrap_or_else(|e| panic!("{e}\n{after}"));
        let (mut old, mut new) = (Interpreter::new(&before), Interpreter::new(&after));
        for p in 0..=255u8 {
            for q in [0, 1, 2, 3, 63, 64, 126, 127, 128, 129, 130, 191, 192, 253, 254, 255u8] {
                for t in [0, 200, -1, 0x1234_5678] {
                    let args = [Val::i8(p as i8), Val::i8(q as i8), Val::i32(t)];
                    let (want, got) = (old.call("f", &args).unwrap(), new.call("f", &args).unwrap());
                    assert_eq!(want, got, "{p}, {q}, {t}\n{before}\n{after}");
                }
            }
        }
        lanes
    }

    #[track_caller]
    fn check(body: &str, to: &str, x86_64: bool) -> Option<Type> {
        check_end(body, &format!("r = trunc.{to} z\n  w = uext.i32 r\n  return w"), x86_64)
    }

    const UNSIGNED: &str = "a = uext.i32 p; b = uext.i32 q; ";
    const SIGNED: &str = "a = sext.i32 p; b = sext.i32 q; ";

    #[test]
    fn the_narrowest_lanes_that_hold_the_expression() {
        let (i8, i16) = (Some(Type::I8), Some(Type::I16));
        for (ext, body, arm, x86) in [
            // The low bits of a sum need no more.
            (UNSIGNED, "z = iadd a, b", i8, i8),
            (SIGNED, "c = isub a, b; d = bxor c, t; z = bnot.i32 d", i8, i8),
            (UNSIGNED, "k = iconst.i32 1000; c = iadd a, k; z = ishl c, b", None, None),
            // x86-64 has no multiply of bytes.
            (UNSIGNED, "z = imul a, b", i8, i16),
            (UNSIGNED, "k = iconst.i32 3; c = imul a, k; s = iconst.i32 2; z = sshr c, s", i16, i16),
            (UNSIGNED, "k = iconst.i32 2; z = sshr a, k", i8, i8),
            // Nor an arithmetic shift of them.
            (SIGNED, "k = iconst.i32 2; z = sshr a, k", i8, i16),
            // The copies of the sign that come down from bits 16 and up.
            (SIGNED, "k = iconst.i32 2; z = ushr a, k", None, None),
            (UNSIGNED, "k = iconst.i32 9; z = sshr a, k", i16, i16),
            (UNSIGNED, "k = iconst.i32 17; z = sshr a, k", None, None),
            // Up to 65535 and one more, as an unsigned number.
            (UNSIGNED, "c = imul a, b; k = iconst.i32 510; d = iadd c, k; s = iconst.i32 8; z = sshr d, s", i16, i16),
            (UNSIGNED, "c = imul a, b; k = iconst.i32 511; d = iadd c, k; s = iconst.i32 8; z = sshr d, s", None, None),
            // Down to -32768 and one less.
            (SIGNED, "k = iconst.i32 8; c = ishl a, k; z = sshr c, k", i16, i16),
            (SIGNED, "k = iconst.i32 8; c = ishl a, k; o = iconst.i32 -1; d = iadd c, o; z = sshr d, k", None, None),
            (SIGNED, "c = imul a, b; s = iconst.i32 7; z = sshr c, s", i16, i16),
            // `t` can be any number: its low bits are known, not its order.
            (UNSIGNED, "z = iadd a, t", i8, i8),
            (UNSIGNED, "c = iadd a, t; s = iconst.i32 1; z = sshr c, s", None, None),
            (UNSIGNED, "k = iconst.i32 127; c = band t, k; d = iadd a, c; s = iconst.i32 1; z = sshr d, s", i16, i16),
        ] {
            assert_eq!(check(&format!("{ext}{body}"), "i8", false), arm, "{ext}{body}");
            assert_eq!(check(&format!("{ext}{body}"), "i8", true), x86, "{ext}{body}");
        }
        // A result of 16 bits takes lanes of 16.
        for x86_64 in [false, true] {
            assert_eq!(check(&format!("{UNSIGNED}z = imul a, b"), "i16", x86_64), i16);
        }
    }

    #[test]
    fn minima_maxima_and_comparisons_keep_the_order() {
        let (i8, i16) = (Some(Type::I8), Some(Type::I16));
        for x86_64 in [false, true] {
            for op in ["smin", "smax", "umin", "umax"] {
                // Unsigned bytes above 127 are negative as signed ones.
                assert_eq!(check(&format!("{UNSIGNED}z = {op} a, b"), "i8", x86_64), i8, "{op}");
                assert_eq!(check(&format!("{SIGNED}z = {op} a, b"), "i8", x86_64), i8, "{op}");
                assert_eq!(check(&format!("{UNSIGNED}k = iconst.i32 255; c = iadd a, b; z = {op} c, k"), "i8", x86_64), i16, "{op}");
                assert_eq!(check(&format!("{UNSIGNED}k = iconst.i32 0; c = isub a, b; z = {op} c, k"), "i8", x86_64), i16, "{op}");
                // One number above 32767 and one below 0.
                assert_eq!(check(&format!("{UNSIGNED}c = imul a, b; o = iconst.i32 1; d = isub b, o; z = {op} c, d"), "i8", x86_64), None, "{op}");
                assert_eq!(check(&format!("{UNSIGNED}z = {op} a, t"), "i8", x86_64), None, "{op}");
            }
            for cc in ["eq", "ne", "slt", "sle", "sgt", "sge", "ult", "ule", "ugt", "uge"] {
                let pick = "k = iconst.i32 7; y = iadd b, k; z = select c, a, y";
                assert_eq!(check(&format!("{UNSIGNED}c = icmp {cc} a, b; {pick}"), "i8", x86_64), i8, "{cc}");
                assert_eq!(check(&format!("{SIGNED}c = icmp {cc} a, b; {pick}"), "i8", x86_64), i8, "{cc}");
                assert_eq!(check(&format!("{UNSIGNED}d = isub a, b; c = icmp {cc} d, b; {pick}"), "i8", x86_64), i16, "{cc}");
                assert_eq!(check(&format!("{UNSIGNED}c = icmp {cc} a, t; {pick}"), "i8", x86_64), None, "{cc}");
            }
        }
    }

    #[test]
    fn a_value_that_something_else_reads_keeps_the_wide_lanes() {
        let body = format!("{UNSIGNED}k = iconst.i32 3; c = iadd a, k; z = iadd c, b");
        let low = "r = trunc.i8 z\n  w = uext.i32 r\n  ";
        for (end, want) in [
            ("return w", Some(Type::I8)),
            // Another reader of an extended element is no reason.
            ("u = iadd.i32 w, w\n  return a", Some(Type::I32)),
            ("return c", None),
            ("return z", None),
        ] {
            assert_eq!(check_end(&body, &format!("{low}{end}"), false), want, "{end}");
        }
        // Two results of one expression, one in wider lanes: the wider do for both.
        let two = "r = trunc.i8 z\n  h = trunc.i16 c\n  w = uext.i32 r\n  v = uext.i32 h\n  x = ishl w, v\n  return x";
        assert!(check_end(&body, two, false).is_some());
    }
}
