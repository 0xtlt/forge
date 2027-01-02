//! Floats that are carried as integers.
//!
//! ```text
//!   v1 = bitcast.i32 x
//!   jump block3(v1)                    jump block3(x)
//!   ..                                 ..
//!   v2 = load.i32 p              =>    v2 = load.f32 p
//!   jump block3(v2)                    jump block3(v2)
//! block3(v3: i32):                   block3(v3: f32):
//!   v4 = bitcast.f32 v3                ..
//! ```
//! A struct of floats is copied a word at a time, so its fields come out of
//! SROA as integers, and each one moves to a general register before a join
//! or a loop and back after it. Values connected by block arguments change
//! type together if the entire set only carries floating-point bits.
//!
//! Keep partial reads of a loaded word separate. Splitting a load can
//! cost more than the move it saves.

use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::util::{edge, edge_mut, iconst_of, make_const, make1, num_edges, resolve_aliases};

const NONE: u32 = u32::MAX;

fn float_of(ty: Type) -> Option<Type> {
    match ty {
        Type::I32 => Some(Type::F32),
        Type::I64 => Some(Type::F64),
        _ => None,
    }
}

fn float_lanes(shape: VecShape) -> Option<VecShape> {
    match shape {
        VecShape::I32x4 => Some(VecShape::F32x4),
        VecShape::I32x8 => Some(VecShape::F32x8),
        VecShape::I32x16 => Some(VecShape::F32x16),
        VecShape::I64x2 => Some(VecShape::F64x2),
        VecShape::I64x4 => Some(VecShape::F64x4),
        VecShape::I64x8 => Some(VecShape::F64x8),
        _ => None,
    }
}

/// The integer that `inst` reads as a float of its width.
fn read_as_float(f: &Function, inst: Inst) -> Option<Value> {
    let InstData::Unary { op: UnaryOp::Bitcast, ty, arg } = *f.inst(inst) else { return None };
    let v = f.resolve(arg);
    (float_of(f.value_type(v)) == Some(ty)).then_some(v)
}

/// A bit-preserving floating-point form for a load or lane extraction.
/// Keep integer selects intact. On x86-64 a CMOV can become a conditional
/// branch if its operands move to floating-point registers.
fn as_float(f: &Function, v: Value) -> Option<InstData> {
    let ty = float_of(f.value_type(v))?;
    match *f.value_inst_data(v)? {
        InstData::Load { flags, addr, offset, .. } if !flags.contains(MemFlags::VOLATILE) => {
            Some(InstData::Load { ty, flags: flags.without(MemFlags::BOOL), addr, offset })
        }
        InstData::ExtractLane { shape, lane, arg } => Some(InstData::ExtractLane { shape: float_lanes(shape)?, lane, arg }),
        _ => None,
    }
}

/// Eligible instructions have a float form. Block parameters can change
/// type when all incoming edges agree.
fn is_free(f: &Function, v: Value) -> bool {
    match f.value_def(v) {
        ValueDef::Param(b, _) => float_of(f.value_type(v)).is_some() && Some(b) != f.entry_block(),
        _ => as_float(f, v).is_some(),
    }
}

/// The integers whose type is free, in sets that are passed to one another.
struct Webs {
    /// Index among the eligible values, or `NONE`.
    number: Vec<u32>,
    values: Vec<Value>,
    parent: Vec<u32>,
    /// Used or set as an integer. Of a set, at its root.
    integer: Vec<bool>,
    /// Read as a float. Of a set, at its root.
    float: Vec<bool>,
}

impl Webs {
    fn new(f: &Function) -> Self {
        let mut number = vec![NONE; f.values.len()];
        let mut values = Vec::new();
        for &b in &f.layout {
            let results = f.block_insts(b).iter().filter(|&&i| f.num_results(i) == 1).map(|&i| f.first_result(i));
            for v in f.block_params(b).iter().copied().chain(results).filter(|&v| is_free(f, v)) {
                number[v.index()] = values.len() as u32;
                values.push(v);
            }
        }
        let n = values.len();
        Self { number, values, parent: (0..n as u32).collect(), integer: vec![false; n], float: vec![false; n] }
    }

    fn get(&self, v: Value) -> Option<usize> {
        self.number.get(v.index()).filter(|&&n| n != NONE).map(|&n| n as usize)
    }

    fn root(&mut self, mut n: usize) -> usize {
        while self.parent[n] as usize != n {
            self.parent[n] = self.parent[self.parent[n] as usize];
            n = self.parent[n] as usize;
        }
        n
    }

    fn mark_integer(&mut self, v: Value) {
        if let Some(n) = self.get(v) {
            let r = self.root(n);
            self.integer[r] = true;
        }
    }

    /// An edge passes `from` to block parameter `to`.
    fn pass(&mut self, f: &Function, from: Value, to: Value) {
        let from = f.resolve(from);
        match (self.get(from), self.get(to)) {
            (Some(a), Some(b)) => {
                let (a, b) = (self.root(a), self.root(b));
                self.parent[a] = b as u32;
                self.integer[b] |= self.integer[a];
                self.float[b] |= self.float[a];
            }
            (Some(_), None) => self.mark_integer(from),
            (None, Some(_)) if Source::of(f, from).is_none() => self.mark_integer(to),
            (None, _) => {}
        }
    }

    fn read(&mut self, f: &Function) {
        for (_, i) in f.layout_insts() {
            if let Some(v) = read_as_float(f, i) {
                if let Some(n) = self.get(v) {
                    let r = self.root(n);
                    self.float[r] = true;
                }
                continue;
            }
            match *f.inst(i) {
                InstData::Store { addr, flags, .. } if !flags.contains(MemFlags::VOLATILE) => self.mark_integer(f.resolve(addr)),
                InstData::InsertLane { shape, .. } if float_lanes(shape).is_some() => {}
                InstData::Jump { .. } | InstData::Invoke { .. } => {}
                InstData::Brif { cond: v, .. } | InstData::Switch { arg: v, .. } => self.mark_integer(f.resolve(v)),
                _ => f.for_each_arg(i, |v| self.mark_integer(f.resolve(v))),
            }
            for e in 0..num_edges(f, i) {
                let dest = edge(f, i, e);
                for (&p, &a) in f.block_params(dest.block).iter().zip(f.list(dest.args)) {
                    self.pass(f, a, p);
                }
            }
        }
    }
}

/// An integer whose bits are at hand as a float.
enum Source {
    Float(Value),
    Const(u128),
}

impl Source {
    fn of(f: &Function, v: Value) -> Option<Self> {
        if let Some((_, bits)) = iconst_of(f, v) {
            return Some(Self::Const(bits));
        }
        let &InstData::Unary { op: UnaryOp::Bitcast, arg, .. } = f.value_inst_data(v)? else { return None };
        let x = f.resolve(arg);
        (Some(f.value_type(x)) == float_of(f.value_type(v))).then_some(Self::Float(x))
    }
}

/// The float for `v`, passed to one of the new values. A constant is made,
/// and left in `consts` to be placed.
fn passed(f: &mut Function, new_of: &FxHashMap<Value, Value>, v: Value, consts: &mut SmallVec<[Inst; 4]>) -> Value {
    let v = f.resolve(v);
    if let Some(&new) = new_of.get(&v) {
        return new;
    }
    match Source::of(f, v).expect("a set with an integer in it stays") {
        Source::Float(x) => x,
        Source::Const(bits) => {
            let (i, c) = make_const(f, float_of(f.value_type(v)).unwrap(), bits).unwrap();
            consts.push(i);
            c
        }
    }
}

/// Gives the integers that only carry floats a float type.
pub(crate) fn retype(f: &mut Function) -> bool {
    if !f.layout_insts().any(|(_, i)| read_as_float(f, i).is_some_and(|v| is_free(f, v))) {
        return false;
    }
    let mut webs = Webs::new(f);
    webs.read(f);
    // Keep the old types valid for aliases left in the body.
    let mut new_of: FxHashMap<Value, Value> = FxHashMap::default();
    for n in 0..webs.values.len() {
        let r = webs.root(n);
        if webs.integer[r] || !webs.float[r] {
            continue;
        }
        let v = webs.values[n];
        let ty = float_of(f.value_type(v)).unwrap();
        let new = if let ValueDef::Param(b, k) = f.value_def(v) {
            let p = f.make_value(ty, ValueDef::Param(b, k));
            f.blocks[b.index()].params[k as usize] = p;
            p
        } else {
            let (i, x) = make1(f, as_float(f, v).unwrap(), ty);
            f.copy_loc(f.value_inst(v).unwrap(), i);
            x
        };
        new_of.insert(v, new);
    }
    if new_of.is_empty() {
        return false;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let mut insts = std::mem::take(&mut f.blocks[b.index()].insts);
        insts.retain_mut(|slot| {
            let i = *slot;
            if let Some(x) = read_as_float(f, i).and_then(|v| new_of.get(&v).copied()) {
                f.replace_uses(f.first_result(i), x);
                return false;
            }
            if f.num_results(i) == 1 && let Some(&v) = new_of.get(&f.first_result(i)) {
                *slot = f.value_inst(v).unwrap();
            } else {
                match *f.inst(i) {
                    InstData::Store { value, flags, addr, offset } => {
                        if let Some(&value) = new_of.get(&f.resolve(value)) {
                            *f.inst_mut(i) = InstData::Store { value, flags: flags.without(MemFlags::BOOL), addr, offset };
                        }
                    }
                    InstData::InsertLane { shape, lane, args: [to, x] } => {
                        if let Some(&x) = new_of.get(&f.resolve(x)) {
                            *f.inst_mut(i) = InstData::InsertLane { shape: float_lanes(shape).unwrap(), lane, args: [to, x] };
                        }
                    }
                    _ => {}
                }
            }
            true
        });
        f.blocks[b.index()].insts = insts;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        let Some(t) = f.terminator(b) else { continue };
        let mut consts = SmallVec::new();
        for e in 0..num_edges(f, t) {
            let dest = edge(f, t, e);
            let mut args: SmallVec<[Value; 8]> = SmallVec::from_slice(f.list(dest.args));
            let mut changed = false;
            for (k, a) in args.iter_mut().enumerate() {
                // Retyped parameters still have their original integer arguments.
                let p = f.block_params(dest.block)[k];
                if f.value_type(p) != f.value_type(*a) {
                    *a = passed(f, &new_of, *a, &mut consts);
                    changed = true;
                }
            }
            if changed {
                let args = f.make_list(&args);
                edge_mut(f, t, e).args = args;
            }
        }
        if !consts.is_empty() {
            let at = f.end_insert_pos(b);
            f.blocks[b.index()].insts.splice(at..at, consts);
        }
    }
    resolve_aliases(f);
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use forge_interp::{Val, check_refines, run_outcome};
    use forge_ir::parse::parse_module;
    use forge_ir::verify::verify_module;

    /// Runs [`retype`] on `src` and holds the result to the original.
    fn retyped(src: &str, runs: &[Vec<Val>]) -> (bool, Function) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let id = orig.decls.func_by_name("f").unwrap();
        let mut m = orig.clone();
        let changed = retype(m.bodies[id.index()].as_mut().unwrap());
        verify_module(&m).unwrap_or_else(|e| panic!("{e}\n{m}"));
        for args in runs {
            let (before, after) = (run_outcome(&orig, id, args, 1_000), run_outcome(&m, id, args, 1_000));
            check_refines(&before, &after).unwrap_or_else(|e| panic!("{args:?}: {e}\n{m}"));
        }
        assert!(!retype(&mut m.bodies[id.index()].clone().unwrap()), "a second run changes nothing\n{m}");
        (changed, m.bodies[id.index()].clone().unwrap())
    }

    /// The types of the parameters outside the entry block.
    fn params(f: &Function) -> String {
        let types = f.layout.iter().skip(1).flat_map(|&b| f.block_params(b)).map(|&p| f.value_type(p).to_string());
        types.collect::<Vec<_>>().join(" ")
    }

    fn casts(f: &Function) -> usize {
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Unary { op: UnaryOp::Bitcast, .. })).count()
    }

    /// A join set from a cast, a constant and a load, passed on to a loop
    /// that swaps it with a second one, then stored and read as a float.
    const WEB: &str = r#"
func @f(f32, i32) -> f32 export {
  ss0 = slot 8 align 4
block0(x: f32, n: i32):
  p = stack_addr ss0
  y = fadd x, x
  store y, p
  xi = bitcast.i32 x
  one = iconst.i32 1
  c = iconst.i32 0x40200000
  switch n, block3 [0: block4(xi), 1: block4(c)]
block3:
  l = load.i32 p
  jump block4(l)
block4(a: i32):
  jump block1(n, a, c)
block1(i: i32, u: i32, v: i32):
  brif i, block2, block5
block2:
  j = isub i, one
  jump block1(j, v, u)
block5:
  store u, p+4
  r = bitcast.f32 u
  s = load.f32 p+4
  t = fsub r, s
  w = bitcast.f32 v
  z = fadd t, w
  return z
}
"#;

    fn web_runs() -> Vec<Vec<Val>> {
        (0..5).map(|n| vec![Val::f32(1.5), Val::i32(n)]).collect()
    }

    #[test]
    fn a_web_of_params_becomes_float_together() {
        let (changed, f) = retyped(WEB, &web_runs());
        assert!(changed);
        // `a`, then the counter `i`, `u` and `v`.
        assert_eq!(params(&f), "f32 i32 f32 f32", "{f}");
        // `xi`, which nothing uses any more.
        assert_eq!(casts(&f), 1, "{f}");
        assert!(!f.to_string().contains("load.i32"), "{f}");
    }

    /// One use as an integer, or one value that is an integer, anywhere in
    /// the web keeps all of it.
    #[test]
    fn a_web_with_an_integer_in_it_stays() {
        for (what, from, to) in [
            ("used in arithmetic", "  j = isub i, one\n", "  j0 = isub i, one\n  k = bxor u, u\n  j = iadd j0, k\n"),
            ("a branch condition", "  brif i, block2, block5\n", "  k = isub i, one\n  brif i, block6, block5\nblock6:\n  brif u, block2, block2\n"),
            ("computed", "  jump block4(l)\n", "  l2 = iadd l, one\n  jump block4(l2)\n"),
            ("a load used as an integer too", "  jump block4(l)\n", "  l2 = iadd l, one\n  store l2, p+4\n  jump block4(l)\n"),
            ("a volatile load", "load.i32 p\n", "load.i32 volatile p\n"),
            ("a volatile store", "store u, p+4", "store volatile u, p+4"),
        ] {
            assert_eq!(WEB.matches(from).count(), 1, "{what}");
            let (changed, f) = retyped(&WEB.replace(from, to), &web_runs());
            assert!(!changed, "{what}\n{f}");
        }
    }

    /// A word is an `f64` only if nothing takes it apart or computes with
    /// it. Two `f32` packed into one `i64` are not one.
    #[test]
    fn a_word_used_as_an_integer_stays() {
        let src = |used: &str| {
            format!(
                r#"
func @f(f64, i32) -> f64 export {{
  ss0 = slot 16 align 8
block0(x: f64, n: i32):
  p = stack_addr ss0
  store x, p
  xi = bitcast.i64 x
  l = load.i64 p
  c = iconst.i64 0x7ff0000000000001
  k = iconst.i64 32
  brif n, block1(l), block2
block2:
  jump block1(c)
block1(a: i64):
{used}
  store h, p+8
  r = load.f64 p+8
  s = bitcast.f64 a
  t = fadd r, s
  return t
}}
"#
            )
        };
        let runs: Vec<Vec<Val>> = [1.5f64.to_bits(), (-0.0f64).to_bits(), 1, 0x7ff0_0000_0000_0001, 0x3f80_0000_4000_0000]
            .iter()
            .flat_map(|&x| (0..2).map(move |n| vec![Val::new(Type::F64, x.into()), Val::i32(n)]))
            .collect();
        let (changed, f) = retyped(&src("  h = bitcast.f64 a"), &runs);
        assert!(changed);
        assert_eq!(params(&f), "f64", "{f}");
        for used in [
            "  h = ushr a, k",
            "  h = iadd a, k",
            "  h0 = trunc.i32 a\n  h = bitcast.f32 h0",
            "  h0 = icmp eq a, xi\n  h = uext.i64 h0",
        ] {
            let (changed, f) = retyped(&src(used), &runs);
            assert!(!changed, "{used}\n{f}");
            assert_eq!(params(&f), "i64", "{used}\n{f}");
        }
    }

    /// Observe the bits before any arithmetic can quiet a signaling NaN.
    #[test]
    fn retyping_preserves_signaling_nan_bits() {
        let mut m = parse_module(
            "func @f(f64, i32) -> i64 export {
  ss0 = slot 8 align 8
block0(x: f64, n: i32):
  p = stack_addr ss0
  store x, p
  l = load.i64 p
  c = iconst.i64 0x7ff0000000000001
  brif n, block1(l), block1(c)
block1(a: i64):
  s = bitcast.f64 a
  bits = bitcast.i64 s
  return bits
}",
        ).unwrap();
        verify_module(&m).unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        assert!(retype(f));
        assert_eq!(params(f), "f64", "{f}");
        verify_module(&m).unwrap();
        let x = Val::new(Type::F64, 0xfff0_0000_0000_0042);
        for (n, want) in [(0, 0x7ff0_0000_0000_0001), (1, x.bits)] {
            let result = run_outcome(&m, id, &[x, Val::i32(n)], 1_000).result.unwrap();
            assert_eq!(result[0].bits, want);
        }
    }

    /// Without a use as a float there is nothing to gain.
    #[test]
    fn a_web_never_read_as_a_float_stays() {
        let src = WEB.replace("  r = bitcast.f32 u\n", "  r = load.f32 p\n").replace("  w = bitcast.f32 v\n", "  w = load.f32 p\n");
        assert!(!retyped(&src, &web_runs()).0);
    }

    #[test]
    fn integer_selects_keep_their_integer_arms_and_result() {
        for (int, float, c) in [("i32", "f32", "0x40200000"), ("i64", "f64", "0x4004000000000000")] {
            let src = format!(
                r#"
func @f({float}, i32) -> {float} export {{
  ss0 = slot 8 align 8
block0(x: {float}, n: i32):
  p = stack_addr ss0
  store x, p
  l = load.{int} p
  c = iconst.{int} {c}
  s = select n, l, c
  a = bitcast.{float} s
  b = bitcast.{float} l
  r = fadd a, b
  return r
}}
"#
            );
            let x = if int == "i32" { Val::f32(1.5) } else { Val::new(Type::F64, 1.5f64.to_bits().into()) };
            let (changed, f) = retyped(&src, &[vec![x, Val::i32(0)], vec![x, Val::i32(1)]]);
            assert!(!changed, "{f}");
            let (_, select) = f.layout_insts().find(|&(_, i)| matches!(f.inst(i), InstData::Select { .. })).unwrap();
            assert_eq!(f.value_type(f.first_result(select)).to_string(), int, "{f}");
        }
    }

    /// Loads and lane transfers can follow the type of the block parameters.
    #[test]
    fn moves_take_the_type_of_the_web() {
        for (int, float, lanes, bytes, c) in [("i32", "f32", "x4", 4, "0x40200000"), ("i64", "f64", "x2", 8, "0x4004000000000000")] {
            let src = format!(
                r#"
func @f({float}, i32) -> {float} export {{
  ss0 = slot 16 align 8
block0(x: {float}, n: i32):
  p = stack_addr ss0
  store x, p
  l = load.{int} p
  v = splat.{float}{lanes} x
  e = extractlane.{int}{lanes} v, 1
  c = iconst.{int} {c}
  brif n, block1(l, c), block1(e, l)
block1(a: {int}, b: {int}):
  w = insertlane.{int}{lanes} v, a, 0
  store b, p+{bytes}
  fa = bitcast.{float} a
  fb = bitcast.{float} b
  g = extractlane.{float}{lanes} w, 0
  h = load.{float} p+{bytes}
  t = fsub fa, fb
  u = fsub g, h
  r = fadd t, u
  return r
}}
"#
            );
            let x = if int == "i32" { Val::f32(1.5) } else { Val::new(Type::F64, 1.5f64.to_bits().into()) };
            let (changed, f) = retyped(&src, &[vec![x, Val::i32(0)], vec![x, Val::i32(1)]]);
            assert!(changed);
            assert_eq!(params(&f), format!("{float} {float}"), "{f}");
            assert_eq!(casts(&f), 0, "{f}");
            let ir = f.to_string();
            for left in [format!("load.{int}"), format!("extractlane.{int}"), format!("insertlane.{int}")] {
                assert!(!ir.contains(&left), "{left}\n{ir}");
            }
        }
    }

    /// A loop-carried integer only read as a float becomes a float param
    /// while an alias of the integer param is still in the body (the
    /// parser leaves one for the exit's forward use, as other passes do
    /// with `replace_uses`). The alias must keep the type of what it names.
    #[test]
    fn keeps_stale_aliases_well_typed() {
        for (int, float, init, step) in [("i32", "f32", "1", "-1082130432"), ("i64", "f64", "-1", "4607182418800017408")] {
            let src = format!(
                r#"
func @f(i64) -> {float} export {{
block0(n: i64):
  zero = iconst.i64 0
  one = iconst.i64 1
  a = iconst.{int} {init}
  jump block1(zero, a)
block2:
  r = bitcast.{float} x
  return r
block1(i: i64, x: {int}):
  more = icmp ult i, n
  brif more, block3, block2
block3:
  b = iconst.{int} {step}
  i2 = iadd i, one
  jump block1(i2, b)
}}
"#
            );
            let orig = parse_module(&src).unwrap();
            verify_module(&orig).unwrap();
            let id = orig.decls.func_by_name("f").unwrap();
            assert!(orig.body(id).unwrap().has_aliases(), "{int}: the forward use must leave an alias");
            let mut m = orig.clone();
            assert!(retype(m.bodies[id.index()].as_mut().unwrap()), "{int}");
            verify_module(&m).unwrap_or_else(|e| panic!("{int}: {e}\n{m}"));
            let f = m.body(id).unwrap();
            let h = f.layout[2];
            assert_eq!(f.value_type(f.block_params(h)[1]).to_string(), float, "{int}: not retyped\n{f}");
            for n in 0..3 {
                let (before, after) = (run_outcome(&orig, id, &[Val::i64(n)], 100), run_outcome(&m, id, &[Val::i64(n)], 100));
                check_refines(&before, &after).unwrap_or_else(|e| panic!("{int} n={n}: {e}\n{m}"));
            }
        }
    }
}
