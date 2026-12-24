//! Dominator-scoped common subexpression elimination ("EarlyCSE").
//!
//! Single dominator-tree pre-order walk with scoped tables: hashes pure ops (normalized
//! commutative/`icmp` order), propagates dominating `brif` range/order/window facts, and
//! forwards loads from dominating stores/loads across clean regions (`crate::alias`) plus
//! loop-header and join-block load PRE.

use forge_ir::analysis::DomTree;
use forge_ir::*;
use rustc_hash::FxHashMap;
use smallvec::SmallVec;
use std::collections::hash_map::Entry;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, decompose, loc};
use crate::util::*;

thread_local! {
    static LAST_NORMALIZED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Whether the last [`run`] call on this thread normalized any instruction's
/// operands in place (without necessarily reporting a change).
pub(crate) fn last_normalized() -> bool {
    LAST_NORMALIZED.with(|c| c.get())
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    cse(f, cx)
}

#[derive(Copy, Clone, Debug)]
struct MemFact {
    loc: Loc,
    val: Value,
    readonly: bool,
}

const MAX_MEM_FACTS: usize = 48;

fn order_mask(cc: IntCC) -> u8 {
    use IntCC::*;
    // Bits for less, equal and greater, in the comparison's order.
    match cc {
        Ult | Slt => 0b001,
        Eq => 0b010,
        Ugt | Sgt => 0b100,
        Ne => 0b101,
        Ule | Sle => 0b011,
        Uge | Sge => 0b110,
    }
}

fn strict_order(cc: IntCC) -> bool {
    matches!(cc, IntCC::Ult | IntCC::Ugt | IntCC::Slt | IntCC::Sgt)
}

fn orders_in_domain(cc: IntCC, signed: bool) -> u8 {
    if cc.is_signed() == signed || matches!(cc, IntCC::Eq | IntCC::Ne) {
        order_mask(cc)
    } else if strict_order(cc) {
        // Both orders agree on equality.
        order_mask(IntCC::Ne)
    } else {
        0b111
    }
}

fn decide_order(possible: u8, query: IntCC) -> Option<bool> {
    let want = order_mask(query);
    if possible & want == 0 {
        Some(false)
    } else if possible & !want == 0 {
        Some(true)
    } else {
        None
    }
}

pub(crate) fn compare_under_relation(known: IntCC, query: IntCC) -> Option<bool> {
    decide_order(orders_in_domain(known, query.is_signed()), query)
}

fn less_cc(signed: bool, strict: bool) -> IntCC {
    match (signed, strict) {
        (false, false) => IntCC::Ule,
        (false, true) => IntCC::Ult,
        (true, false) => IntCC::Sle,
        (true, true) => IntCC::Slt,
    }
}

fn unsigned_source(f: &Function, mut v: Value) -> Value {
    for _ in 0..4 {
        let Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) = f.value_inst_data(v) else { break };
        v = f.resolve(arg);
    }
    v
}

fn comparison_sources(f: &Function, cc: IntCC, a: Value, b: Value) -> (Value, Value) {
    // In unsigned order, widening does not change either operand's
    // magnitude. The two sources can have different widths.
    if cc.is_signed() { (a, b) } else { (unsigned_source(f, a), unsigned_source(f, b)) }
}

type RelationFacts = SmallVec<[(IntCC, Block); 2]>;
type UpperBounds = SmallVec<[(IntCC, Value, Block); 2]>;
type ConstantFacts = SmallVec<[(IntCC, u128, Block); 2]>;
const MAX_UPPER_BOUNDS: usize = 6;
/// Operations deep [`State::derived_range`] looks through.
const DERIVED_DEPTH: u32 = 4;
/// Index windows [`State`] keeps at once.
const MAX_WINDOWS: usize = 6;

/// Valid index window `[lo, lo + width)` below `hi` where exact `lo + width <= hi` (no wrap).
#[derive(Copy, Clone, Debug)]
struct Window {
    lo: Value,
    hi: Value,
    width: u128,
    at: Block,
}

/// Inclusive (possibly wrapping) bit-pattern range satisfying `x cc k`.
fn comparison_range(cc: IntCC, k: u128, max: u128) -> Option<(u128, u128)> {
    use IntCC::*;
    let sign = if cc.is_signed() { (max >> 1) + 1 } else { 0 };
    let k = k ^ sign;
    let (lo, hi) = match cc {
        Eq => (k, k),
        Ne => (k.wrapping_add(1) & max, k.wrapping_sub(1) & max),
        Slt | Ult => (0, k.checked_sub(1)?),
        Sle | Ule => (0, k),
        Sgt | Ugt => (k.checked_add(1).filter(|&n| n <= max)?, max),
        Sge | Uge => (k, max),
    };
    Some((lo ^ sign, hi ^ sign))
}

fn ranges_overlap((a, b): (u128, u128), (c, d): (u128, u128), max: u128) -> bool {
    // Two circular ranges overlap if either contains the other's start.
    (c.wrapping_sub(a) & max) <= (b.wrapping_sub(a) & max)
        || (a.wrapping_sub(c) & max) <= (d.wrapping_sub(c) & max)
}

pub(crate) fn compare_under_constant(
    ty: Type,
    known: (IntCC, u128),
    query: (IntCC, u128),
) -> Option<bool> {
    let max = mask(ty, u128::MAX);
    let range = comparison_range(known.0, known.1, max)?;
    for (cc, result) in [(query.0, false), (query.0.inverse(), true)] {
        if !comparison_range(cc, query.1, max).is_some_and(|r| ranges_overlap(range, r, max)) {
            return Some(result);
        }
    }
    None
}

/// Packs common pure [`InstData`] variants bijectively into `(u64, u64)`; SIMD falls back to `pure_large`.
#[inline(always)]
fn pack_pure_key(d: &InstData) -> Option<(u64, u64)> {
    match *d {
        InstData::Iconst { ty, imm } => Some((1u64 | ((ty as u64) << 8), imm as u64)),
        InstData::Fconst { ty, bits } => Some((2u64 | ((ty as u64) << 8), bits)),
        InstData::Binary { op, args: [a, b] } => {
            Some((3u64 | ((op as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Unary { op, ty, arg } => {
            Some((4u64 | ((op as u64) << 8) | ((ty as u64) << 16), arg.0 as u64))
        }
        InstData::Icmp { cc, args: [a, b] } => {
            Some((5u64 | ((cc as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Fcmp { cc, args: [a, b] } => {
            Some((6u64 | ((cc as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Overflow { op, args: [a, b] } => {
            Some((7u64 | ((op as u64) << 8), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::Select { cond, args: [a, b] } => {
            Some((8u64 | ((cond.0 as u64) << 32), (a.0 as u64) | ((b.0 as u64) << 32)))
        }
        InstData::StackAddr { slot, offset } => {
            Some((9u64 | ((slot.0 as u64) << 32), offset as u32 as u64))
        }
        InstData::SymbolAddr { sym, offset } => {
            let s = match sym {
                Symbol::Func(id) => (id.0 as u64) << 1,
                Symbol::Data(id) => (id.0 as u64) << 1 | 1,
            };
            Some((10u64 | (s << 8), offset as u32 as u64))
        }
        InstData::VariadicStart => Some((11u64, 0)),
        _ => None,
    }
}

/// Single-pass RPO unsigned upper bounds across SSA ops and acyclic joins; returns true if any bound is tighter than max.
pub(crate) fn compute_acyclic_umax(
    f: &Function,
    cfg: Option<&forge_ir::analysis::Cfg>,
    rpo: &[Block],
    out: &mut Vec<u128>,
) -> bool {
    out.clear();
    out.resize(f.values.len(), u128::MAX);
    let mut visited = BitSet::new(f.blocks.len());
    let mut any_tight = false;
    let entry = rpo.first().copied();
    let get = |out: &[u128], v: Value| -> u128 {
        let v = f.resolve(v);
        let full = mask(f.value_type(v), u128::MAX);
        out.get(v.index()).copied().unwrap_or(full).min(full)
    };
    for &b in rpo {
        if let Some(cfg) = cfg
            && Some(b) != entry
            && !f.block_params(b).is_empty()
        {
            let preds = cfg.preds(b);
            if !preds.is_empty() && preds.iter().all(|&p| visited.contains(p.index())) {
                let params = f.block_params(b);
                let mut acc: SmallVec<[u128; 8]> = SmallVec::from_elem(0, params.len());
                let mut valid: SmallVec<[bool; 8]> = params.iter().map(|&p| f.value_type(p).is_int()).collect();
                let mut edges_seen = false;
                for &p in preds {
                    let Some(t) = f.terminator(p) else {
                        valid.fill(false);
                        break;
                    };
                    // Extract an edge-specific upper bound from a `brif` predecessor when
                    // the two targets differ.
                    let brif_cmp = match *f.inst(t) {
                        InstData::Brif { cond, then_dest, else_dest } if then_dest.block != else_dest.block => {
                            let cond = f.resolve(cond);
                            f.value_inst_data(cond).and_then(|d| match *d {
                                InstData::Icmp { cc, args: [x, y] } => {
                                    let eff_cc = if then_dest.block == b { cc } else { cc.inverse() };
                                    Some((eff_cc, f.resolve(x), f.resolve(y)))
                                }
                                _ => None,
                            })
                        }
                        _ => None,
                    };
                    f.for_each_dest(t, |bc| {
                        if bc.block != b {
                            return;
                        }
                        edges_seen = true;
                        let args = f.list(bc.args);
                        for (k, &arg) in args.iter().enumerate() {
                            if !valid[k] {
                                continue;
                            }
                            let a = f.resolve(arg);
                            let ty = f.value_type(params[k]);
                            let full = mask(ty, u128::MAX);
                            let mut bound = get(out, a);
                            if let Some((cc, x, y)) = brif_cmp {
                                let clamp = |lhs: Value, c: IntCC, rhs: Value, bnd: u128| -> u128 {
                                    if lhs != a {
                                        return bnd;
                                    }
                                    let Some((_, kval)) = iconst_of(f, rhs) else { return bnd };
                                    match c {
                                        IntCC::Ult if kval > 0 => bnd.min(kval - 1),
                                        IntCC::Ule | IntCC::Eq => bnd.min(kval),
                                        IntCC::Slt if bnd <= crate::fold::signed_max_bits(ty) && sext(ty, kval) > 0 => {
                                            bnd.min((sext(ty, kval) - 1) as u128)
                                        }
                                        IntCC::Sle if bnd <= crate::fold::signed_max_bits(ty) && sext(ty, kval) >= 0 => {
                                            bnd.min(sext(ty, kval) as u128)
                                        }
                                        _ => bnd,
                                    }
                                };
                                bound = clamp(x, cc, y, bound);
                                bound = clamp(y, cc.swap(), x, bound);
                            }
                            acc[k] = acc[k].max(bound);
                            if acc[k] >= full {
                                valid[k] = false;
                            }
                        }
                    });
                }
                if edges_seen {
                    for (k, &pv) in params.iter().enumerate() {
                        if valid[k] {
                            let full = mask(f.value_type(pv), u128::MAX);
                            if acc[k] < full {
                                out[pv.index()] = acc[k];
                                any_tight = true;
                            }
                        }
                    }
                }
            }
        }
        for &i in f.block_insts(b) {
            let d = *f.inst(i);
            // Skip ops that cannot narrow their result below the type max.
            if !matches!(
                d,
                InstData::Overflow { .. }
                    | InstData::Iconst { .. }
                    | InstData::Icmp { .. }
                    | InstData::Fcmp { .. }
                    | InstData::VBitmask { .. }
                    | InstData::Load { .. }
                    | InstData::Unary {
                        op: UnaryOp::Uext | UnaryOp::Trunc | UnaryOp::Sext | UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt,
                        ..
                    }
                    | InstData::Binary {
                        op: BinaryOp::Band
                            | BinaryOp::Umin
                            | BinaryOp::Urem
                            | BinaryOp::Ushr
                            | BinaryOp::Ishl
                            | BinaryOp::Udiv
                            | BinaryOp::Bor
                            | BinaryOp::Bxor
                            | BinaryOp::Iadd
                            | BinaryOp::Smax,
                        ..
                    }
                    | InstData::Select { .. }
            ) {
                continue;
            }
            let nres = f.num_results(i);
            if nres == 0 {
                continue;
            }
            if let InstData::Overflow { op, args: [a, b_arg] } = d {
                let r0 = f.result(i, 0);
                let r1 = f.result(i, 1);
                out[r1.index()] = 1;
                any_tight = true;
                if op == OverflowOp::Uadd {
                    let ty = f.value_type(r0);
                    if ty.is_int() {
                        let full = mask(ty, u128::MAX);
                        let ma = get(out, a);
                        let mb = get(out, b_arg);
                        if let Some(s) = ma.checked_add(mb)
                            && s < full
                        {
                            out[r0.index()] = s;
                        }
                    }
                }
                continue;
            }
            let r = f.first_result(i);
            let ty = f.value_type(r);
            if !ty.is_int() {
                continue;
            }
            let full = mask(ty, u128::MAX);
            let m = match d {
                InstData::Iconst { ty, imm } => mask(ty, imm as i128 as u128),
                InstData::Icmp { .. } | InstData::Fcmp { .. } => 1,
                InstData::VBitmask { shape, .. } => (1u128 << shape.lanes()) - 1,
                InstData::Load { flags, .. } if flags.contains(MemFlags::BOOL) => 1,
                InstData::Unary { op: UnaryOp::Uext | UnaryOp::Trunc, arg, .. } => get(out, arg).min(full),
                InstData::Unary { op: UnaryOp::Sext, arg, .. } => {
                    let ma = get(out, arg);
                    if ma <= crate::fold::signed_max_bits(f.value_type(arg)) { ma } else { full }
                }
                InstData::Unary { op: UnaryOp::Clz | UnaryOp::Ctz | UnaryOp::Popcnt, ty, .. } => ty.bits() as u128,
                InstData::Binary { op, args: [a, b_arg] } => match op {
                    BinaryOp::Band | BinaryOp::Umin => get(out, a).min(get(out, b_arg)),
                    BinaryOp::Urem => match iconst_of(f, b_arg) {
                        Some((_, c)) if c != 0 => (c - 1).min(get(out, a)),
                        _ => get(out, a),
                    },
                    BinaryOp::Ushr => match iconst_of(f, b_arg) {
                        Some((_, c)) => get(out, a) >> (c % ty.bits() as u128),
                        None => get(out, a),
                    },
                    BinaryOp::Ishl => match iconst_of(f, b_arg) {
                        Some((_, c)) if c < ty.bits() as u128 => {
                            let ma = get(out, a);
                            if ma.leading_zeros() as u128 >= c + (128 - ty.bits() as u128) { ma << c } else { full }
                        }
                        _ => full,
                    },
                    BinaryOp::Udiv => match iconst_of(f, b_arg) {
                        Some((_, c)) if c != 0 => get(out, a) / c,
                        _ => get(out, a),
                    },
                    BinaryOp::Bor | BinaryOp::Bxor => {
                        let ma = get(out, a);
                        if ma >= full {
                            full
                        } else {
                            let mv = ma.max(get(out, b_arg));
                            if mv == 0 {
                                0
                            } else if mv >= full {
                                full
                            } else {
                                full >> (mv.leading_zeros() - (128 - ty.bits()))
                            }
                        }
                    }
                    BinaryOp::Iadd => {
                        let ma = get(out, a);
                        if ma >= full {
                            full
                        } else {
                            ma.checked_add(get(out, b_arg)).filter(|&s| s <= full).unwrap_or(full)
                        }
                    }
                    BinaryOp::Smax => {
                        let smax = crate::fold::signed_max_bits(ty);
                        let ma = get(out, a);
                        let mb = get(out, b_arg);
                        if ma <= smax && mb <= smax {
                            ma.max(mb)
                        } else if ma <= smax || mb <= smax {
                            smax
                        } else {
                            full
                        }
                    }
                    _ => full,
                },
                InstData::Select { args: [a, b_arg], .. } => get(out, a).max(get(out, b_arg)),
                _ => full,
            };
            if m < full {
                out[r.index()] = m;
                any_tight = true;
            }
        }
        visited.insert(b.index());
    }
    any_tight
}

/// Scoped tables without undo logs: entries record their establishing block (O(1) dominance check).
struct State<'a> {
    dt: Option<&'a DomTree>,
    pure: FxHashMap<(u64, u64), (Inst, Block)>,
    pure_large: FxHashMap<InstData, (Inst, Block)>,
    /// Bloom filter of `select` conditions with known facts; false positives only trigger a scan.
    select_conditions: u64,
    select_vals_bloom: u64,
    /// Whether `pure` has ever held an overflow check (else no sum looks
    /// one up).
    overflow_keys: bool,
    fact_conditions: u64,
    rel_bloom: u64,
    const_rel_bloom: u64,
    upper_bloom: u64,
    /// Known truth of condition values.
    facts: FxHashMap<Value, (bool, Block)>,
    /// Known relations `a cc b`.
    rel: FxHashMap<(Value, Value), RelationFacts>,
    /// Comparisons against constants, indexed by the non-constant operand.
    const_rel: FxHashMap<Value, ConstantFacts>,
    /// Upper bounds by value: `x cc y` with cc in {eq, ult, ule, slt, sle}.
    upper: FxHashMap<Value, UpperBounds>,
    /// Windows of valid indices (see [`State::record_window`]).
    windows: SmallVec<[Window; MAX_WINDOWS]>,
    /// Global SSA unsigned upper bounds from [`compute_acyclic_umax`].
    umax: Vec<u128>,
    has_umax: bool,
}

fn condition_bit(v: Value) -> u64 {
    1 << (v.index() % 64)
}

impl State<'_> {
    #[inline(always)]
    fn dominates(&self, a: Block, b: Block) -> bool {
        a == b || self.dt.is_none_or(|dt| dt.dominates(a, b))
    }
    #[inline]
    fn has_facts(&self) -> bool {
        self.fact_conditions != 0 || !self.rel.is_empty() || !self.const_rel.is_empty() || self.has_umax
    }
    #[inline]
    fn tight_umax(&self, f: &Function, v: Value) -> Option<u128> {
        if !self.has_umax {
            return None;
        }
        let v = f.resolve(v);
        let ty = f.value_type(v);
        if !ty.is_int() {
            return None;
        }
        let full = mask(ty, u128::MAX);
        self.umax.get(v.index()).copied().filter(|&m| m < full)
    }
    #[inline]
    fn is_nonnegative(&self, f: &Function, v: Value, cur: Block) -> bool {
        let v = f.resolve(v);
        let ty = f.value_type(v);
        if !ty.is_int() {
            return false;
        }
        let smax = crate::fold::signed_max_bits(ty);
        if let Some((_, k)) = iconst_of(f, v) {
            return sext(ty, k) >= 0;
        }
        self.tight_umax(f, v).is_some_and(|m| m <= smax)
            || (self.has_facts()
                && (self.query_constant(f, IntCC::Sge, v, 0, cur) == Some(true)
                    || self.query_constant(f, IntCC::Ule, v, smax, cur) == Some(true)))
    }
    #[inline]
    fn fits_signed_max(&self, f: &Function, v: Value, bound_ty: Type, cur: Block) -> bool {
        let v = f.resolve(v);
        if f.value_type(v) == bound_ty {
            return self.is_nonnegative(f, v, cur);
        }
        let lim = crate::fold::signed_max_bits(bound_ty);
        if let Some((_, k)) = iconst_of(f, v) {
            return k <= lim;
        }
        self.tight_umax(f, v).is_some_and(|m| m <= lim)
            || (self.has_facts() && self.query_constant(f, IntCC::Ule, v, lim, cur) == Some(true))
    }
    fn fact(&self, v: Value, cur: Block) -> Option<bool> {
        self.facts.get(&v).filter(|(_, b)| self.dominates(*b, cur)).map(|x| x.0)
    }
    fn set_fact(&mut self, v: Value, t: bool, at: Block) {
        self.fact_conditions |= condition_bit(v);
        let dt = self.dt;
        match self.facts.entry(v) {
            Entry::Occupied(mut e) => {
                let pb = e.get().1;
                if pb != at && dt.is_some_and(|d| !d.dominates(pb, at)) {
                    e.insert((t, at));
                }
            }
            Entry::Vacant(e) => {
                e.insert((t, at));
            }
        }
    }
    fn add_rel(&mut self, cc: IntCC, a: Value, b: Value, at: Block) {
        if a == b {
            return;
        }
        self.rel_bloom |= condition_bit(a) | condition_bit(b);
        let dt = self.dt;
        let dom = |blk: Block| blk == at || dt.is_none_or(|d| d.dominates(blk, at));
        let (key, cc_for_key) = if a < b { ((a, b), cc) } else { ((b, a), cc.swap()) };
        let e = self.rel.entry(key).or_default();
        e.retain(|(_, blk)| dom(*blk));
        if e.iter().any(|&(known, _)| known == cc_for_key) {
            return;
        }
        e.push((cc_for_key, at));
        let mut ub = |x: Value, cc: IntCC, y: Value| {
            self.upper_bloom |= condition_bit(x);
            let e = self.upper.entry(x).or_default();
            e.retain(|(_, _, blk)| dom(*blk));
            if e.len() < MAX_UPPER_BOUNDS {
                e.push((cc, y, at));
            }
        };
        match cc {
            IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => ub(a, cc, b),
            IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => ub(b, cc.swap(), a),
            IntCC::Eq => {
                ub(a, IntCC::Eq, b);
                ub(b, IntCC::Eq, a);
            }
            IntCC::Ne => {}
        }
    }
    fn add_const_rel(&mut self, cc: IntCC, v: Value, k: u128, at: Block) {
        self.const_rel_bloom |= condition_bit(v);
        let dt = self.dt;
        let facts = self.const_rel.entry(v).or_default();
        facts.retain(|(_, _, blk)| *blk == at || dt.is_none_or(|d| d.dominates(*blk, at)));
        if facts.len() < 4 && !facts.iter().any(|&(old_cc, old_k, _)| (old_cc, old_k) == (cc, k)) {
            facts.push((cc, k, at));
        }
    }
    fn query_constant(&self, f: &Function, cc: IntCC, x: Value, k: u128, cur: Block) -> Option<bool> {
        let max = mask(f.value_type(x), u128::MAX);
        // An unsigned query can use a zero extension's narrower source.
        if k > max {
            debug_assert!(!cc.is_signed());
            return Some(matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Ne));
        }
        let bit = condition_bit(x);
        let facts = if self.const_rel_bloom & bit != 0 { self.const_rel.get(&x) } else { None };
        let truth = if self.fact_conditions & bit != 0 { self.fact(x, cur) } else { None };
        let tight = self.tight_umax(f, x);
        // `y + c` or `c + y`, with facts on `y`.
        let turned = match f.value_inst_data(x) {
            Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => {
                iconst_of(f, b).map(|(_, c)| (a, c)).or_else(|| iconst_of(f, a).map(|(_, c)| (b, c))).and_then(|(y, c)| {
                    let y = f.resolve(y);
                    let facts = if self.const_rel_bloom & condition_bit(y) != 0 { self.const_rel.get(&y) } else { None };
                    Some((facts?, c))
                })
            }
            _ => None,
        };
        if facts.is_none() && truth.is_none() && tight.is_none() && turned.is_none() {
            return self.query_derived(f, cc, x, k, cur);
        }
        let yes = comparison_range(cc, k, max);
        let no = comparison_range(cc.inverse(), k, max);
        let decide = |range| {
            if !yes.is_some_and(|yes| ranges_overlap(range, yes, max)) {
                Some(false)
            } else if !no.is_some_and(|no| ranges_overlap(range, no, max)) {
                Some(true)
            } else {
                None
            }
        };
        if let Some(hi) = tight
            && let Some(result) = decide((0, hi))
        {
            return Some(result);
        }
        if let Some(truth) = truth
            && let Some(result) = decide(if truth { (1, max) } else { (0, 0) })
        {
            return Some(result);
        }
        for &(known, bound, blk) in facts.into_iter().flatten() {
            if self.dominates(blk, cur)
                && let Some(range) = comparison_range(known, bound, max)
                && let Some(result) = decide(range)
            {
                return Some(result);
            }
        }
        // Rotating `y`'s circular bit-pattern range by `+c` gives the exact range of `y + c` even across wrap.
        if let Some((facts, c)) = turned {
            for &(known, bound, blk) in facts {
                if self.dominates(blk, cur)
                    && let Some((lo, hi)) = comparison_range(known, bound, max)
                    && let Some(result) = decide((lo.wrapping_add(c) & max, hi.wrapping_add(c) & max))
                {
                    return Some(result);
                }
            }
        }
        self.query_derived(f, cc, x, k, cur)
    }
    /// `x cc k` from the bounds [`Self::derived_range`] gives `x`, when `x`
    /// is computed from values with facts.
    fn query_derived(&self, f: &Function, cc: IntCC, x: Value, k: u128, cur: Block) -> Option<bool> {
        let x = f.resolve(x);
        if self.const_rel.is_empty() || !matches!(f.value_inst_data(x), Some(InstData::Binary { .. } | InstData::Unary { op: UnaryOp::Uext, .. })) {
            return None;
        }
        let max = mask(f.value_type(x), u128::MAX);
        let range = self.derived_range(f, x, cur, DERIVED_DEPTH);
        if range == (0, max) {
            return None;
        }
        for (cc, result) in [(cc, false), (cc.inverse(), true)] {
            if !comparison_range(cc, k, max).is_some_and(|r| ranges_overlap(range, r, max)) {
                return Some(result);
            }
        }
        None
    }
    /// Unsigned bounds `[lo, hi]` of `x` at `cur`, refined through non-wrapping arithmetic on operands.
    fn derived_range(&self, f: &Function, x: Value, cur: Block, depth: u32) -> (u128, u128) {
        let x = f.resolve(x);
        let ty = f.value_type(x);
        let max = mask(ty, u128::MAX);
        if !ty.is_int() {
            return (0, max);
        }
        if let Some((_, k)) = iconst_of(f, x) {
            return (k, k);
        }
        let (mut lo, mut hi) = (0, self.tight_umax(f, x).unwrap_or(max));
        if self.const_rel_bloom & condition_bit(x) != 0
            && let Some(facts) = self.const_rel.get(&x)
        {
            for &(known, bound, blk) in facts {
                // A range that wraps bounds nothing here.
                if self.dominates(blk, cur)
                    && let Some((a, b)) = comparison_range(known, bound, max)
                    && a <= b
                {
                    (lo, hi) = (lo.max(a), hi.min(b));
                }
            }
        }
        // Facts that contradict each other: code that never runs.
        if lo > hi {
            return (0, max);
        }
        if depth == 0 {
            return (lo, hi);
        }
        let sub = |v: Value| self.derived_range(f, v, cur, depth - 1);
        let constant = |v: Value| iconst_of(f, v).map(|(_, c)| c);
        let derived = match f.value_inst_data(x) {
            Some(&InstData::Binary { op, args: [a, b] }) => match op {
                BinaryOp::Iadd => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    ah.checked_add(bh).filter(|&h| h <= max).map(|h| (al + bl, h))
                }
                BinaryOp::Isub => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    (al >= bh).then(|| (al - bh, ah - bl))
                }
                BinaryOp::Imul => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    ah.checked_mul(bh).filter(|&h| h <= max).map(|h| (al * bl, h))
                }
                BinaryOp::Ishl => constant(b).filter(|&c| c < ty.bits() as u128).and_then(|c| {
                    let (al, ah) = sub(a);
                    ah.checked_mul(1 << c).filter(|&h| h <= max).map(|h| (al << c, h))
                }),
                BinaryOp::Ushr => constant(b).filter(|&c| c < ty.bits() as u128).map(|c| {
                    let (al, ah) = sub(a);
                    (al >> c, ah >> c)
                }),
                BinaryOp::Udiv => constant(b).filter(|&c| c != 0).map(|c| {
                    let (al, ah) = sub(a);
                    (al / c, ah / c)
                }),
                BinaryOp::Urem => constant(b).filter(|&c| c != 0).map(|c| {
                    let (al, ah) = sub(a);
                    if ah < c { (al, ah) } else { (0, c - 1) }
                }),
                BinaryOp::Band => Some((0, sub(a).1.min(sub(b).1))),
                BinaryOp::Umin => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    Some((al.min(bl), ah.min(bh)))
                }
                BinaryOp::Umax => {
                    let ((al, ah), (bl, bh)) = (sub(a), sub(b));
                    Some((al.max(bl), ah.max(bh)))
                }
                _ => None,
            },
            // A narrower value, zero-extended: the same bounds.
            Some(&InstData::Unary { op: UnaryOp::Uext, arg, .. }) => Some(sub(arg)),
            _ => None,
        };
        match derived {
            Some((a, b)) if lo.max(a) <= hi.min(b) => (lo.max(a), hi.min(b)),
            _ => (lo, hi),
        }
    }
    /// True if `x + k` (k > 0) provably does not overflow, in the unsigned
    /// range (`signed == false`) or the signed range.
    fn add_no_overflow(&self, f: &Function, x: Value, k: u128, signed: bool, cur: Block) -> bool {
        let ty = f.value_type(x);
        let umax = mask(ty, u128::MAX);
        let smax = crate::fold::signed_max_bits(ty);
        let max = if signed { smax } else { umax };
        let source = if signed { x } else { unsigned_source(f, x) };
        if let Some(hi) = self.tight_umax(f, source)
            && hi <= max
            && hi.checked_add(k).is_some_and(|s| s <= max)
        {
            return true;
        }
        if self.upper_bloom & condition_bit(source) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&source) else { return false };
        for &(cc, y, blk) in bounds {
            if !self.dominates(blk, cur) {
                continue;
            }
            let strict = matches!(cc, IntCC::Ult | IntCC::Slt);
            let fact_signed = matches!(cc, IntCC::Slt | IntCC::Sle);
            // Upper bound of x valid in the queried range, if any.
            let bound: Option<u128> = match (iconst_of(f, y), fact_signed, signed) {
                // x <=u c (unsigned fact, constant).
                (Some((_, c)), _, true) if cc == IntCC::Eq => Some(sext(ty, c).max(0) as u128),
                (Some((_, c)), false, _) => {
                    let b = if strict { c.checked_sub(1) } else { Some(c) };
                    // For a signed query x is in [0, b] only if b <= smax.
                    b.filter(|&b| !signed || b <= smax)
                }
                // x <=s c (signed fact, constant): no unsigned bound (x may be negative).
                (Some((_, c)), true, true) => {
                    let cs = sext(ty, c);
                    let b = if strict { cs.saturating_sub(1) } else { cs };
                    Some(if b < 0 { 0 } else { b as u128 })
                }
                (Some(_), true, false) => None,
                // x < y for some y within x's width: x <= max - 1.
                (None, fs, s) if strict && fs == s && f.value_type(y).bits() <= ty.bits() => Some(max - 1),
                (None, ..) => None,
            };
            if bound.is_some_and(|b| b.checked_add(k).is_some_and(|s| s <= max)) {
                return true;
            }
        }
        false
    }
    fn query_relation(&self, cc: IntCC, a: Value, b: Value, cur: Block) -> Option<bool> {
        if a == b {
            return Some(order_mask(cc) & 0b010 != 0);
        }
        if self.rel_bloom & condition_bit(a) == 0 || self.rel_bloom & condition_bit(b) == 0 {
            return None;
        }
        let (key, cc) = if a < b { ((a, b), cc) } else { ((b, a), cc.swap()) };
        let mut possible = 0b111;
        for &(known, blk) in self.rel.get(&key)? {
            if !self.dominates(blk, cur) {
                continue;
            }
            possible &= orders_in_domain(known, cc.is_signed());
        }
        decide_order(possible, cc)
    }

    fn query_base(&self, f: &Function, cc: IntCC, x: Value, y: Value, cur: Block) -> Option<bool> {
        if let Some(t) = self.query_relation(cc, x, y, cur) {
            return Some(t);
        }
        match (iconst_of(f, x), iconst_of(f, y)) {
            (None, Some((_, k))) => self.query_constant(f, cc, x, k, cur),
            (Some((_, k)), None) => self.query_constant(f, cc.swap(), y, k, cur),
            (Some((ty, a)), Some((_, b))) => {
                Some(crate::fold::icmp(cc, if cc.is_signed() { ty } else { Type::I128 }, a, b))
            }
            _ => None,
        }
    }

    fn record_cmp(&mut self, f: &Function, cc: IntCC, x: Value, y: Value, at: Block) {
        let (a, b) = comparison_sources(f, cc, x, y);
        self.add_rel(cc, a, b, at);
        self.record_min_max(f, cc, a, b, at, 2);
        if matches!(cc, IntCC::Eq | IntCC::Ne) && (a, b) != (x, y) {
            // Equality facts also apply to signed tests on the wide values.
            self.add_rel(cc, x, y, at);
        }
        let (ka, kb) = (iconst_of(f, a), iconst_of(f, b));
        let mut record_constant = |cc, original, source, k| {
            self.add_const_rel(cc, original, k, at);
            if source != original && k <= mask(f.value_type(source), u128::MAX) {
                self.add_const_rel(cc, source, k, at);
            }
        };
        match (ka, kb) {
            (None, Some((_, k))) => record_constant(cc, x, a, k),
            (Some((_, k)), None) => record_constant(cc.swap(), y, b, k),
            _ => {}
        }
        // The upper endpoint of a strict unsigned comparison is nonzero.
        let positive = match cc {
            IntCC::Ult => Some((y, b)),
            IntCC::Ugt => Some((x, a)),
            IntCC::Ule if ka.is_some_and(|(_, k)| k != 0) => Some((y, b)),
            IntCC::Uge if kb.is_some_and(|(_, k)| k != 0) => Some((x, a)),
            _ => None,
        };
        if let Some((v, source)) = positive {
            self.set_fact(v, true, at);
            if v != source {
                self.set_fact(source, true, at);
            }
        }
        // Signed/unsigned order bridge when one endpoint is known non-negative:
        // `x <u y` with `y >=s 0` implies `x >=s 0` and `x <s y`;
        // `x <s y` with `x >=s 0` implies `y >=s 0` and `x <u y`.
        if f.value_type(x) == f.value_type(y) && f.value_type(x).is_int() {
            match cc {
                IntCC::Ult | IntCC::Ule if self.is_nonnegative(f, y, at) => {
                    self.add_const_rel(IntCC::Sge, x, 0, at);
                    self.add_rel(if cc == IntCC::Ult { IntCC::Slt } else { IntCC::Sle }, x, y, at);
                }
                IntCC::Ugt | IntCC::Uge if self.is_nonnegative(f, x, at) => {
                    self.add_const_rel(IntCC::Sge, y, 0, at);
                    self.add_rel(if cc == IntCC::Ugt { IntCC::Sgt } else { IntCC::Sge }, x, y, at);
                }
                IntCC::Slt | IntCC::Sle if self.is_nonnegative(f, x, at) => {
                    self.add_const_rel(IntCC::Sge, y, 0, at);
                    self.add_rel(if cc == IntCC::Slt { IntCC::Ult } else { IntCC::Ule }, x, y, at);
                }
                IntCC::Sgt | IntCC::Sge if self.is_nonnegative(f, y, at) => {
                    self.add_const_rel(IntCC::Sge, x, 0, at);
                    self.add_rel(if cc == IntCC::Sgt { IntCC::Ugt } else { IntCC::Uge }, x, y, at);
                }
                _ => {}
            }
            // If `x >=s 0` was just recorded and a dominating signed upper bound `x <s/<=s bound`
            // already exists, bridge it to unsigned `x <u/<=u bound` and `bound >=s 0`.
            let nonneg_val = match (cc, ka, kb) {
                (IntCC::Sge, None, Some((_, 0))) => Some(x),
                (IntCC::Sgt, None, Some((ty, k))) if k == mask(ty, u128::MAX) => Some(x),
                (IntCC::Sle, Some((_, 0)), None) => Some(y),
                (IntCC::Slt, Some((ty, k)), None) if k == mask(ty, u128::MAX) => Some(y),
                _ => None,
            };
            if let Some(v) = nonneg_val
                && self.upper_bloom & condition_bit(v) != 0
            {
                let bridged: SmallVec<[(IntCC, Value); 4]> = self
                    .upper
                    .get(&v)
                    .map(|bounds| {
                        bounds
                            .iter()
                            .filter(|&&(ucc, _, blk)| matches!(ucc, IntCC::Slt | IntCC::Sle) && self.dominates(blk, at))
                            .map(|&(ucc, bound, _)| (if ucc == IntCC::Slt { IntCC::Ult } else { IntCC::Ule }, bound))
                            .collect()
                    })
                    .unwrap_or_default();
                for (ucc, bound) in bridged {
                    if f.value_type(bound) == f.value_type(v) {
                        self.add_const_rel(IntCC::Sge, bound, 0, at);
                        self.add_rel(ucc, v, bound, at);
                    }
                }
            }
        }
        self.record_window(f, cc, a, b, at);
    }

    /// Derives index window `[lo, lo + w)` below `hi` from exact `hi - lo >= k` (with `lo <= hi`)
    /// or non-wrapping `lo + w <= hi` ([`State::sum_cannot_wrap`]). Wrapping sums prove nothing alone.
    fn record_window(&mut self, f: &Function, cc: IntCC, a: Value, b: Value, at: Block) {
        let (a, b) = (f.resolve(a), f.resolve(b));
        if !f.value_type(a).is_int() {
            return;
        }
        // A comparison of `hi - lo` against a constant: the lower bound of
        // the difference all the facts on it give (signed ones included).
        let diff = match (iconst_of(f, a), iconst_of(f, b)) {
            (Some(_), Some(_)) => return,
            (Some(_), None) => Some(b),
            (None, Some(_)) => Some(a),
            (None, None) => None,
        };
        if let Some(d) = diff {
            if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [hi, lo] }) = f.value_inst_data(d) {
                let (hi, lo) = (f.resolve(hi), f.resolve(lo));
                let (low, _) = self.derived_range(f, d, at, 0);
                if low > 0 && self.proves_order(f, false, false, lo, hi, at) {
                    self.add_window(f, lo, hi, low, at);
                }
            }
            return;
        }
        let (x, strict, y) = match cc {
            IntCC::Ult => (a, true, b),
            IntCC::Ule => (a, false, b),
            IntCC::Ugt => (b, true, a),
            IntCC::Uge => (b, false, a),
            _ => return,
        };
        let mut key = InstData::Binary { op: BinaryOp::Isub, args: [y, x] };
        normalize(&mut key);
        if let Some(pk) = pack_pure_key(&key)
            && let Some(&(inst, blk)) = self.pure.get(&pk)
            && self.dominates(blk, at)
        {
            let (low, _) = self.derived_range(f, f.first_result(inst), at, 0);
            if low > 0 {
                self.add_window(f, x, y, low, at);
            }
        }
        let sum = match (f.value_def(x), f.value_inst_data(x)) {
            (ValueDef::Result(inst, 0), Some(&InstData::Overflow { op: OverflowOp::Uadd, args: [p, q] })) => {
                let (p, q) = (f.resolve(p), f.resolve(q));
                let flag = f.resolve(f.result(inst, 1));
                let clear = iconst_of(f, flag).is_some_and(|(_, c)| c == 0) || self.fact(flag, at) == Some(false);
                match (iconst_of(f, p), iconst_of(f, q)) {
                    (None, Some((_, w))) if clear => Some((p, w)),
                    (Some((_, w)), None) if clear => Some((q, w)),
                    _ => None,
                }
            }
            _ => unsigned_offset(f, x).filter(|&(lo, w)| self.sum_cannot_wrap(f, x, lo, w, at)),
        };
        // `w` is a whole constant: `i128` -1 leaves no room for the strict one.
        if let Some((lo, w)) = sum
            && let Some(width) = w.checked_add(u128::from(strict))
        {
            self.add_window(f, lo, y, width, at);
        }
    }

    /// True if wrapping `sum = lo + w` cannot wrap at `at` (`sum >= w` or `lo <= MAX - w`).
    fn sum_cannot_wrap(&self, f: &Function, sum: Value, lo: Value, w: u128, at: Block) -> bool {
        let ty = f.value_type(lo);
        let max = mask(ty, u128::MAX);
        if f.value_type(sum) != ty || w > max >> 1 {
            return false;
        }
        let limit = max - w;
        let fits = |v: Value| {
            iconst_of(f, v).is_some_and(|(_, c)| c <= limit)
                || self.tight_umax(f, v).is_some_and(|m| m <= limit)
                || self.query_constant(f, IntCC::Ule, v, limit, at) == Some(true)
        };
        // A wrapped sum is below both `w` and `lo` (`a.get(i..i + 4)` tests
        // `i <= i + 4` first).
        if self.query_constant(f, IntCC::Uge, sum, w, at) == Some(true)
            || self.query_base(f, IntCC::Ule, lo, sum, at) == Some(true)
            || fits(lo)
            || self.add_no_overflow(f, lo, w, false, at)
        {
            return true;
        }
        // `lo <= y <= MAX - w` for an upper bound `y` (a length that a
        // guard before the loop bounded, the loop keeping `lo <= len`).
        self.upper_bloom & condition_bit(lo) != 0
            && self.upper.get(&lo).is_some_and(|bounds| {
                bounds.iter().any(|&(cc, y, blk)| {
                    matches!(cc, IntCC::Ult | IntCC::Ule | IntCC::Eq)
                        && self.dominates(blk, at)
                        && f.value_type(y) == ty
                        && iconst_of(f, y).is_none()
                        && fits(y)
                })
            })
    }

    fn add_window(&mut self, f: &Function, lo: Value, hi: Value, width: u128, at: Block) {
        let ty = f.value_type(lo);
        if lo == hi || width == 0 || !ty.is_int() || f.value_type(hi) != ty || width > mask(ty, u128::MAX) >> 1 {
            return;
        }
        // Entries whose block does not dominate `at` belong to subtrees the
        // walk has finished (dominator pre-order): they never hold again.
        let dt = self.dt;
        self.windows.retain(|w| w.at == at || dt.is_none_or(|d| d.dominates(w.at, at)));
        if self.windows.iter().any(|w| w.lo == lo && w.hi == hi && w.width >= width) {
            return;
        }
        if self.windows.len() == MAX_WINDOWS {
            self.windows.remove(0);
        }
        self.windows.push(Window { lo, hi, width, at });
    }

    /// Proves `x < y` (`<= y` if `!strict`) from a window `[lo, lo + w)` below `hi <= y`.
    fn in_window(&self, f: &Function, x: Value, strict: bool, y: Value, cur: Block) -> bool {
        if self.windows.is_empty() {
            return false;
        }
        let offset = unsigned_offset(f, x);
        self.windows.iter().any(|w| {
            let j = if w.lo == x {
                0
            } else {
                match offset {
                    Some((base, k)) if base == w.lo => k,
                    _ => return false,
                }
            };
            // An `i128` offset of -1 is `u128::MAX`: the strict sum must not wrap.
            j.checked_add(u128::from(strict)).is_some_and(|e| e <= w.width)
                && self.dominates(w.at, cur)
                && (w.hi == y || self.query_base(f, IntCC::Ule, w.hi, y, cur) == Some(true))
        })
    }

    fn record_condition(&mut self, f: &Function, v: Value, truth: bool, at: Block, depth: u8) {
        let v = f.resolve(v);
        self.set_fact(v, truth, at);
        match f.value_inst_data(v).copied() {
            Some(InstData::Icmp { cc, args: [x, y] }) => {
                let cc = if truth { cc } else { cc.inverse() };
                let (x, y) = (f.resolve(x), f.resolve(y));
                self.record_cmp(f, cc, x, y, at);
                if !cc.is_signed() && !matches!(cc, IntCC::Eq | IntCC::Ne) {
                    for v in [x, y] {
                        self.record_offset_order(f, v, at);
                    }
                }
            }
            // A true AND has two nonzero operands, a false OR two zero operands.
            Some(InstData::Binary { op, args })
                if depth > 0 && op == if truth { BinaryOp::Band } else { BinaryOp::Bor } =>
            {
                for arg in args {
                    self.record_condition(f, arg, truth, at, depth - 1);
                }
            }
            Some(InstData::Overflow { op: op @ (OverflowOp::Uadd | OverflowOp::Usub), args })
                if !truth && let ValueDef::Result(inst, 1) = f.value_def(v) =>
            {
                let result = f.resolve(f.first_result(inst));
                let a = f.resolve(args[0]);
                if op == OverflowOp::Uadd {
                    self.record_cmp(f, IntCC::Ule, a, result, at);
                    self.record_cmp(f, IntCC::Ule, f.resolve(args[1]), result, at);
                } else {
                    self.record_cmp(f, IntCC::Ule, result, a, at);
                }
            }
            _ => {}
        }
    }

    /// Splits `x < umin(p, q)` and `umax(p, q) < y` into facts on both operands.
    fn record_min_max(&mut self, f: &Function, cc: IntCC, a: Value, b: Value, at: Block, depth: u8) {
        let (lo, cc, hi) = match cc {
            IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => (a, cc, b),
            IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => (b, cc.swap(), a),
            _ => return,
        };
        let signed = cc.is_signed();
        let (min, max) = if signed { (BinaryOp::Smin, BinaryOp::Smax) } else { (BinaryOp::Umin, BinaryOp::Umax) };
        let parts = |v: Value, want: BinaryOp| match f.value_inst_data(v) {
            Some(&InstData::Binary { op, args: [p, q] }) if op == want => Some([f.resolve(p), f.resolve(q)]),
            _ => None,
        };
        let ty = f.value_type(lo);
        if let Some(args) = parts(hi, min) {
            for p in args {
                if f.value_type(p) == ty || !signed {
                    let (l, r) = comparison_sources(f, cc, lo, p);
                    self.add_rel(cc, l, r, at);
                    if depth > 1 {
                        self.record_min_max(f, cc, l, r, at, depth - 1);
                    }
                }
            }
        }
        if let Some(args) = parts(lo, max) {
            for p in args {
                if f.value_type(p) == f.value_type(hi) || !signed {
                    let (l, r) = comparison_sources(f, cc, p, hi);
                    self.add_rel(cc, l, r, at);
                    if depth > 1 {
                        self.record_min_max(f, cc, l, r, at, depth - 1);
                    }
                }
            }
        }
    }

    fn record_entry_nonnull(&mut self, f: &Function, entry: Block) {
        let params = f.block_params(entry);
        for &(idx, n) in f.deref_args.iter().chain(&f.ro_args) {
            if n > 0
                && let Some(&p) = params.get(idx as usize)
                && f.value_type(p).is_int()
            {
                self.set_fact(p, true, entry);
                self.add_const_rel(IntCC::Ne, p, 0, entry);
            }
        }
    }

    /// Inductive loop-header facts for params of `h`:
    /// `p <=u B` (invariant `B`, guarded +1/+w/-k back-edges), `p >=u c`, and `p != 0`.
    fn record_inductive(&mut self, f: &Function, decls: &ModuleDecls, cfg: &forge_ir::analysis::Cfg, dt: &DomTree, joins: &mut JoinCx, h: Block) {
        const MAX_EDGES: usize = 8;
        let preds = cfg.preds(h);
        if preds.len() > MAX_EDGES || !preds.iter().any(|&p| dt.dominates(h, p)) {
            return;
        }
        // Incoming edges: (from, is back edge, its conditions as `(lhs, kind, rhs)`).
        let mut edges: SmallVec<[(Block, bool, EdgeConds); 4]> = SmallVec::new();
        for (n, &pr) in preds.iter().enumerate() {
            if preds[..n].contains(&pr) {
                continue;
            }
            let back = dt.dominates(h, pr);
            let mut conds = SmallVec::new();
            if back {
                let Some(t) = f.terminator(pr) else { return };
                if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t) {
                    if then_dest.block == else_dest.block {
                        // Both edges reach `h`: no condition, and each
                        // edge has its own arguments.
                        return;
                    }
                    edge_conditions(f, cond, then_dest.block == h, &mut conds, 2);
                }
                let mut d = pr;
                let mut steps = 0;
                while d != h && steps < 32 {
                    let Some(s) = dt.idom(d) else { return };
                    if cfg.preds(d) == [s]
                        && let Some(t) = f.terminator(s)
                        && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                        && then_dest.block != else_dest.block
                    {
                        edge_conditions(f, cond, then_dest.block == d, &mut conds, 2);
                    }
                    d = s;
                    steps += 1;
                }
                if d != h {
                    return;
                }
            }
            edges.push((pr, back, conds));
        }
        let arg = |pr: Block, k: usize| -> Option<Value> {
            let t = f.terminator(pr)?;
            let mut found: Option<Option<Value>> = None;
            f.for_each_dest(t, |bc| {
                if bc.block == h {
                    let a = f.list(bc.args).get(k).map(|&a| f.resolve(a));
                    // Two edges with different values: give up.
                    found = Some(match found {
                        None => a,
                        Some(prev) if prev == a => a,
                        Some(_) => None,
                    });
                }
            });
            found.flatten()
        };
        let invariant = |joins: &mut JoinCx, v: Value| {
            iconst_of(f, v).is_some() || joins.def_block(f, v).is_some_and(|b| b != h && dt.dominates(b, h))
        };
        for (k, &p) in f.block_params(h).iter().enumerate() {
            let ty = f.value_type(p);
            if f.resolve(p) != p || !ty.is_int() || ty.bits() > 64 {
                continue;
            }
            let mut args: SmallVec<[Value; 4]> = SmallVec::new();
            for e in &edges {
                match arg(e.0, k) {
                    Some(a) if f.value_type(a) == ty => args.push(a),
                    _ => break,
                }
            }
            if args.len() != edges.len() {
                continue;
            }
            let has = |conds: &[(Value, Kind, Value)], l: Value, kind: Kind, r: Value| conds.contains(&(l, kind, r));
            let plus_one = |a: Value| unsigned_offset(f, a) == Some((p, 1));
            // `a` is `p - k` modulo the type's width, with `k >= 1`.
            let minus_k = |a: Value| -> Option<u128> {
                let (base, add) = unsigned_offset(f, a)?;
                if base != p {
                    return None;
                }
                let max = mask(ty, u128::MAX);
                // `p + add` is `p - (2^w - add)`.
                Some(max - (add & max) + 1)
            };
            // `r` is `B - p`: that `B`.
            let difference_of = |r: Value| match f.value_inst_data(r) {
                Some(&InstData::Binary { op: BinaryOp::Isub, args: [top, q] }) if f.resolve(q) == p => Some(f.resolve(top)),
                _ => None,
            };
            // `a` is `p + w` for a small `w`, and `conds` hold `B - p >= k`
            // for `k >= w`: with `p <= B` assumed, `p + w <= B`, exactly.
            let stepped_in_room = |conds: &[(Value, Kind, Value)], a: Value, b: Value| {
                let Some((base, w)) = unsigned_offset(f, a) else { return false };
                base == p
                    && w <= mask(ty, u128::MAX) >> 1
                    && conds.iter().any(|&(l, kind, r)| {
                        difference_of(r) == Some(b)
                            && iconst_of(f, l).is_some_and(|(_, k)| match kind {
                                Kind::Le => k >= w,
                                Kind::Lt => k + 1 >= w,
                                _ => false,
                            })
                    })
            };
            // Candidate bounds: entry invariants first, then bounds tested on the first back-edge.
            let mut bounds: SmallVec<[Value; 4]> = SmallVec::new();
            for (i, e) in edges.iter().enumerate() {
                if !e.1 {
                    let a = args[i];
                    if a != p && f.value_type(a) == ty && !bounds.contains(&a) && invariant(joins, a) {
                        bounds.push(a);
                    }
                }
            }
            if let Some((i, e)) = edges.iter().enumerate().find(|(_, e)| e.1) {
                let a = args[i];
                for &(l, kind, r) in &e.2 {
                    let ok = (l == a && matches!(kind, Kind::Lt | Kind::Le)) || (l == p && plus_one(a) && matches!(kind, Kind::Lt | Kind::Ne));
                    if ok && r != p && f.value_type(r) == ty && !bounds.contains(&r) && invariant(joins, r) {
                        bounds.push(r);
                    }
                    if let Some(top) = difference_of(r)
                        && top != p
                        && stepped_in_room(&e.2, a, top)
                        && !bounds.contains(&top)
                        && invariant(joins, top)
                    {
                        bounds.push(top);
                    }
                }
            }
            let mut upper: Option<Value> = None;
            for &b in &bounds {
                let holds = edges.iter().zip(&args).all(|(e, &a)| {
                    if !e.1 {
                        a == b
                            || iconst_of(f, a).is_some_and(|(_, c)| c == 0)
                            || self.proves_order(f, false, false, a, b, h)
                    } else {
                        a == p
                            || has(&e.2, a, Kind::Le, b)
                            || has(&e.2, a, Kind::Lt, b)
                            || (plus_one(a) && (has(&e.2, p, Kind::Lt, b) || has(&e.2, p, Kind::Ne, b)))
                            || minus_k(a).is_some_and(|k| guards_ge(f, &e.2, p, k))
                            || stepped_in_room(&e.2, a, b)
                    }
                });
                if holds {
                    self.add_rel(IntCC::Ule, p, b, h);
                    self.fact_conditions |= condition_bit(p);
                    upper = Some(b);
                    break;
                }
            }
            // A lower bound above zero.
            let mut low = u128::MAX;
            let lower = edges.iter().zip(&args).all(|(e, &a)| {
                if !e.1 {
                    iconst_of(f, a).is_some_and(|(_, c)| {
                        low = low.min(c);
                        true
                    })
                } else {
                    a == p
                        || (plus_one(a)
                            && e.2.iter().any(|&(l, kind, r)| {
                                l == p && (kind == Kind::Lt || (kind == Kind::Ne && Some(r) == upper))
                            }))
                }
            });
            if lower && low != 0 && low != u128::MAX {
                self.add_const_rel(IntCC::Uge, p, low, h);
                self.fact_conditions |= condition_bit(p);
            }
            // Nonzero loop-carried pointers (`NonNull`, `deref_args`, slice
            // iterators, and `select`s whose arms are `p` or provably nonzero).
            let entry_nonzero = |v: Value| known_nonzero(f, decls, v) || self.query_constant(f, IntCC::Ne, v, 0, h) == Some(true);
            let arm_nonzero = |v: Value| v == p || entry_nonzero(v);
            let nonzero = edges.iter().zip(&args).all(|(e, &a)| {
                if !e.1 {
                    entry_nonzero(a)
                } else {
                    arm_nonzero(a)
                        || matches!(
                            f.value_inst_data(a),
                            Some(&InstData::Select { args: [x, y], .. })
                                if arm_nonzero(f.resolve(x)) && arm_nonzero(f.resolve(y))
                        )
                }
            });
            if nonzero {
                self.set_fact(p, true, h);
                self.add_const_rel(IntCC::Ne, p, 0, h);
            }
        }
    }

    fn record_offset_order(&mut self, f: &Function, v: Value, at: Block) {
        let Some((base, k)) = unsigned_offset(f, v) else { return };
        let limit = mask(f.value_type(v), u128::MAX) - k;
        let source = unsigned_source(f, base);
        match self.query_constant(f, IntCC::Ule, base, limit, at) {
            Some(false) => self.add_rel(IntCC::Ult, v, source, at),
            Some(true) => self.add_rel(IntCC::Ult, source, v, at),
            None if self.query_constant(f, IntCC::Ult, v, k, at) == Some(true) => {
                self.add_rel(IntCC::Ult, v, source, at);
            }
            None if self.add_no_overflow(f, base, k, false, at)
                || self.query_constant(f, IntCC::Uge, v, k, at) == Some(true)
                || crate::instcombine::umax_upto(f, base, 0, 2) <= limit =>
            {
                self.add_rel(IntCC::Ult, source, v, at);
            }
            None => {}
        }
    }

    fn proves_order(&self, f: &Function, signed: bool, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        let cc = less_cc(signed, strict);
        let (x, y) = comparison_sources(f, cc, x, y);
        self.query_base(f, cc, x, y, cur)
            .unwrap_or_else(|| self.proves_transitive_order(f, signed, strict, x, y, cur))
    }

    /// A two-edge chain is enough for a loop index or subslice with
    /// `i < mid <= len`. Equality can bridge either order.
    fn proves_transitive_order(&self, f: &Function, signed: bool, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        if self.upper_bloom & condition_bit(x) == 0 {
            return false;
        }
        self.upper.get(&x).is_some_and(|bounds| bounds.iter().any(|&(known, mid, at)| {
            if !self.dominates(at, cur)
                || (known != IntCC::Eq && known.is_signed() != signed)
                || (signed && f.value_type(x) != f.value_type(mid))
            {
                return false;
            }
            let strict = strict && !strict_order(known);
            self.query_base(f, less_cc(signed, strict), mid, y, cur) == Some(true)
        }))
    }

    fn query_cmp(&self, f: &Function, cc: IntCC, x: Value, y: Value, cur: Block) -> Option<bool> {
        if !self.has_facts() {
            return None;
        }
        let (a, b) = comparison_sources(f, cc, x, y);
        if let Some(t) = self.query_base(f, cc, a, b, cur).or_else(|| {
            if (a, b) != (x, y) { self.query_base(f, cc, x, y, cur) } else { None }
        }) {
            return Some(t);
        }
        for (want, result) in [(cc, true), (cc.inverse(), false)] {
            let signed = want.is_signed();
            let strict = strict_order(want);
            let (lhs, rhs) = match want {
                IntCC::Ult | IntCC::Ule | IntCC::Slt | IntCC::Sle => (a, b),
                IntCC::Ugt | IntCC::Uge | IntCC::Sgt | IntCC::Sge => (b, a),
                _ => continue,
            };
            if self.proves_transitive_order(f, signed, strict, lhs, rhs, cur)
                || (!signed && self.proves_unsigned_order(f, strict, lhs, rhs, cur))
            {
                return Some(result);
            }
        }
        None
    }

    /// Proves `base + k < y` (`<= y`) from `base < top - c` with `top >= c`, `top <= y`, `k <= c` (no wrap).
    fn below_offset_bound(&self, f: &Function, base: Value, k: u128, strict: bool, y: Value, cur: Block) -> bool {
        let ty = f.value_type(base);
        let max = mask(ty, u128::MAX);
        if k > max >> 1 || self.upper_bloom & condition_bit(base) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&base) else { return false };
        bounds.iter().any(|&(cc, mid, at)| {
            if !matches!(cc, IntCC::Ult | IntCC::Ule) || !self.dominates(at, cur) || f.value_type(mid) != ty {
                return false;
            }
            // mid = top + m with m = 2^w - c: top - c.
            let Some((top, m)) = unsigned_offset(f, mid) else { return false };
            let c = max - m + 1;
            if c > max >> 1 || f.value_type(top) != ty {
                return false;
            }
            let slack = c + u128::from(cc == IntCC::Ult);
            k + u128::from(strict) <= slack
                && self.query_constant(f, IntCC::Uge, top, c, cur) == Some(true)
                && (top == y || self.query_base(f, IntCC::Ule, top, y, cur) == Some(true))
        })
    }

    /// Proves `(p << s) + k < y` (`k < 2^s`, `+` or `|`) from `p < (top >> s)` and `top <= y`.
    fn below_scaled_bound(&self, f: &Function, x: Value, y: Value, cur: Block) -> bool {
        let shifted = |v: Value| match f.value_inst_data(v) {
            Some(&InstData::Binary { op: BinaryOp::Ishl, args: [p, s] }) => {
                iconst_of(f, f.resolve(s)).map(|(_, s)| (f.resolve(p), s))
            }
            _ => None,
        };
        let ty = f.value_type(x);
        let (p, s, k) = if let Some((p, s)) = shifted(x) {
            (p, s, 0)
        } else {
            let Some(&InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Bor, args: [a, b] }) = f.value_inst_data(x) else { return false };
            let (a, b) = (f.resolve(a), f.resolve(b));
            let (sh, k) = match (iconst_of(f, a), iconst_of(f, b)) {
                (None, Some((_, k))) => (a, k),
                (Some((_, k)), None) => (b, k),
                _ => return false,
            };
            let Some((p, s)) = shifted(sh) else { return false };
            (p, s, k)
        };
        if s == 0 || s >= u128::from(ty.bits()) || k >> s != 0 || f.value_type(p) != ty || self.upper_bloom & condition_bit(p) == 0 {
            return false;
        }
        let Some(bounds) = self.upper.get(&p) else { return false };
        bounds.iter().any(|&(cc, mid, at)| {
            cc == IntCC::Ult
                && self.dominates(at, cur)
                && matches!(f.value_inst_data(mid), Some(&InstData::Binary { op: BinaryOp::Ushr, args: [top, sh] })
                    if iconst_of(f, f.resolve(sh)).is_some_and(|(_, t)| t == s)
                        && f.value_type(top) == ty
                        && (f.resolve(top) == y || self.query_base(f, IntCC::Ule, f.resolve(top), y, cur) == Some(true)))
        })
    }

    fn proves_unsigned_order(&self, f: &Function, strict: bool, x: Value, y: Value, cur: Block) -> bool {
        // A narrow or masked index fits when a lower bound on the length
        // covers the entire range of the index.
        if self.const_rel.contains_key(&y) {
            let max = crate::instcombine::umax_upto(f, x, 0, 2);
            if self.query_constant(f, less_cc(false, strict).swap(), y, max, cur) == Some(true) {
                return true;
            }
        }
        if self.in_window(f, x, strict, y, cur) {
            return true;
        }
        if let Some(&InstData::Binary { op: BinaryOp::Urem, args: [_, divisor] }) = f.value_inst_data(x)
            && unsigned_source(f, f.resolve(divisor)) == y
            && self.query_constant(f, IntCC::Ne, y, 0, cur) == Some(true)
        {
            return true;
        }
        if let Some(&InstData::Binary { op: BinaryOp::Isub, args: [base, delta] }) = f.value_inst_data(x)
            && self.proves_order(f, false, false, f.resolve(delta), f.resolve(base), cur)
            && self.proves_order(f, false, strict, f.resolve(base), y, cur)
        {
            // A guarded subtraction is no greater than its left operand.
            return true;
        }
        if self.below_scaled_bound(f, x, y, cur) {
            return true;
        }
        if let Some((base, k)) = unsigned_offset(f, x) {
            // base < y implies base + 1 <= y, without overflow.
            if k == 1 && !strict && self.proves_order(f, false, true, base, y, cur) {
                return true;
            }
            if self.below_offset_bound(f, base, k, strict, y, cur) {
                return true;
            }
            // Adding k lowers the value exactly when it wraps. For
            // base - C this is the case base >= C.
            let limit = mask(f.value_type(x), u128::MAX) - k;
            if self.query_constant(f, IntCC::Ugt, base, limit, cur) == Some(true)
                && self.proves_order(f, false, false, base, y, cur)
            {
                return true;
            }
        }
        if let Some((base, k)) = unsigned_offset(f, y)
            && self.query_base(f, IntCC::Ule, x, unsigned_source(f, base), cur) == Some(true)
        {
            // If base + k does not wrap (equivalently base <= MAX - k or y >= k),
            // then base < base + k = y.
            let limit = mask(f.value_type(y), u128::MAX) - k;
            return self.query_constant(f, IntCC::Ule, base, limit, cur) == Some(true)
                || self.query_constant(f, IntCC::Uge, y, k, cur) == Some(true)
                || self.add_no_overflow(f, base, k, false, cur)
                || crate::instcombine::umax_upto(f, base, 0, 2) <= limit;
        }
        false
    }
}

/// An unsigned order between two values, as a branch establishes it.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Kind {
    Lt,
    Le,
    Ne,
    /// The value is nonzero (branched on directly); the right operand is
    /// unused.
    NonZero,
}

/// Comparisons known on an edge, as [`edge_conditions`] lists them.
type EdgeConds = SmallVec<[(Value, Kind, Value); 8]>;

/// Extracts unsigned order and nonzero facts implied by `cond == truth` (recursing into `band`/`bor`).
fn edge_conditions(f: &Function, cond: Value, truth: bool, out: &mut EdgeConds, depth: u8) {
    let cond = f.resolve(cond);
    match f.value_inst_data(cond).copied() {
        Some(InstData::Icmp { cc, args: [x, y] }) => {
            let cc = if truth { cc } else { cc.inverse() };
            let (x, y) = (f.resolve(x), f.resolve(y));
            let mut push = |e| {
                if out.len() < out.inline_size() * 2 {
                    out.push(e);
                }
            };
            match cc {
                IntCC::Ult => push((x, Kind::Lt, y)),
                IntCC::Ugt => push((y, Kind::Lt, x)),
                IntCC::Ule => push((x, Kind::Le, y)),
                IntCC::Uge => push((y, Kind::Le, x)),
                IntCC::Ne => {
                    push((x, Kind::Ne, y));
                    push((y, Kind::Ne, x));
                }
                IntCC::Eq => {
                    push((x, Kind::Le, y));
                    push((y, Kind::Le, x));
                }
                // Signed `p > 0` / `p >= 1` also implies `p != 0` in the unsigned domain.
                IntCC::Sgt | IntCC::Sge if iconst_of(f, y).is_some_and(|(ty, k)| {
                    let c = sext(ty, k);
                    c >= if cc == IntCC::Sgt { 0 } else { 1 }
                }) =>
                {
                    push((x, Kind::NonZero, x));
                }
                IntCC::Slt | IntCC::Sle if iconst_of(f, x).is_some_and(|(ty, k)| {
                    let c = sext(ty, k);
                    c >= if cc == IntCC::Slt { 0 } else { 1 }
                }) =>
                {
                    push((y, Kind::NonZero, y));
                }
                _ => {}
            }
        }
        Some(InstData::Binary { op, args }) if depth > 0 && op == if truth { BinaryOp::Band } else { BinaryOp::Bor } => {
            for a in args {
                edge_conditions(f, a, truth, out, depth - 1);
            }
        }
        _ if truth && f.value_type(cond).is_int() && out.len() < out.inline_size() * 2 => {
            out.push((cond, Kind::NonZero, cond));
        }
        _ => {}
    }
}

/// Whether `conds` (unsigned facts holding on an edge) prove `p >= k` for
/// a constant `k` of `p`'s type.
fn guards_ge(f: &Function, conds: &EdgeConds, p: Value, k: u128) -> bool {
    if k == 0 {
        return true;
    }
    conds.iter().any(|&(l, kind, r)| match kind {
        Kind::NonZero => l == p && k <= 1,
        Kind::Ne => {
            k <= 1
                && ((l == p && iconst_of(f, r).is_some_and(|(_, c)| c == 0))
                    || (r == p && iconst_of(f, l).is_some_and(|(_, c)| c == 0)))
        }
        Kind::Le => r == p && iconst_of(f, l).is_some_and(|(_, c)| c >= k),
        Kind::Lt => r == p && iconst_of(f, l).is_some_and(|(_, c)| c + 1 >= k),
    })
}

/// A nonzero constant offset, represented modulo the result's width.
fn unsigned_offset(f: &Function, v: Value) -> Option<(Value, u128)> {
    let InstData::Binary { op, args: [a, b] } = *f.value_inst_data(v)? else { return None };
    let (base, k) = match op {
        BinaryOp::Iadd => iconst_of(f, b).map(|(_, k)| (a, k)).or_else(|| iconst_of(f, a).map(|(_, k)| (b, k)))?,
        BinaryOp::Isub => {
            let (ty, k) = iconst_of(f, b)?;
            (a, mask(ty, k.wrapping_neg()))
        }
        _ => return None,
    };
    (k != 0).then(|| (f.resolve(base), k))
}

/// Normalizes a pure instruction for hashing (in place); returns whether it changed.
#[inline(always)]
fn normalize(d: &mut InstData) -> bool {
    match d {
        // Float operands are never swapped: NaN payload propagation depends on order.
        InstData::Binary { op, args } if op.is_commutative() && !op.is_float() && args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::Overflow { op, args }
            if matches!(op, OverflowOp::Uadd | OverflowOp::Sadd | OverflowOp::Umul | OverflowOp::Smul)
                && args[0] > args[1] =>
        {
            args.swap(0, 1);
            true
        }
        InstData::Icmp { cc, args } if args[0] > args[1] => {
            args.swap(0, 1);
            *cc = cc.swap();
            true
        }
        InstData::Fcmp { cc: FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno, args } if args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::VBinary { op, shape, args } if op.is_commutative() && !shape.is_float() && args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        InstData::VIcmp { cc, args, .. } if args[0] > args[1] => {
            args.swap(0, 1);
            *cc = cc.swap();
            true
        }
        InstData::VFcmp { cc: FloatCC::Eq | FloatCC::Ne | FloatCC::Ord | FloatCC::Uno, args, .. } if args[0] > args[1] => {
            args.swap(0, 1);
            true
        }
        _ => false,
    }
}

pub fn cse(f: &mut Function, cx: &PassCtx) -> bool {
    LAST_NORMALIZED.with(|c| c.set(false));
    let removed = remove_unreachable_blocks(f);
    if f.layout.is_empty() {
        return removed;
    }
    if f.layout.len() == 1 {
        let entry = f.layout[0];
        let insts = f.block_insts(entry);
        let live = insts.len();
        let mut loads = 0usize;
        let mut has_store = false;
        let mut math_calls = 0usize;
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { .. } => loads += 1,
                InstData::Store { .. } => has_store = true,
                InstData::Call { callee, .. } if is_pure_math_libcall(cx.decls, callee) => {
                    math_calls += 1;
                }
                _ => {}
            }
        }
        let has_loads = loads >= 2 || (loads == 1 && has_store);
        let has_math_calls = math_calls >= 2
            && !insts.iter().any(|&i| {
                matches!(*f.inst(i), InstData::Call { callee, .. } if is_fp_env_or_errno_call(cx.decls, callee))
            });
        let alias = if has_loads { Some(AliasInfo::shared_recycled(f, &[entry], cx, !removed)) } else { None };
        let mut tables = TABLES.try_with(|t| std::mem::take(&mut *t.borrow_mut())).unwrap_or_default();
        tables.pure.reserve((live / 2).min(2048));
        let has_umax = compute_acyclic_umax(f, None, &[entry], &mut tables.umax);
        let mut st = State {
            dt: None,
            pure: tables.pure,
            pure_large: tables.pure_large,
            select_conditions: 0,
            select_vals_bloom: 0,
            overflow_keys: false,
            fact_conditions: 0,
            rel_bloom: 0,
            const_rel_bloom: 0,
            upper_bloom: 0,
            facts: tables.facts,
            rel: tables.rel,
            const_rel: tables.const_rel,
            upper: tables.upper,
            windows: SmallVec::new(),
            umax: tables.umax,
            has_umax,
        };
        st.record_entry_nonnull(f, entry);
        let mut mem: Vec<MemFact> = tables.spare.pop().unwrap_or_default();
        let mut math: Vec<MathCallFact> = Vec::new();
        let mut out = tables.out;
        let mut alias_bloom = 0u64;
        let mut has_const_alias = false;
        let c = process_block(
            f,
            cx,
            entry,
            &mut st,
            alias.as_deref(),
            &mut mem,
            has_math_calls,
            &mut math,
            &mut out,
            &mut alias_bloom,
            &mut has_const_alias,
            true,
        );
        if mem.capacity() != 0 {
            mem.clear();
            tables.spare.push(mem);
        }
        Tables::give_back(Tables {
            pure: st.pure,
            pure_large: st.pure_large,
            facts: st.facts,
            rel: st.rel,
            const_rel: st.const_rel,
            upper: st.upper,
            umax: st.umax,
            spare: tables.spare,
            out,
            npreds: tables.npreds,
            clobbers: tables.clobbers,
            clobbers_local: tables.clobbers_local,
            clean: tables.clean,
            clean_local: tables.clean_local,
            slot_writes: tables.slot_writes,
            joins_inst_block: tables.joins_inst_block,
            block_has_load: tables.block_has_load,
            subtree_has_load: tables.subtree_has_load,
        });
        return removed || c;
    }
    let ana = crate::util::analyses_dom(f);
    let (cfg, dt) = (&ana.cfg, ana.dt());
    let Some(&entry) = dt.rpo.first() else { return removed };
    let nblocks = f.blocks.len();
    // The tables of the previous function on this thread, empty, so that
    // they are not allocated (and grown) again for every function.
    let mut tables = TABLES.try_with(|t| std::mem::take(&mut *t.borrow_mut())).unwrap_or_default();
    let mut block_has_load = tables.block_has_load;
    block_has_load.clear();
    block_has_load.resize(nblocks, false);
    let mut loads = 0usize;
    let mut load_block = Block::INVALID;
    let mut has_store = false;
    let mut math_calls = 0usize;
    let mut live = 0usize;
    for &b in &dt.rpo {
        let insts = f.block_insts(b);
        live += insts.len();
        let mut b_load = false;
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { .. } => {
                    loads += 1;
                    load_block = b;
                    b_load = true;
                }
                InstData::Store { .. } => {
                    has_store = true;
                }
                InstData::Call { callee, .. } if is_pure_math_libcall(cx.decls, callee) => {
                    math_calls += 1;
                }
                _ => {}
            }
        }
        if b_load {
            block_has_load[b.index()] = true;
        }
    }
    let has_loads = loads >= 2 || (loads == 1 && (has_store || cfg.preds(load_block).contains(&load_block)));
    let has_math_calls = math_calls >= 2
        && !dt.rpo.iter().any(|&b| {
            f.block_insts(b).iter().any(|&i| {
                matches!(*f.inst(i), InstData::Call { callee, .. } if is_fp_env_or_errno_call(cx.decls, callee))
            })
        });
    let mut subtree_has_load = tables.subtree_has_load;
    subtree_has_load.clear();
    if has_loads {
        subtree_has_load.extend_from_slice(&block_has_load);
        for &b in dt.rpo.iter().rev() {
            if subtree_has_load[b.index()]
                && let Some(p) = dt.idom(b)
            {
                subtree_has_load[p.index()] = true;
            }
        }
    }
    let alias = if has_loads { Some(AliasInfo::shared_recycled(f, &dt.rpo, cx, !removed)) } else { None };
    // Incoming edge counts.
    let mut npreds = tables.npreds;
    npreds.clear();
    npreds.resize(nblocks, 0);
    for &b in &f.layout {
        if let Some(t) = f.terminator(b) {
            match *f.inst(t) {
                InstData::Jump { dest } => npreds[dest.block.index()] += 1,
                InstData::Brif { then_dest, else_dest, .. } => {
                    npreds[then_dest.block.index()] += 1;
                    npreds[else_dest.block.index()] += 1;
                }
                InstData::Invoke { normal, unwind, .. } => {
                    npreds[normal.block.index()] += 1;
                    npreds[unwind.block.index()] += 1;
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    for &(_, bc) in &sw.cases {
                        npreds[bc.block.index()] += 1;
                    }
                    npreds[sw.default.block.index()] += 1;
                }
                _ => {}
            }
        }
    }
    // A unique edge from the immediate dominator inherits its memory facts
    // directly. Only the other blocks ask which paths clobber memory.
    let needs_regions = has_loads && dt.rpo.iter().skip(1).any(|&b| {
        npreds[b.index()] != 1 || dt.idom(b).is_none_or(|p| cfg.preds(b) != [p])
    });
    // Which blocks may write memory, found when first asked (what the pass
    // changes in a block never changes that).
    let mut clobbers_flags = tables.clobbers;
    clobbers_flags.clear();
    if needs_regions {
        clobbers_flags.resize(nblocks, CLOBBERS_UNKNOWN);
    }
    let mut clobbers = Clobbers { flags: clobbers_flags };
    // Blocks that may write a non-escaping stack slot (calls cannot),
    // computed lazily on demand.
    let track_local = alias.as_ref().is_some_and(|a| needs_regions && a.escaped.count() < f.slots.len());
    let mut clobbers_local_flags = tables.clobbers_local;
    clobbers_local_flags.clear();
    if track_local {
        clobbers_local_flags.resize(nblocks, CLOBBERS_UNKNOWN);
    }
    // Lazy per-block slot-write bitset, populated only when some slot escapes solely to `nocapture` params.
    let has_exposed = alias.as_ref().is_some_and(|a| a.has_exposed());
    let mut slot_writes = tables.slot_writes;
    slot_writes.clear();

    // Sized for half the instructions at once, instead of growing
    // (and rehashing) through every power of two up to there.
    tables.pure.reserve((live / 2).min(2048));
    let has_umax = compute_acyclic_umax(f, Some(cfg), &dt.rpo, &mut tables.umax);
    let mut st = State {
        dt: Some(dt),
        pure: tables.pure,
        pure_large: tables.pure_large,
        select_conditions: 0,
        select_vals_bloom: 0,
        overflow_keys: false,
        fact_conditions: 0,
        rel_bloom: 0,
        const_rel_bloom: 0,
        upper_bloom: 0,
        facts: tables.facts,
        rel: tables.rel,
        const_rel: tables.const_rel,
        upper: tables.upper,
        windows: SmallVec::new(),
        umax: tables.umax,
        has_umax,
    };
    st.record_entry_nonnull(f, entry);
    let mut changed = removed;

    struct Frame {
        block: Block,
        child: usize,
        mem_out: Vec<MemFact>,
        math_out: Vec<MathCallFact>,
        prev_bloom: u64,
    }
    let mut stack: Vec<Frame> = Vec::with_capacity(dt.rpo.len().min(16));
    // Fact lists of the blocks that are done, to be filled again.
    let mut spare: Vec<Vec<MemFact>> = tables.spare;
    let mut out: Vec<Inst> = tables.out;
    let mut clean = tables.clean;
    clean.clear();
    clean.resize(clobbers.flags.len(), CLEAN_UNKNOWN);
    let mut clean_local = tables.clean_local;
    clean_local.clear();
    clean_local.resize(clobbers_local_flags.len(), CLEAN_UNKNOWN);
    let mut math_clobbers_flags: Vec<u8> = if has_math_calls { vec![CLOBBERS_UNKNOWN; nblocks] } else { Vec::new() };
    let mut clean_math: Vec<u8> = if has_math_calls { vec![CLEAN_UNKNOWN; nblocks] } else { Vec::new() };
    let mut alias_bloom = 0u64;
    let mut has_const_alias = false;
    let mut joins_inst_block = tables.joins_inst_block;
    joins_inst_block.clear();
    let mut joins = JoinCx { budget: 1024 + 4 * live, inst_block: joins_inst_block };
    let mut region_budget = 1024 + 2 * live;

    let mut pending: Option<(Block, Option<usize>)> = Some((entry, None));
    loop {
        if let Some((b, parent)) = pending.take() {
            let mut mem: Vec<MemFact> = Vec::new();
            let mut math: Vec<MathCallFact> = Vec::new();
            let mut got_mem = false;
            let track_mem = has_loads && subtree_has_load[b.index()];
            let is_leaf = dt.children[b.index()].is_empty();
            if let Some(pi) = parent {
                let p = stack[pi].block;
                // Facts from the dominating branch.
                if npreds[b.index()] == 1
                    && let Some(t) = f.terminator(p)
                    && let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
                    && then_dest.block != else_dest.block
                {
                    st.record_condition(f, cond, then_dest.block == b, b, 3);
                }
                if !f.block_params(b).is_empty() && cfg.preds(b).len() >= 2 {
                    st.record_inductive(f, cx.decls, cfg, dt, &mut joins, b);
                }
                if has_math_calls && !stack[pi].math_out.is_empty() {
                    let single = npreds[b.index()] == 1 && cfg.preds(b) == [p];
                    let inherit_math = single
                        || region_clean(cfg, dt, b, &mut |q| math_clobbers_at(f, cx, &mut math_clobbers_flags, q), &mut clean_math, 0);
                    if inherit_math {
                        if stack[pi].child == dt.children[p.index()].len() {
                            math = std::mem::take(&mut stack[pi].math_out);
                        } else {
                            math.extend_from_slice(&stack[pi].math_out);
                        }
                    }
                }
                if track_mem {
                    if !stack[pi].mem_out.is_empty() {
                        let single = npreds[b.index()] == 1 && cfg.preds(b) == [p];
                        let inherit = single || region_clean(cfg, dt, b, &mut |q| clobbers.get(f, cx, q), &mut clean, 0);
                        if inherit {
                            if stack[pi].child == dt.children[p.index()].len() {
                                // Last dominator child of `p`: take `mem_out` in O(1) without copying.
                                mem = std::mem::take(&mut stack[pi].mem_out);
                                got_mem = true;
                            } else {
                                mem = spare.pop().unwrap_or_default();
                                got_mem = true;
                                let pmem = &stack[pi].mem_out;
                                // Room for the block's own facts.
                                mem.reserve(pmem.len() + 4);
                                mem.extend_from_slice(pmem);
                            }
                        } else {
                            mem = spare.pop().unwrap_or_default();
                            got_mem = true;
                            let pmem = &stack[pi].mem_out;
                            if let Some(alias) = &alias
                                && has_exposed
                                && pmem.iter().any(|m| alias.is_exposed(m.loc.base))
                            {
                                if slot_writes.is_empty() {
                                    slot_writes.resize_with(nblocks, || None);
                                }
                                // Preserve `nocapture`-only slots untouched across the join region.
                                let local_ok = pmem.iter().any(|m| alias.is_local(m.loc.base))
                                    && region_clean(cfg, dt, b, &mut |q| clobbers_local_at(f, alias, &mut clobbers_local_flags, q), &mut clean_local, 0);
                                let mut known: SmallVec<[(StackSlot, bool); 4]> = SmallVec::new();
                                for m in pmem {
                                    let keep = m.readonly
                                        || (local_ok && alias.is_local(m.loc.base))
                                        || match m.loc.base {
                                            Base::Slot(s) if alias.is_exposed(m.loc.base) => match known.iter().find(|k| k.0 == s) {
                                                Some(k) => k.1,
                                                None if known.len() < 4 => {
                                                    let ok = slot_region_clean(f, cx, alias, cfg, dt, b, s, &mut slot_writes);
                                                    known.push((s, ok));
                                                    ok
                                                }
                                                None => false,
                                            },
                                            _ => false,
                                        };
                                    if keep {
                                        mem.push(*m);
                                    }
                                }
                            } else if let Some(alias) = &alias
                                && pmem.iter().any(|m| alias.is_local(m.loc.base))
                                && region_clean(cfg, dt, b, &mut |q| clobbers_local_at(f, alias, &mut clobbers_local_flags, q), &mut clean_local, 0)
                            {
                                // Only calls and stores elsewhere in between:
                                // non-escaping slots keep their contents.
                                mem.extend(pmem.iter().filter(|m| m.readonly || alias.is_local(m.loc.base)));
                            } else {
                                mem.extend(pmem.iter().filter(|m| m.readonly));
                            }
                            if let Some(alias) = &alias {
                                if cx.level == crate::OptLevel::O3 && f.opt_size.level() == 0 {
                                    preserve_region_load_facts(f, cx, alias, cfg, dt, b, pmem, &mut mem, &mut region_budget);
                                }
                                changed |= merge_loads(f, cx, alias, cfg, dt, b, p, pmem, &mut mem, &mut clobbers, &mut clean);
                            }
                        }
                    }
                    if npreds[b.index()] >= 2 && let Some(alias) = &alias {
                        if !got_mem {
                            mem = spare.pop().unwrap_or_default();
                            got_mem = true;
                        }
                        if block_has_load[b.index()] || cfg.preds(b).len() == 2 {
                            changed |= header_loads(f, cx, alias, cfg, dt, b, &mut mem);
                        }
                        if block_has_load[b.index()] {
                            changed |= join_loads(f, cx, alias, cfg, dt, &npreds, b, &mut mem, &mut joins);
                        }
                    }
                }
            }
            if !got_mem && track_mem {
                mem = spare.pop().unwrap_or_default();
            }
            let prev_bloom = alias_bloom;
            let c = process_block(
                f,
                cx,
                b,
                &mut st,
                if track_mem { alias.as_deref() } else { None },
                &mut mem,
                has_math_calls,
                &mut math,
                &mut out,
                &mut alias_bloom,
                &mut has_const_alias,
                is_leaf,
            );
            changed |= c;
            if is_leaf {
                alias_bloom = prev_bloom;
                if mem.capacity() != 0 {
                    mem.clear();
                    spare.push(mem);
                }
            } else {
                stack.push(Frame { block: b, child: 0, mem_out: mem, math_out: math, prev_bloom });
            }
        }
        let Some(top) = stack.last_mut() else { break };
        let b = top.block;
        if top.child < dt.children[b.index()].len() {
            let c = dt.children[b.index()][top.child];
            top.child += 1;
            pending = Some((c, Some(stack.len() - 1)));
            continue;
        }
        if let Some(fr) = stack.pop() {
            alias_bloom = fr.prev_bloom;
            let mut done = fr.mem_out;
            if done.capacity() != 0 {
                done.clear();
                spare.push(done);
            }
        }
    }
    // Fact lists still on the stack go back to the spares too.
    spare.extend(stack.into_iter().map(|fr| fr.mem_out).filter(|v| v.capacity() != 0));
    Tables::give_back(Tables {
        pure: st.pure,
        pure_large: st.pure_large,
        facts: st.facts,
        rel: st.rel,
        const_rel: st.const_rel,
        upper: st.upper,
        umax: st.umax,
        spare,
        out,
        npreds,
        clobbers: clobbers.flags,
        clobbers_local: clobbers_local_flags,
        clean,
        clean_local,
        slot_writes,
        joins_inst_block: joins.inst_block,
        block_has_load,
        subtree_has_load,
    });
    // Every use was visited after its definition (dominator pre-order) and
    // resolved, so no aliased operands remain.
    changed
}

/// The tables of [`cse`], kept on each thread from one function to the next.
#[derive(Default)]
struct Tables {
    pure: FxHashMap<(u64, u64), (Inst, Block)>,
    pure_large: FxHashMap<InstData, (Inst, Block)>,
    facts: FxHashMap<Value, (bool, Block)>,
    rel: FxHashMap<(Value, Value), RelationFacts>,
    const_rel: FxHashMap<Value, ConstantFacts>,
    upper: FxHashMap<Value, UpperBounds>,
    umax: Vec<u128>,
    spare: Vec<Vec<MemFact>>,
    out: Vec<Inst>,
    npreds: Vec<u32>,
    clobbers: Vec<u8>,
    clobbers_local: Vec<u8>,
    clean: Vec<u8>,
    clean_local: Vec<u8>,
    slot_writes: Vec<Option<SlotWrites>>,
    joins_inst_block: Vec<Block>,
    block_has_load: Vec<bool>,
    subtree_has_load: Vec<bool>,
}

thread_local! {
    static TABLES: std::cell::RefCell<Tables> = std::cell::RefCell::new(Tables::default());
}

impl Tables {
    /// Empties the tables and keeps them for the next function, unless one
    /// grew so large that clearing it would cost more than a new one.
    fn give_back(mut t: Tables) {
        fn reset<K, V>(m: &mut FxHashMap<K, V>, max: usize) {
            if m.capacity() > max {
                *m = FxHashMap::default();
            } else {
                m.clear();
            }
        }
        reset(&mut t.pure, 4096);
        reset(&mut t.pure_large, 512);
        reset(&mut t.facts, 1024);
        reset(&mut t.rel, 1024);
        reset(&mut t.const_rel, 1024);
        reset(&mut t.upper, 1024);
        t.umax.clear();
        if t.umax.capacity() > 1 << 16 {
            t.umax = Vec::new();
        }
        t.spare.retain(|v| v.capacity() <= 1024);
        t.spare.truncate(64);
        if t.spare.capacity() > 128 {
            t.spare.shrink_to(64);
        }
        for v in &mut t.spare {
            v.clear();
        }
        if t.out.capacity() > 1 << 16 {
            t.out = Vec::new();
        }
        t.slot_writes.clear();
        if t.slot_writes.capacity() > 1024 {
            t.slot_writes = Vec::new();
        }
        if [t.npreds.capacity(), t.clobbers.capacity(), t.clobbers_local.capacity(), t.clean.capacity(),
            t.clean_local.capacity(), t.joins_inst_block.capacity(), t.block_has_load.capacity(), t.subtree_has_load.capacity()].into_iter().all(|cap| cap <= 1 << 16)
        {
            let _ = TABLES.try_with(|c| *c.borrow_mut() = t);
        }
    }
}

/// Per-predecessor local memory facts and clobber summary for merge evaluation.
struct PredMem {
    block: Block,
    /// Every fact of the merge's dominator holds at the end.
    clean: bool,
    /// The only way in is from the merge's dominator.
    below_dom: bool,
    /// An instruction that may write anything (or too many to look at).
    opaque: bool,
    facts: SmallVec<[MemFact; 8]>,
    writes: SmallVec<[(Loc, Inst); 8]>,
    calls: SmallVec<[Inst; 2]>,
}

#[inline]
fn is_deferred_wide_slot(f: &Function, base: Base) -> bool {
    crate::util::defer_wide_slots()
        && matches!(base, Base::Slot(s) if f.slots[s.index()].size >= 32)
}

impl PredMem {
    fn scan(f: &Function, cx: &PassCtx, alias: &AliasInfo, block: Block, below_dom: bool) -> PredMem {
        let mut pm = PredMem { block, clean: false, below_dom, opaque: false, facts: SmallVec::new(), writes: SmallVec::new(), calls: SmallVec::new() };
        let insts = f.block_insts(block);
        if insts.len() > 64 {
            pm.opaque = true;
            return pm;
        }
        for &i in insts {
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if base != Base::Unknown && !is_deferred_wide_slot(f, base) && !flags.contains(MemFlags::VOLATILE) && !pm.facts.iter().any(|m| m.loc == l) && pm.facts.len() < 8 {
                        pm.facts.push(MemFact { loc: l, val: f.first_result(i), readonly: false });
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: f.value_type(value).bytes() as u64 };
                    pm.facts.retain(|m| !may_alias_at(alias, block, i, &m.loc, &l));
                    if pm.writes.len() == 8 {
                        pm.opaque = true;
                    } else {
                        pm.writes.push((l, i));
                    }
                    if !flags.contains(MemFlags::VOLATILE) && base != Base::Unknown && !is_deferred_wide_slot(f, base) && pm.facts.len() < 8 {
                        pm.facts.push(MemFact { loc: l, val: f.resolve(value), readonly: false });
                    }
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    let size = iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64);
                    let (base, off) = decompose(f, dst, 0);
                    let l = Loc { base, off, size };
                    pm.facts.retain(|m| !may_alias_at(alias, block, i, &m.loc, &l));
                    if pm.writes.len() == 8 {
                        pm.opaque = true;
                    } else {
                        pm.writes.push((l, i));
                    }
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } if pm.calls.len() < 2 => {
                    pm.facts.retain(|m| !alias.call_may_write(f, cx, i, &m.loc));
                    pm.calls.push(i);
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } => {}
                ref d if d.is_pure() => {}
                _ => {
                    pm.facts.clear();
                    pm.opaque = true;
                }
            }
        }
        pm
    }

    /// The value of `m.loc` at the end of the block, given that `m` holds
    /// at the end of the merge's dominator.
    fn value(&self, f: &Function, cx: &PassCtx, alias: &AliasInfo, m: &MemFact) -> Option<Value> {
        if self.clean {
            return Some(m.val);
        }
        let kept = self.below_dom
            && !self.opaque
            && !self.writes.iter().any(|&(w, wi)| may_alias_at(alias, self.block, wi, &w, &m.loc))
            && !self.calls.iter().any(|&c| alias.call_may_write(f, cx, c, &m.loc));
        if kept {
            return Some(m.val);
        }
        let fa = self.facts.iter().find(|fa| fa.loc == m.loc)?;
        (f.value_type(fa.val) == f.value_type(m.val)).then_some(fa.val)
    }
}

/// Merges dominating memory facts across a writing join `b`: keeps invariant facts, matches
/// existing block params, or inserts a PRE block param (reloading only on non-critical preds).
#[allow(clippy::too_many_arguments)]
fn merge_loads(
    f: &mut Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    d: Block,
    pmem: &[MemFact],
    mem: &mut Vec<MemFact>,
    clobbers: &mut Clobbers,
    clean: &mut [u8],
) -> bool {
    const MAX_NEW: usize = 4;
    let preds = cfg.preds(b);
    if preds.len() < 2 || preds.len() > 6 || !pmem.iter().any(|m| !m.readonly) {
        return false;
    }
    let mut pms: SmallVec<[PredMem; 4]> = SmallVec::new();
    for &p in preds {
        if pms.iter().any(|x| x.block == p) {
            continue;
        }
        if !dt.is_reachable(p) {
            return false;
        }
        let Some(t) = f.terminator(p) else { return false };
        if !(0..num_edges(f, t)).any(|e| edge(f, t, e).block == b) {
            continue;
        }
        let mut q = p;
        let mut ok = true;
        let mut steps = 0;
        while q != d {
            steps += 1;
            if steps > 64 || clobbers.get(f, cx, q) || !region_clean(cfg, dt, q, &mut |x| clobbers.get(f, cx, x), clean, 0) {
                ok = false;
                break;
            }
            match dt.idom(q) {
                Some(i) => q = i,
                None => return false,
            }
        }
        if ok {
            pms.push(PredMem { block: p, clean: true, below_dom: false, opaque: false, facts: SmallVec::new(), writes: SmallVec::new(), calls: SmallVec::new() });
        } else {
            pms.push(PredMem::scan(f, cx, alias, p, cfg.preds(p) == [d]));
        }
    }
    if pms.len() < 2 {
        return false;
    }
    // Edges into `b`: (index in `pms`, terminator, edge).
    let mut edges: SmallVec<[(usize, Inst, usize); 6]> = SmallVec::new();
    // New params need edges that can take an argument, and no back edge
    // (the value would be carried around the loop for a load per turn).
    let mut can_add = true;
    for (k, pm) in pms.iter().enumerate() {
        let t = f.terminator(pm.block).unwrap();
        can_add &= matches!(*f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. });
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                edges.push((k, t, e));
            }
        }
    }
    // What the start of `b` loads before anything that may write it or may
    // not return (found when first asked).
    let mut wanted: Option<SmallVec<[(Loc, MemFlags); 4]>> = None;
    let find_wanted = |f: &Function| {
        let mut w: SmallVec<[(Loc, MemFlags); 4]> = SmallVec::new();
        let mut stores: SmallVec<[(Loc, Inst); 4]> = SmallVec::new();
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if !flags.contains(MemFlags::VOLATILE)
                        && matches!(base, Base::Val(_) | Base::Slot(_))
                        && !is_deferred_wide_slot(f, base)
                        && i32::try_from(off).is_ok()
                        && !stores.iter().any(|&(s, si)| may_alias_at(alias, b, si, &s, &l))
                        && !w.iter().any(|x| x.0 == l)
                    {
                        if w.len() == 4 {
                            break;
                        }
                        w.push((l, flags));
                    }
                }
                InstData::Store { value, addr, offset, .. } => {
                    if stores.len() == 4 {
                        break;
                    }
                    stores.push((loc(f, addr, offset as i64, f.value_type(value).bytes() as u64), i));
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    if stores.len() == 4 {
                        break;
                    }
                    stores.push((loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64)), i));
                }
                ref d if d.is_pure() => {}
                _ => break,
            }
        }
        w
    };
    let mut changed = false;
    let mut added = 0;
    let mut vals: SmallVec<[Option<Value>; 4]> = SmallVec::new();
    for m in pmem {
        if m.readonly || mem.iter().any(|k| k.loc == m.loc) {
            continue;
        }
        vals.clear();
        vals.extend(pms.iter().map(|pm| pm.value(f, cx, alias, m).map(|v| f.resolve(v))));
        let known = vals.iter().filter(|v| v.is_some()).count();
        if known == 0 {
            continue;
        }
        if known == vals.len() {
            let v0 = vals[0].unwrap();
            if vals.iter().all(|v| *v == Some(v0)) {
                push_fact(mem, MemFact { loc: m.loc, val: v0, readonly: false });
                continue;
            }
            let ty = f.value_type(m.val);
            let param = f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
                (f.value_type(pv) == ty
                    && edges.iter().all(|&(pi, t, e)| f.list(edge(f, t, e).args).get(k).is_some_and(|&a| Some(f.resolve(a)) == vals[pi])))
                .then_some(pv)
            });
            if let Some(pv) = param {
                push_fact(mem, MemFact { loc: m.loc, val: pv, readonly: false });
                continue;
            }
        }
        if !can_add || added == MAX_NEW {
            continue;
        }
        // A predecessor without a value gets a reload.
        if pms.iter().zip(&vals).any(|(pm, v)| v.is_none() && (dt.dominates(b, pm.block) || !matches!(f.inst(f.terminator(pm.block).unwrap()), InstData::Jump { .. }))) {
            continue;
        }
        let w = wanted.get_or_insert_with(|| find_wanted(f));
        let Some(&(_, flags)) = w.iter().find(|x| x.0 == m.loc) else { continue };
        let ty = f.value_type(m.val);
        if ty.bytes() as u64 != m.loc.size {
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (k, pm) in pms.iter().enumerate() {
            if vals[k].is_some() {
                continue;
            }
            let p = pm.block;
            let addr = match m.loc.base {
                Base::Val(v) => v,
                Base::Slot(slot) => {
                    let ptr_ty = f.ptr_ty();
                    let (i, v) = make1(f, InstData::StackAddr { slot, offset: 0 }, ptr_ty);
                    let insts = &mut f.blocks[p.index()].insts;
                    insts.insert(insts.len() - 1, i);
                    v
                }
                _ => unreachable!(),
            };
            let (li, lv) = make1(f, InstData::Load { ty, flags, addr, offset: m.loc.off as i32 }, ty);
            let insts = &mut f.blocks[p.index()].insts;
            insts.insert(insts.len() - 1, li);
            vals[k] = Some(lv);
        }
        for &(pi, t, e) in &edges {
            append_edge_args(f, t, e, &[vals[pi].unwrap()]);
        }
        push_fact(mem, MemFact { loc: m.loc, val: pv, readonly: false });
        added += 1;
        changed = true;
    }
    changed
}

/// Look through the latch's final store for a local counter increment. The
/// store initializes the next iteration even if a slow path calls out.
fn latch_counter(f: &Function, latch: Block) -> Option<(Loc, MemFlags, Type)> {
    let store = f.block_insts(latch).iter().rev().find(|&&i| !f.inst(i).is_terminator() && !f.inst(i).is_pure())?;
    let InstData::Store { flags, value, addr, offset } = *f.inst(*store) else { return None };
    let ty = f.value_type(value);
    let l = loc(f, addr, offset as i64, ty.bytes() as u64);
    if flags.contains(MemFlags::VOLATILE) || !matches!(l.base, Base::Slot(_)) { return None }
    let &InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = f.value_inst_data(value)? else { return None };
    let old = if f.iconst_value(y) == Some(1) { x } else if f.iconst_value(x) == Some(1) { y } else { return None };
    let &InstData::Load { ty: t, addr, offset, flags } = f.value_inst_data(old)? else { return None };
    (t == ty && !flags.contains(MemFlags::VOLATILE) && loc(f, addr, offset as i64, ty.bytes() as u64) == l).then_some((l, flags, ty))
}

/// Loop-header load PRE: carries a location known on every latch in a header param,
/// reloading on non-critical entry predecessors.
fn header_loads(f: &mut Function, cx: &PassCtx, alias: &AliasInfo, cfg: &forge_ir::analysis::Cfg, dt: &DomTree, b: Block, mem: &mut Vec<MemFact>) -> bool {
    let preds = cfg.preds(b);
    if preds.len() < 2 || preds.len() > 4 || preds.iter().any(|&p| !dt.is_reachable(p)) || !preds.iter().any(|&p| dt.dominates(b, p)) {
        return false;
    }
    // What the start of `b` loads before anything that may write memory
    // or may not return, through an address made outside of `b`.
    let mut wanted: SmallVec<[(Loc, MemFlags, Type); 2]> = SmallVec::new();
    for &i in f.block_insts(b) {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                let (base, off) = decompose(f, addr, offset as i64);
                let Base::Val(v) = base else { continue };
                let outside = match f.value_def(v) {
                    ValueDef::Param(pb, _) => pb != b,
                    ValueDef::Result(di, _) => !f.block_insts(b).contains(&di),
                    _ => false,
                };
                let l = Loc { base, off, size: ty.bytes() as u64 };
                if !outside
                    || flags.contains(MemFlags::VOLATILE)
                    || i32::try_from(off).is_err()
                    || mem.iter().any(|k| k.loc == l)
                    || wanted.iter().any(|w| w.0 == l)
                {
                    continue;
                }
                if wanted.len() == 2 {
                    break;
                }
                wanted.push((l, flags, ty));
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    // A guarded push loads its length in the loop body and stores len + 1
    // in the latch. When both incoming edges initialize that field, carry
    // the two values to the header without speculating a load on entry.
    let counter = if let [p, q] = *preds
        && let Some(latch) = [p, q].into_iter().find(|&x| dt.dominates(b, x))
        && [p, q].iter().all(|&x| f.terminator(x).is_some_and(|t| matches!(f.inst(t), InstData::Jump { .. })))
    {
        latch_counter(f, latch)
    } else { None };
    if let Some((l, flags, ty)) = counter
        && !mem.iter().any(|m| m.loc == l)
    {
        wanted.push((l, flags, ty));
    }
    if wanted.is_empty() {
        return false;
    }
    // (facts at the end of the predecessor, it is a latch, it only jumps).
    let mut pms: SmallVec<[(PredMem, bool, bool); 4]> = SmallVec::new();
    let mut edges: SmallVec<[(usize, Inst, usize); 6]> = SmallVec::new();
    for &p in preds {
        if pms.iter().any(|x| x.0.block == p) {
            continue;
        }
        let Some(t) = f.terminator(p) else { return false };
        if !matches!(*f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return false;
        }
        let before = edges.len();
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                edges.push((pms.len(), t, e));
            }
        }
        if edges.len() == before {
            continue;
        }
        pms.push((PredMem::scan(f, cx, alias, p, false), dt.dominates(b, p), matches!(*f.inst(t), InstData::Jump { .. })));
    }
    if pms.len() < 2 || !pms.iter().any(|&(_, latch, _)| latch) {
        return false;
    }
    let mut changed = false;
    let mut vals: SmallVec<[Option<Value>; 4]> = SmallVec::new();
    for &(l, flags, ty) in &wanted {
        vals.clear();
        vals.extend(pms.iter().map(|(pm, ..)| pm.facts.iter().find(|fa| fa.loc == l && f.value_type(fa.val) == ty).map(|fa| f.resolve(fa.val))));
        // Every latch knows the value; the way in knows it too, or can
        // load it for `b` alone.
        if pms.iter().zip(&vals).any(|(&(_, latch, jumps), v)| v.is_none() && (latch || !jumps)) {
            continue;
        }
        if matches!(l.base, Base::Slot(_)) && vals.iter().any(Option::is_none) { continue }
        // Reuse an already carried field on later CSE rounds.
        if matches!(l.base, Base::Slot(_)) && let Some((_, &v)) = f.block_params(b).iter().enumerate().find(|(k, v)| f.value_type(**v) == ty
            && edges.iter().all(|&(pi, t, e)| f.list(edge(f, t, e).args).get(*k).is_some_and(|&a| Some(f.resolve(a)) == vals[pi]))) {
            push_fact(mem, MemFact { loc: l, val: v, readonly: false });
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (k, (pm, ..)) in pms.iter().enumerate() {
            if vals[k].is_some() {
                continue;
            }
            let Base::Val(addr) = l.base else { unreachable!() };
            let (li, lv) = make1(f, InstData::Load { ty, flags, addr, offset: l.off as i32 }, ty);
            let insts = &mut f.blocks[pm.block.index()].insts;
            insts.insert(insts.len() - 1, li);
            vals[k] = Some(lv);
        }
        for &(pi, t, e) in &edges {
            append_edge_args(f, t, e, &[vals[pi].unwrap()]);
        }
        push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
        changed = true;
    }
    changed
}

/// What the [`join_loads`] of one function share.
struct JoinCx {
    /// Instructions the searches may still look at.
    budget: usize,
    /// Block of every instruction, computed when first asked.
    inst_block: Vec<Block>,
}

impl JoinCx {
    /// The block `v` is defined in (unknown for what the pass made since).
    fn def_block(&mut self, f: &Function, v: Value) -> Option<Block> {
        match f.value_def(v) {
            ValueDef::Param(b, _) => Some(b),
            ValueDef::Result(i, _) => {
                if self.inst_block.is_empty() {
                    self.inst_block = inst_blocks(f);
                }
                self.inst_block.get(i.index()).copied().filter(|b| b.is_valid())
            }
            ValueDef::Alias(_) => None,
        }
    }
}

/// What a location holds where a [`Reaching`] search arrives.
#[derive(Copy, Clone, PartialEq, Eq, Debug)]
enum Reach {
    Val(Value),
    /// Whatever the join the search started from holds.
    Start,
    /// Whatever a join the search is inside of holds: a cycle that does
    /// not write the location.
    Cycle,
}

/// `Reach`, given that the joins from this one on (an index into
/// [`Reaching::joins`]) hold what they were found to hold. `CLOSED`: no
/// assumption.
type Reached = (Reach, usize);
const CLOSED: usize = usize::MAX;

const MAX_REACH_BLOCKS: usize = 24;
const MAX_REACH_DEPTH: u32 = 12;

/// A search, backwards from the edges into `start`, for the last store or
/// load of exactly one location on every path.
struct Reaching<'a> {
    f: &'a Function,
    cx: &'a PassCtx<'a>,
    alias: &'a AliasInfo,
    cfg: &'a forge_ir::analysis::Cfg,
    dt: &'a DomTree,
    npreds: &'a [u32],
    start: Block,
    want: Loc,
    ty: Type,
    /// Joins gone through (`None`: being looked at).
    joins: SmallVec<[(Block, Loc, Option<Reached>); 8]>,
    /// Memoizes closed block results (no open loop-header assumption) to avoid exponential diamond rewalks.
    ends: SmallVec<[(Block, Loc, Reached); 8]>,
    /// Blocks scanned (a block found in `ends` again is not).
    blocks: usize,
    shared: &'a mut JoinCx,
}

impl Reaching<'_> {
    /// The content of `l` when edge `e` of `t`, the terminator of `p`, is
    /// taken. `None`: not known on some path (the whole search fails).
    fn edge_value(&mut self, p: Block, t: Inst, e: usize, l: Loc, depth: u32) -> Option<Reached> {
        // What a call that unwinds did to memory is not known, and what
        // follows it has not run.
        if !self.dt.is_reachable(p) || (e != 0 && matches!(self.f.inst(t), InstData::Invoke { .. })) {
            return None;
        }
        // An address that is a parameter of the target is the argument.
        let mut l = l;
        let bc = edge(self.f, t, e);
        if let Base::Val(v) = l.base
            && let ValueDef::Param(b, k) = self.f.value_def(v)
            && b == bc.block
        {
            l = loc(self.f, *self.f.list(bc.args).get(k as usize)?, l.off, l.size);
            if l.base == Base::Unknown {
                return None;
            }
        }
        self.block_end(p, l, depth)
    }

    fn block_end(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        if let Some(&(.., r)) = self.ends.iter().find(|e| e.0 == b && e.1 == l) {
            return Some(r);
        }
        let r = self.block_end_scan(b, l, depth)?;
        if r.1 == CLOSED {
            self.ends.push((b, l, r));
        }
        Some(r)
    }

    fn block_end_scan(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        self.blocks += 1;
        if self.blocks > MAX_REACH_BLOCKS || depth > MAX_REACH_DEPTH {
            return None;
        }
        let f = self.f;
        let base_inst = match l.base {
            Base::Val(v) => f.value_inst(v),
            _ => None,
        };
        for &i in f.block_insts(b).iter().rev() {
            self.shared.budget = self.shared.budget.checked_sub(1)?;
            // Above its definition, the address is the one of an earlier
            // round of a loop.
            if Some(i) == base_inst {
                return None;
            }
            match *f.inst(i) {
                InstData::Load { ty, flags, addr, offset } => {
                    if ty == self.ty && !flags.contains(MemFlags::VOLATILE) && loc(f, addr, i64::from(offset), l.size) == l {
                        return Some((Reach::Val(f.resolve(f.first_result(i))), CLOSED));
                    }
                }
                InstData::Store { flags, value, addr, offset } => {
                    let w = loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()));
                    if w == l && f.value_type(value) == self.ty && !flags.contains(MemFlags::VOLATILE) {
                        return Some((Reach::Val(f.resolve(value)), CLOSED));
                    }
                    if may_alias_at(self.alias, b, i, &w, &l) {
                        return None;
                    }
                }
                InstData::MemOp { args: [dst, _, len], .. } => {
                    let w = loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64));
                    if may_alias_at(self.alias, b, i, &w, &l) {
                        return None;
                    }
                }
                InstData::Call { .. } | InstData::CallIndirect { .. } => {
                    if self.alias.call_may_write(f, self.cx, i, &l) {
                        return None;
                    }
                }
                InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {}
                ref d if d.is_pure() => {}
                _ => return None,
            }
        }
        let r = self.block_start(b, l, depth)?;
        // Above its definition, so is a value.
        match r.0 {
            Reach::Val(v) if f.value_inst(v).is_some_and(|i| f.block_insts(b).contains(&i)) => None,
            _ => Some(r),
        }
    }

    fn block_start(&mut self, b: Block, l: Loc, depth: u32) -> Option<Reached> {
        if b == self.start {
            return (l == self.want).then_some((Reach::Start, CLOSED));
        }
        let f = self.f;
        let preds = self.cfg.preds(b);
        let ne = self.npreds[b.index()];
        if ne == 0 || ne > 8 || preds.is_empty() || preds.len() > 6 || Some(b) == f.entry_block() {
            return None;
        }
        // Common linear predecessor chain: single incoming edge, no join
        // tracking or edge-list allocation needed.
        if ne == 1 {
            let p = preds[0];
            let t = f.terminator(p)?;
            let e = match *f.inst(t) {
                InstData::Jump { dest } if dest.block == b => 0,
                InstData::Brif { then_dest, else_dest, .. } => {
                    if then_dest.block == b {
                        0
                    } else if else_dest.block == b {
                        1
                    } else {
                        return None;
                    }
                }
                InstData::Invoke { normal, unwind, .. } => {
                    if normal.block == b {
                        0
                    } else if unwind.block == b {
                        1
                    } else {
                        return None;
                    }
                }
                InstData::Switch { table, .. } => {
                    let sw = &f.switches[table.index()];
                    if let Some(idx) = sw.cases.iter().position(|&(_, bc)| bc.block == b) {
                        idx
                    } else if sw.default.block == b {
                        sw.cases.len()
                    } else {
                        return None;
                    }
                }
                _ => return None,
            };
            let r = self.edge_value(p, t, e, l, depth + 1)?;
            if matches!(r.0, Reach::Val(v) if matches!(f.value_def(v), ValueDef::Param(pb, _) if pb == b)) {
                return None;
            }
            return Some(r);
        }
        if let Some(j) = self.joins.iter().position(|j| j.0 == b) {
            // (With another address: one is enough.)
            return (self.joins[j].1 == l).then(|| self.joins[j].2.unwrap_or((Reach::Cycle, j)));
        }
        let edges = incoming_edges(f, preds, b)?;
        let j = self.joins.len();
        if edges.len() > 1 {
            self.joins.push((b, l, None));
        }
        let mut vals: SmallVec<[Reached; 6]> = SmallVec::new();
        for &(p, t, e) in &edges {
            vals.push(self.edge_value(p, t, e, l, depth + 1)?);
        }
        let open = vals.iter().map(|r| r.1).min()?;
        let mut known = vals.iter().map(|r| r.0).filter(|&r| r != Reach::Cycle);
        let r = match known.next() {
            None => Reach::Cycle,
            Some(first) if known.all(|r| r == first) => {
                // A parameter of `b` before `b`: of an earlier round.
                if matches!(first, Reach::Val(v) if matches!(f.value_def(v), ValueDef::Param(pb, _) if pb == b)) {
                    return None;
                }
                first
            }
            // A parameter that is fed those very values, when none of them
            // was found assuming what a join around holds.
            Some(_) if open == CLOSED => Reach::Val(f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
                (f.value_type(pv) == self.ty
                    && edges.iter().zip(&vals).all(|(&(_, t, e), r)| {
                        f.list(edge(f, t, e).args).get(k).is_some_and(|&a| r.0 == Reach::Val(f.resolve(a)))
                    }))
                .then_some(pv)
            })?),
            Some(_) => return None,
        };
        // What was assumed of this join is what was found.
        let r = (r, if open >= j { CLOSED } else { open });
        if edges.len() > 1 {
            if r == (Reach::Cycle, CLOSED) {
                return None;
            }
            self.joins[j].2 = Some(r);
        }
        Some(r)
    }
}

type JoinEdges = SmallVec<[(Block, Inst, usize); 6]>;

/// The edges into `b` from its predecessors, if there are at most 8.
fn incoming_edges(f: &Function, preds: &[Block], b: Block) -> Option<JoinEdges> {
    let mut edges = JoinEdges::new();
    for (n, &p) in preds.iter().enumerate() {
        if preds[..n].contains(&p) {
            continue;
        }
        let t = f.terminator(p)?;
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == b {
                if edges.len() == 8 {
                    return None;
                }
                edges.push((p, t, e));
            }
        }
    }
    Some(edges)
}

/// Join-block load forwarding: walks backward along every predecessor path (translating
/// join-param addresses) and eliminates the load only when every path supplies a value.
#[allow(clippy::too_many_arguments)]
fn join_loads(
    f: &mut Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    npreds: &[u32],
    b: Block,
    mem: &mut Vec<MemFact>,
    shared: &mut JoinCx,
) -> bool {
    /// New parameters (and so live ranges) of one join.
    const MAX_NEW: usize = 3;
    const MAX_WANTED: usize = 4;
    const MAX_PREFIX: usize = 48;
    let ne = npreds[b.index()];
    if !(2..=8).contains(&ne) || shared.budget == 0 || Some(b) == f.entry_block() {
        return false;
    }
    let preds = cfg.preds(b);
    if preds.len() > 6 {
        return false;
    }
    // What `b` loads before anything that may write it: a fact at the
    // start of `b` reaches those loads.
    let mut wanted: SmallVec<[(Loc, Type); MAX_WANTED]> = SmallVec::new();
    let mut stores: SmallVec<[(Loc, Inst); 4]> = SmallVec::new();
    let block_insts = f.block_insts(b);
    for (idx, &i) in block_insts.iter().take(MAX_PREFIX).enumerate() {
        match *f.inst(i) {
            InstData::Load { ty, flags, addr, offset } => {
                if flags.contains(MemFlags::VOLATILE) || flags.contains(MemFlags::READONLY) {
                    continue;
                }
                let l = loc(f, addr, i64::from(offset), u64::from(ty.bytes()));
                // The address exists on entry (any definition inside `b` must precede `i`).
                let on_entry = match l.base {
                    Base::Val(v) => !f.value_inst(v).is_some_and(|d| block_insts[..idx].contains(&d)),
                    Base::Slot(s) => !(crate::util::defer_wide_slots() && f.slots[s.index()].size >= 32),
                    _ => false,
                };
                if on_entry
                    && !stores.iter().any(|&(s, si)| may_alias_at(alias, b, si, &s, &l))
                    && !mem.iter().any(|m| m.loc == l)
                    && !wanted.iter().any(|w| w.0 == l)
                {
                    wanted.push((l, ty));
                    if wanted.len() == MAX_WANTED {
                        break;
                    }
                }
            }
            InstData::Store { value, addr, offset, .. } if stores.len() < 4 => {
                stores.push((loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes())), i));
            }
            ref d if d.is_pure() => {}
            _ => break,
        }
    }
    if wanted.is_empty() {
        return false;
    }
    let Some(edges) = incoming_edges(f, preds, b) else { return false };
    if edges.len() < 2 {
        return false;
    }
    let can_add = edges.iter().all(|&(_, t, _)| matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }));
    let mut added = 0;
    for (l, ty) in wanted {
        let mut search = Reaching { f, cx, alias, cfg, dt, npreds, start: b, want: l, ty, joins: SmallVec::new(), ends: SmallVec::new(), blocks: 0, shared };
        let mut vals: SmallVec<[Reach; 6]> = SmallVec::with_capacity(edges.len());
        let mut all_ok = true;
        for &(p, t, e) in &edges {
            if let Some(r) = search.edge_value(p, t, e, l, 0) {
                vals.push(r.0);
            } else {
                all_ok = false;
                break;
            }
        }
        if !all_ok {
            continue;
        }
        let value = |r: &Reach| if let Reach::Val(v) = *r { Some(v) } else { None };
        if vals.contains(&Reach::Cycle) {
            continue;
        }
        let Some(v0) = vals.iter().find_map(value) else { continue };
        if vals.iter().all(|r| value(r).is_none_or(|v| v == v0)) {
            // One value on every way in, from outside of `b`.
            if shared.def_block(f, v0).is_some_and(|d| d != b && dt.dominates(d, b)) {
                push_fact(mem, MemFact { loc: l, val: v0, readonly: false });
            }
            continue;
        }
        // A parameter that carries those values.
        let param = f.block_params(b).iter().enumerate().find_map(|(k, &pv)| {
            (f.value_type(pv) == ty
                && edges.iter().zip(&vals).all(|(&(_, t, e), r)| {
                    f.list(edge(f, t, e).args).get(k).is_some_and(|&a| f.resolve(a) == value(r).unwrap_or(pv))
                }))
            .then_some(pv)
        });
        if let Some(pv) = param {
            push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
            continue;
        }
        let available = edges.iter().zip(&vals).all(|(&(p, ..), r)| {
            value(r).is_none_or(|v| shared.def_block(f, v).is_some_and(|d| dt.dominates(d, p)))
        });
        if !can_add || added == MAX_NEW || !available {
            continue;
        }
        let pv = f.append_block_param(b, ty);
        for (&(_, t, e), r) in edges.iter().zip(&vals) {
            append_edge_args(f, t, e, &[value(r).unwrap_or(pv)]);
        }
        push_fact(mem, MemFact { loc: l, val: pv, readonly: false });
        added += 1;
    }
    added != 0
}

/// What a block may write of the stack slots.
#[derive(Default)]
struct SlotWrites {
    /// A write through an address that could not be analyzed.
    unknown: bool,
    slots: SmallVec<[StackSlot; 4]>,
}

fn slot_writes_of(f: &Function, cx: &PassCtx, alias: &AliasInfo, b: Block) -> SlotWrites {
    let mut w = SlotWrites::default();
    let derived = |w: &mut SlotWrites, v: Value| {
        let s = alias.private_slot_of(f, v);
        w.unknown |= s.is_err();
        s.ok().flatten()
    };
    for &i in f.block_insts(b) {
        match *f.inst(i) {
            InstData::Store { addr, .. }
            | InstData::MemOp { args: [addr, ..], .. }
            | InstData::AtomicStore { addr, .. }
            | InstData::AtomicRmw { addr, .. }
            | InstData::AtomicCas { addr, .. } => match decompose(f, addr, 0).0 {
                Base::Slot(s) => w.slots.push(s),
                Base::Unknown => w.unknown = true,
                Base::Val(v) => {
                    let s = derived(&mut w, v);
                    w.slots.extend(s);
                }
                _ => {}
            },
            InstData::Call { callee, args } => {
                let sum = crate::fnattr::summary_of(cx, callee);
                for (j, &a) in f.list(args).iter().enumerate() {
                    if let Some(s) = derived(&mut w, a)
                        && !sum.is_some_and(|x| x.arg_readonly(j))
                    {
                        w.slots.push(s);
                    }
                }
            }
            InstData::CallIndirect { .. } => f.for_each_arg(i, |a| {
                let s = derived(&mut w, a);
                w.slots.extend(s);
            }),
            _ => {}
        }
    }
    w
}

fn clobbers_local_at(f: &Function, alias: &AliasInfo, flags: &mut [u8], q: Block) -> bool {
    match flags[q.index()] {
        CLOBBERS_NO => false,
        CLOBBERS_YES => true,
        _ => {
            let w = f.blocks[q.index()].insts.iter().any(|&i| match *f.inst(i) {
                InstData::Store { addr, .. } | InstData::MemOp { args: [addr, ..], .. } => {
                    let (base, _) = decompose(f, addr, 0);
                    base == Base::Unknown || alias.is_local(base)
                }
                InstData::AtomicStore { .. } | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } => true,
                _ => false,
            });
            flags[q.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
            w
        }
    }
}

/// True if no block on a path from the immediate dominator of `b`
/// (exclusive) to `b` may write slot `s`, a slot that only this function's
/// accesses and the calls it is passed to can reach. Small regions only.
#[allow(clippy::too_many_arguments)]
fn slot_region_clean(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    s: StackSlot,
    writes: &mut [Option<SlotWrites>],
) -> bool {
    let Some(d) = dt.idom(b) else { return false };
    let mut seen: SmallVec<[Block; 24]> = SmallVec::new();
    let mut stack: SmallVec<[Block; 8]> = cfg.preds(b).iter().copied().collect();
    while let Some(q) = stack.pop() {
        if q == d || !dt.is_reachable(q) || seen.contains(&q) {
            continue;
        }
        if seen.len() == 24 {
            return false;
        }
        seen.push(q);
        let w = writes[q.index()].get_or_insert_with(|| slot_writes_of(f, cx, alias, q));
        if w.unknown || w.slots.contains(&s) {
            return false;
        }
        stack.extend(cfg.preds(q).iter().copied());
    }
    true
}

/// Preserves dominating heap-field facts across small join regions whose writes are all disjoint (no new loads/phis).
#[allow(clippy::too_many_arguments)]
fn preserve_region_load_facts(
    f: &Function,
    cx: &PassCtx,
    alias: &AliasInfo,
    cfg: &forge_ir::analysis::Cfg,
    dt: &DomTree,
    b: Block,
    pmem: &[MemFact],
    mem: &mut Vec<MemFact>,
    budget: &mut usize,
) {
    if *budget == 0 || !pmem.iter().any(|m| !m.readonly && matches!(m.loc.base, Base::Val(_))) {
        return;
    }
    let Some(d) = dt.idom(b) else { return };
    let mut seen: SmallVec<[Block; 24]> = SmallVec::new();
    let mut pending: SmallVec<[(Block, Block); 8]> = cfg.preds(b).iter().map(|&p| (p, b)).collect();
    let mut effects: SmallVec<[(Block, Inst, Option<Loc>); 16]> = SmallVec::new();
    while let Some((q, succ)) = pending.pop() {
        if q == d || !dt.is_reachable(q) { continue; }
        // Do not carry a fact from a previous dynamic iteration through a cycle.
        if dt.rpo_index[q.index()] >= dt.rpo_index[succ.index()] { return; }
        if seen.contains(&q) { continue; }
        if seen.len() == 24 || !dt.dominates(d, q) { return; }
        seen.push(q);
        for &i in f.block_insts(q) {
            let Some(left) = budget.checked_sub(1) else { return };
            *budget = left;
            let w = match *f.inst(i) {
                InstData::Load { flags, .. } | InstData::Store { flags, .. } if flags.contains(MemFlags::VOLATILE) => return,
                InstData::Store { addr, value, offset, .. } => Some(loc(f, addr, i64::from(offset), u64::from(f.value_type(value).bytes()))),
                InstData::MemOp { args: [dst, _, len], .. } => Some(loc(f, dst, 0, iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64))),
                InstData::Call { .. } | InstData::CallIndirect { .. } => None,
                InstData::Invoke { .. } | InstData::AtomicLoad { .. } | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. } | InstData::AtomicCas { .. } | InstData::Fence { .. }
                | InstData::Lifetime { .. } => return,
                ref i if !crate::fnattr::inst_clobbers(cx, i) => continue,
                _ => return,
            };
            if effects.len() == 16 { return; }
            effects.push((q, i, w));
        }
        pending.extend(cfg.preds(q).iter().map(|&p| (p, q)));
    }
    let mut added = 0;
    for m in pmem.iter().rev() {
        if added == 8 || mem.len() == MAX_MEM_FACTS { break; }
        if m.readonly || !matches!(m.loc.base, Base::Val(_)) || mem.iter().any(|k| k.loc == m.loc) { continue; }
        if effects.iter().all(|&(q, i, w)| match w {
            Some(w) => !may_alias_at(alias, q, i, &w, &m.loc),
            None => !alias.call_may_write(f, cx, i, &m.loc),
        }) {
            push_fact(mem, *m);
            added += 1;
        }
    }
}

const CLOBBERS_UNKNOWN: u8 = 0;
const CLOBBERS_NO: u8 = 1;
const CLOBBERS_YES: u8 = 2;

/// Lazy per-block write/sync cache (valid throughout CSE since CSE adds no writes or syncs).
struct Clobbers {
    flags: Vec<u8>,
}

impl Clobbers {
    #[inline]
    fn get(&mut self, f: &Function, cx: &PassCtx, b: Block) -> bool {
        match self.flags[b.index()] {
            CLOBBERS_NO => false,
            CLOBBERS_YES => true,
            _ => {
                let w = f.blocks[b.index()].insts.iter().any(|&i| {
                    let d = f.inst(i);
                    crate::fnattr::inst_clobbers(cx, d) || matches!(d, InstData::AtomicLoad { .. })
                });
                self.flags[b.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
                w
            }
        }
    }
}

const CLEAN_UNKNOWN: u8 = 0;
const CLEAN_YES: u8 = 1;
const CLEAN_NO: u8 = 2;
const CLEAN_BUSY: u8 = 3;

/// Memoized check that no block on any path in `(idom(b), b]` (including loops through `b`) writes memory.
fn region_clean(cfg: &forge_ir::analysis::Cfg, dt: &DomTree, b: Block, clobbers: &mut impl FnMut(Block) -> bool, memo: &mut [u8], depth: u32) -> bool {
    match memo[b.index()] {
        CLEAN_YES => return true,
        CLEAN_NO => return false,
        // A cycle that is not a loop through `b` (irreducible): give up.
        CLEAN_BUSY => return false,
        _ => {}
    }
    let Some(d) = dt.idom(b) else { return false };
    if depth > 48 {
        return false;
    }
    memo[b.index()] = CLEAN_BUSY;
    let mut ok = true;
    let mut steps = 0;
    'preds: for &p in cfg.preds(b) {
        if !dt.is_reachable(p) {
            continue;
        }
        let mut q = p;
        while q != d {
            steps += 1;
            // `q == b`: a loop through `b`; its region is the one being checked.
            if steps > 256 || clobbers(q) || (q != b && !region_clean(cfg, dt, q, clobbers, memo, depth + 1)) {
                ok = false;
                break 'preds;
            }
            match dt.idom(q) {
                Some(i) => q = i,
                None => {
                    ok = false;
                    break 'preds;
                }
            }
        }
    }
    memo[b.index()] = if ok { CLEAN_YES } else { CLEAN_NO };
    ok
}

#[derive(Copy, Clone)]
struct MathCallFact {
    callee: FuncId,
    args: [Value; 3],
    nargs: u8,
    val: Value,
}

fn math_clobbers_at(f: &Function, cx: &PassCtx, flags: &mut [u8], q: Block) -> bool {
    match flags[q.index()] {
        CLOBBERS_NO => false,
        CLOBBERS_YES => true,
        _ => {
            let w = f.blocks[q.index()].insts.iter().any(|&i| match *f.inst(i) {
                InstData::Call { callee, .. } => {
                    !is_pure_math_libcall(cx.decls, callee) && !is_pure_backend_intrinsic(cx.decls.func(callee))
                }
                InstData::CallIndirect { .. }
                | InstData::AtomicLoad { .. }
                | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. } => true,
                _ => false,
            });
            flags[q.index()] = if w { CLOBBERS_YES } else { CLOBBERS_NO };
            w
        }
    }
}

/// Returns whether the block changed; updates `alias_bloom` on any replacement.
#[allow(clippy::too_many_arguments)]
fn process_block(
    f: &mut Function,
    cx: &PassCtx,
    b: Block,
    st: &mut State,
    alias: Option<&AliasInfo>,
    mem: &mut Vec<MemFact>,
    has_math_calls: bool,
    math: &mut Vec<MathCallFact>,
    out: &mut Vec<Inst>,
    alias_bloom: &mut u64,
    has_const_alias: &mut bool,
    is_leaf: bool,
) -> bool {
    let mut changed = false;
    let mut insts = std::mem::take(&mut f.blocks[b.index()].insts);
    // Lazily populate `out` only when an instruction is removed or inserted;
    // unchanged blocks avoid pushing every instruction and copying `out` back.
    let mut dirty_out = false;
    macro_rules! ensure_out {
        ($idx:expr) => {
            if !dirty_out {
                dirty_out = true;
                out.clear();
                out.reserve(insts.len());
                out.extend_from_slice(&insts[..$idx]);
            }
        };
    }
    for (idx, &inst) in insts.iter().enumerate() {
        let mut d = *f.inst(inst);
        // Zero-operand packed pure instructions need neither operand resolution,
        // select substitution, constant folding, fact queries, nor normalization.
        let fast_pk = match d {
            InstData::Iconst { ty, imm } => Some((1u64 | ((ty as u64) << 8), imm as u64)),
            InstData::Fconst { ty, bits } => Some((2u64 | ((ty as u64) << 8), bits)),
            InstData::StackAddr { slot, offset } => Some((9u64 | ((slot.0 as u64) << 32), offset as u32 as u64)),
            InstData::SymbolAddr { sym, offset } => {
                let s = match sym {
                    Symbol::Func(id) => (id.0 as u64) << 1,
                    Symbol::Data(id) => (id.0 as u64) << 1 | 1,
                };
                Some((10u64 | (s << 8), offset as u32 as u64))
            }
            _ => None,
        };
        if let Some(pk) = fast_pk {
            let dt = st.dt;
            let insert_pure = !(is_leaf && idx + 2 >= insts.len());
            let hit = if insert_pure {
                match st.pure.entry(pk) {
                    Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                    Entry::Occupied(mut e) => {
                        e.insert((inst, b));
                        None
                    }
                    Entry::Vacant(e) => {
                        e.insert((inst, b));
                        None
                    }
                }
            } else {
                st.pure
                    .get(&pk)
                    .filter(|&&(_, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                    .map(|&(prev, _)| prev)
            };
            if let Some(prev) = hit {
                ensure_out!(idx);
                let (r, pr) = (f.first_result(inst), f.first_result(prev));
                f.replace_uses(r, pr);
                *alias_bloom |= 1u64 << (r.0 & 63);
                changed = true;
                continue;
            }
            if dirty_out {
                out.push(inst);
            }
            continue;
        }
        if *alias_bloom != 0 {
            resolve_args_bloom(f, inst, *alias_bloom);
            d = *f.inst(inst);
        }
        // Replace `select` operands whose condition is known from a dominating branch.
        if st.select_conditions & st.fact_conditions != 0
            && !matches!(
                d,
                InstData::Iconst { .. }
                    | InstData::Fconst { .. }
                    | InstData::Vconst { .. }
                    | InstData::StackAddr { .. }
                    | InstData::SymbolAddr { .. }
                    | InstData::TlsAddr { .. }
                    | InstData::Trap { .. }
                    | InstData::LandingPad
                    | InstData::Fence { .. }
                    | InstData::VariadicStart
            )
        {
            let mut subst: SmallVec<[(Value, Value); 2]> = SmallVec::new();
            let sb = st.select_vals_bloom;
            f.for_each_arg(inst, |v| {
                let v = f.resolve(v);
                if sb & (1u64 << (v.0 & 63)) != 0
                    && let Some(&InstData::Select { cond, args }) = f.value_inst_data(v)
                    && let Some(t) = st.fact(f.resolve(cond), b)
                    && !subst.iter().any(|&(o, _)| o == v)
                {
                    subst.push((v, if t { args[0] } else { args[1] }));
                }
            });
            if !subst.is_empty() {
                if *alias_bloom != 0 {
                    resolve_args_bloom(f, inst, *alias_bloom);
                }
                f.map_args(inst, |v| subst.iter().find(|&&(o, _)| o == v).map_or(v, |&(_, n)| n));
                if !*has_const_alias && subst.iter().any(|&(_, n)| const_of(f, n).is_some()) {
                    *has_const_alias = true;
                }
                d = *f.inst(inst);
                changed = true;
            }
        }
        if d.is_pure() {
            // An operation on what the facts made constants is its value
            // (`!locked` under the branch that knows `locked`): no later
            // pass of the late pipeline would fold it.
            if *has_const_alias {
                let folded = match d {
                    InstData::Unary { op, ty, arg } if ty.is_int() => const_of(f, arg).and_then(|(at, x)| Some((ty, crate::fold::unary(op, at, ty, x)?))),
                    InstData::Binary { op, args: [x, y] } if f.value_type(x).is_int() => match (const_of(f, x), const_of(f, y)) {
                        (Some((ty, a)), Some((_, c))) => crate::fold::binary(op, ty, a, c).map(|v| (ty, v)),
                        _ => None,
                    },
                    InstData::Icmp { cc, args: [x, y] } => match (const_of(f, x), const_of(f, y)) {
                        (Some((ty, a)), Some((_, c))) if ty.is_int() => Some((Type::I8, crate::fold::icmp(cc, ty, a, c) as u128)),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((ty, bits)) = folded
                    && f.value_type(f.first_result(inst)) == ty
                    && let Some((ci, cv)) = make_const(f, ty, bits)
                {
                    ensure_out!(idx);
                    out.push(ci);
                    let r = f.first_result(inst);
                    f.replace_uses(r, cv);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    *has_const_alias = true;
                    changed = true;
                    continue;
                }
            }
            // Signed two-sided range check `(x >=s 0) && (x <s/<=s/<u/<=u n)` (or `||` dual)
            // when dominating facts or `umax` prove `n <= signed_max(bound_ty)`: fold to a
            // single unsigned comparison `x ult n` (or `ule`/`uge`/`ugt`).
            if let InstData::Binary { op: op @ (BinaryOp::Band | BinaryOp::Bor), args: [a, b_arg] } = d
                && let (Some(&InstData::Icmp { cc: cc1, args: a1 }), Some(&InstData::Icmp { cc: cc2, args: a2 })) =
                    (f.value_inst_data(a), f.value_inst_data(b_arg))
                && let Some(m) =
                    crate::instcombine::match_nonneg_upper_check(f, cc1, a1, cc2, a2, op == BinaryOp::Bor)
                && st.fits_signed_max(f, m.n, m.bound_ty, b)
            {
                if st.has_facts()
                    && let Some(t) = st.query_cmp(f, m.combined, m.x, m.n, b)
                {
                    ensure_out!(idx);
                    let (ci, cv) = make_const(f, Type::I8, t as u128).unwrap();
                    out.push(ci);
                    let r = f.first_result(inst);
                    f.replace_uses(r, cv);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    *has_const_alias = true;
                    changed = true;
                    continue;
                }
                d = InstData::Icmp { cc: m.combined, args: [m.x, m.n] };
                *f.inst_mut(inst) = d;
                changed = true;
            }
            // `nonnull(arg)` yields a nonzero result; do NOT mark `arg` nonzero (may be speculatively hoisted).
            if let InstData::Unary { op: UnaryOp::NonNull, .. } = d {
                let r = f.first_result(inst);
                st.set_fact(r, true, b);
                st.add_const_rel(IntCC::Ne, r, 0, b);
            }
            // Conditions implied by dominating branches.
            let known = match d {
                InstData::Icmp { cc, args: [x, y] } if st.has_facts() => st.query_cmp(f, cc, x, y, b),
                InstData::Select { cond, args } => {
                    if st.fact_conditions & condition_bit(cond) != 0
                        && let Some(t) = st.fact(cond, b)
                    {
                        ensure_out!(idx);
                        let r = f.first_result(inst);
                        let chosen = if t { args[0] } else { args[1] };
                        f.replace_uses(r, chosen);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, chosen).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                    let r = f.first_result(inst);
                    if f.value_type(r).is_int() {
                        let nz = |v: Value| {
                            known_nonzero(f, cx.decls, v) || st.query_constant(f, IntCC::Ne, v, 0, b) == Some(true)
                        };
                        if nz(args[0]) && nz(args[1]) {
                            st.set_fact(r, true, b);
                            st.add_const_rel(IntCC::Ne, r, 0, b);
                        }
                    }
                    st.select_conditions |= condition_bit(f.resolve(cond));
                    st.select_vals_bloom |= 1u64 << (r.0 & 63);
                    None
                }
                _ => None,
            };
            if let Some(t) = known {
                ensure_out!(idx);
                let (ci, cv) = make_const(f, Type::I8, t as u128).unwrap();
                out.push(ci);
                let r = f.first_result(inst);
                f.replace_uses(r, cv);
                *alias_bloom |= 1u64 << (r.0 & 63);
                *has_const_alias = true;
                changed = true;
                continue;
            }
            // Overflow flags disproved by dominating bounds (`i + 1` inside `i < n`).
            if (!st.upper.is_empty() || st.has_umax)
                && let InstData::Overflow { op: op @ (OverflowOp::Uadd | OverflowOp::Sadd), args: [x, y] } = d
            {
                let flag = f.result(inst, 1);
                let k = iconst_of(f, y).map(|(t, k)| (k, sext(t, k)));
                if let Some((k, ks)) = k {
                    let signed = op == OverflowOp::Sadd;
                    if (k != 0 && (!signed || ks > 0)) && st.add_no_overflow(f, x, k, signed, b) {
                        // Rewrite to plain add + 0 flag so the zero flag is not CSE-shared into an unguarded context.
                        if !matches!(f.values[flag.index()].def, ValueDef::Alias(_)) {
                            ensure_out!(idx);
                            let (ci, cv) = make_const(f, Type::I8, 0).unwrap();
                            out.push(ci);
                            f.replace_uses(flag, cv);
                            *alias_bloom |= 1u64 << (flag.0 & 63);
                            *has_const_alias = true;
                            let sum = f.result(inst, 0);
                            let mut key = InstData::Binary { op: BinaryOp::Iadd, args: [f.resolve(x), f.resolve(y)] };
                            normalize(&mut key);
                            let pk = pack_pure_key(&key).unwrap();
                            match st.pure.get(&pk) {
                                Some(&(prev, pb)) if st.dominates(pb, b) => {
                                    let pr = f.first_result(prev);
                                    f.replace_uses(sum, pr);
                                }
                                _ => {
                                    let (ai, av) = make1(f, key, f.value_type(sum));
                                    f.replace_uses(sum, av);
                                    st.pure.insert(pk, (ai, b));
                                    out.push(ai);
                                }
                            }
                            *alias_bloom |= 1u64 << (sum.0 & 63);
                            changed = true;
                            continue;
                        }
                    }
                }
            }
            // `b - a` is not zero where `a != b` is known (`rest.len()` after
            // `i < len`): a branch on it folds.
            if st.has_facts()
                && let InstData::Binary { op: BinaryOp::Isub | BinaryOp::Bxor, args: [x, y] } = d
                && st.query_cmp(f, IntCC::Ne, x, y, b) == Some(true)
            {
                st.set_fact(f.first_result(inst), true, b);
            }
            // Forward narrow trunc/(ushr) of a live wide `mem` value to any matching live narrow fact (little-endian).
            if !mem.is_empty()
                && let InstData::Unary { op: UnaryOp::Trunc, ty, arg } = d
                && ty.is_int()
                && ty.bits() <= 64
            {
                let (wide, byte_off) = match f.value_inst_data(arg) {
                    Some(&InstData::Binary { op: BinaryOp::Ushr, args: [x, sh] })
                        if iconst_of(f, sh).is_some_and(|(_, k)| k % 8 == 0 && k / 8 < 8) =>
                    {
                        (f.resolve(x), (iconst_of(f, sh).unwrap().1 / 8) as i64)
                    }
                    _ => (arg, 0),
                };
                let nsz = ty.bytes() as u64;
                if let Some(mw) = mem.iter().rev().find(|m| {
                    m.val == wide && m.loc.size <= 8 && (byte_off as u64) + nsz <= m.loc.size
                }) {
                    let want_off = mw.loc.off.wrapping_add(byte_off);
                    let want_base = mw.loc.base;
                    if let Some(mn) = mem.iter().rev().find(|m| {
                        m.loc.base == want_base
                            && m.loc.off == want_off
                            && m.loc.size == nsz
                            && f.value_type(m.val) == ty
                    }) {
                        ensure_out!(idx);
                        let r = f.first_result(inst);
                        let v = mn.val;
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, v).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                }
            }
            let mut key = d;
            if normalize(&mut key) {
                f.insts[inst.index()] = key;
                LAST_NORMALIZED.with(|c| c.set(true));
                // Commutative operand swap can change `alias::decompose` base without reporting `changed`.
                if let InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } = key
                    && iconst_of(f, x).is_some() == iconst_of(f, y).is_some()
                {
                    crate::alias::forget_shared();
                }
            }
            // Reuse sum/diff/prod from a dominating overflow op.
            if st.overflow_keys
                && let InstData::Binary { op, args } = key
            {
                let checks: &[OverflowOp] = match op {
                    BinaryOp::Iadd => &[OverflowOp::Uadd, OverflowOp::Sadd],
                    BinaryOp::Isub => &[OverflowOp::Usub, OverflowOp::Ssub],
                    BinaryOp::Imul => &[OverflowOp::Umul, OverflowOp::Smul],
                    _ => &[],
                };
                let prev = checks
                    .iter()
                    .find_map(|&op| {
                        let pk = pack_pure_key(&InstData::Overflow { op, args }).unwrap();
                        st.pure.get(&pk).filter(|e| st.dominates(e.1, b)).map(|e| e.0)
                    });
                if let Some(prev) = prev {
                    ensure_out!(idx);
                    let r = f.first_result(inst);
                    f.replace_uses(r, f.result(prev, 0));
                    *alias_bloom |= 1u64 << (r.0 & 63);
                    changed = true;
                    continue;
                }
            }
            // One hash of the key for the lookup and the insertion.
            // In a leaf block, the last non-terminator instruction cannot be
            // matched by any subsequent instruction, so only look up without inserting.
            let dt = st.dt;
            let insert_pure = !(is_leaf && idx + 2 >= insts.len());
            let hit = if let Some(pk) = pack_pure_key(&key) {
                if insert_pure {
                    match st.pure.entry(pk) {
                        Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                        Entry::Occupied(mut e) => {
                            e.insert((inst, b));
                            None
                        }
                        Entry::Vacant(e) => {
                            e.insert((inst, b));
                            None
                        }
                    }
                } else {
                    st.pure
                        .get(&pk)
                        .filter(|&&( _, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                        .map(|&(prev, _)| prev)
                }
            } else if insert_pure {
                match st.pure_large.entry(key) {
                    Entry::Occupied(e) if e.get().1 == b || dt.is_none_or(|d| d.dominates(e.get().1, b)) => Some(e.get().0),
                    Entry::Occupied(mut e) => {
                        e.insert((inst, b));
                        None
                    }
                    Entry::Vacant(e) => {
                        e.insert((inst, b));
                        None
                    }
                }
            } else {
                st.pure_large
                    .get(&key)
                    .filter(|&&(_, pb)| pb == b || dt.is_none_or(|d| d.dominates(pb, b)))
                    .map(|&(prev, _)| prev)
            };
            if let Some(prev) = hit {
                ensure_out!(idx);
                for k in 0..f.num_results(inst) {
                    let (r, pr) = (f.result(inst, k), f.result(prev, k));
                    f.replace_uses(r, pr);
                    *alias_bloom |= 1u64 << (r.0 & 63);
                }
                changed = true;
                continue;
            }
            st.overflow_keys |= matches!(key, InstData::Overflow { .. });
            if dirty_out {
                out.push(inst);
            }
            continue;
        }
        if has_math_calls {
            match d {
                InstData::Call { callee, args } if is_pure_math_libcall(cx.decls, callee) => {
                    let is_invoke = idx + 2 == insts.len() && matches!(f.inst(insts[idx + 1]), InstData::Invoke { .. });
                    let list = f.list(args);
                    if !is_invoke && f.num_results(inst) == 1 && list.len() <= 3 {
                        let mut a = [Value::INVALID; 3];
                        for (slot, &v) in a.iter_mut().zip(list) {
                            *slot = f.resolve(v);
                        }
                        let nargs = list.len() as u8;
                        if let Some(pos) = math.iter().rposition(|m| m.callee == callee && m.nargs == nargs && m.args == a) {
                            let m = math.remove(pos);
                            math.push(m);
                            ensure_out!(idx);
                            let r = f.first_result(inst);
                            f.replace_uses(r, m.val);
                            *alias_bloom |= 1u64 << (r.0 & 63);
                            changed = true;
                            continue;
                        }
                        if math.len() == 16 {
                            math.remove(0);
                        }
                        math.push(MathCallFact { callee, args: a, nargs, val: f.first_result(inst) });
                    }
                }
                InstData::Call { callee, .. } if !is_pure_backend_intrinsic(cx.decls.func(callee)) => {
                    math.clear();
                }
                InstData::CallIndirect { .. }
                | InstData::AtomicLoad { .. }
                | InstData::AtomicStore { .. }
                | InstData::AtomicRmw { .. }
                | InstData::AtomicCas { .. }
                | InstData::Fence { .. } => {
                    math.clear();
                }
                _ => {}
            }
        }
        let Some(alias) = alias else {
            if let InstData::Brif { cond, then_dest, else_dest } = d
                && st.fact_conditions & condition_bit(cond) != 0
                && let Some(t) = st.fact(cond, b)
            {
                f.insts[inst.index()] = InstData::Jump { dest: if t { then_dest } else { else_dest } };
                crate::util::pipe_fast_mark_cfg_dirty();
                changed = true;
            }
            if dirty_out {
                out.push(inst);
            }
            continue;
        };
        match d {
            InstData::Load { ty, flags, addr, offset } if !flags.contains(MemFlags::VOLATILE) => {
                let (base, off) = decompose(f, addr, offset as i64);
                let l = Loc { base, off, size: ty.bytes() as u64 };
                if base == Base::Unknown || is_deferred_wide_slot(f, base) {
                    if dirty_out {
                        out.push(inst);
                    }
                    continue;
                }
                let mut found = None;
                let mut has_same_base = false;
                let mut has_v128_same_base = false;
                for (k, m) in mem.iter().enumerate().rev() {
                    if m.loc.base == l.base {
                        if m.loc.off == l.off && m.loc.size == l.size {
                            found = Some(k);
                            break;
                        }
                        has_same_base = true;
                        has_v128_same_base |= m.loc.size == 16;
                    }
                }
                if let Some(k) = found {
                    // Most recently used last: the oldest facts go first when
                    // the list is full, and a fact that keeps hitting (the
                    // same field read by every inlined call) must stay.
                    let m = mem.remove(k);
                    mem.push(m);
                    let v = m.val;
                    let vt = f.value_type(v);
                    let r = f.first_result(inst);
                    if vt == ty {
                        ensure_out!(idx);
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        if !*has_const_alias && const_of(f, v).is_some() {
                            *has_const_alias = true;
                        }
                        changed = true;
                        continue;
                    }
                    if vt.bits() == ty.bits() && vt.is_float() != ty.is_float() {
                        ensure_out!(idx);
                        let (bi, bv) = make1(f, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: v }, ty);
                        out.push(bi);
                        f.replace_uses(r, bv);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        changed = true;
                        continue;
                    }
                } else if has_same_base {
                    let mut tmp: SmallVec<[Inst; 8]> = SmallVec::new();
                    let fwd = forward_pieces(f, mem, &l, ty, &mut tmp).or_else(|| {
                        if ty == Type::V128 || has_v128_same_base {
                            forward_vector(f, mem, &l, ty, &mut tmp)
                        } else {
                            None
                        }
                    });
                    if let Some(v) = fwd {
                        ensure_out!(idx);
                        out.extend_from_slice(&tmp);
                        let r = f.first_result(inst);
                        f.replace_uses(r, v);
                        *alias_bloom |= 1u64 << (r.0 & 63);
                        // The assembled value is a memory fact too. Later reads
                        // reuse it instead of rebuilding the same shifts and ORs;
                        // intervening writes invalidate it like an ordinary load.
                        push_fact(mem, MemFact { loc: l, val: v, readonly: flags.contains(MemFlags::READONLY) });
                        changed = true;
                        continue;
                    }
                }
                push_fact(mem, MemFact { loc: l, val: f.first_result(inst), readonly: flags.contains(MemFlags::READONLY) });
            }
            InstData::Store { flags, value, addr, offset } => {
                if !mem.is_empty() || !flags.contains(MemFlags::VOLATILE) {
                    let ty = f.value_type(value);
                    let (base, off) = decompose(f, addr, offset as i64);
                    let l = Loc { base, off, size: ty.bytes() as u64 };
                    if !mem.is_empty() {
                        mem.retain(|m| !may_alias_at(alias, b, inst, &m.loc, &l));
                    }
                    if !flags.contains(MemFlags::VOLATILE) && base != Base::Unknown && !is_deferred_wide_slot(f, base) {
                        push_fact(mem, MemFact { loc: l, val: value, readonly: false });
                    }
                }
            }
            InstData::MemOp { args: [dst, _, len], .. } => {
                if !mem.is_empty() {
                    let size = iconst_of(f, len).map_or(u64::MAX, |(_, k)| k as u64);
                    let (base, off) = decompose(f, dst, 0);
                    let l = Loc { base, off, size };
                    mem.retain(|m| !may_alias_at(alias, b, inst, &m.loc, &l));
                }
            }
            InstData::AtomicStore { addr, .. } | InstData::AtomicRmw { addr, .. } | InstData::AtomicCas { addr, .. } => {
                if !mem.is_empty() {
                    let (base, off) = decompose(f, addr, 0);
                    let l = Loc { base, off, size: u64::MAX };
                    mem.retain(|m| (m.readonly || !alias.call_may_touch(&m.loc)) && !may_alias_at(alias, b, inst, &m.loc, &l));
                }
            }
            InstData::Call { .. } | InstData::CallIndirect { .. } => {
                if !mem.is_empty() {
                    mem.retain(|m| m.readonly || !alias.call_may_write(f, cx, inst, &m.loc));
                }
            }
            InstData::AtomicLoad { .. } | InstData::Fence { .. } => {
                if !mem.is_empty() {
                    mem.retain(|m| m.readonly || !alias.call_may_touch(&m.loc));
                }
            }
            InstData::Brif { cond, then_dest, else_dest } => {
                if st.fact_conditions & condition_bit(cond) != 0
                    && let Some(t) = st.fact(cond, b)
                {
                    f.insts[inst.index()] = InstData::Jump { dest: if t { then_dest } else { else_dest } };
                    crate::util::pipe_fast_mark_cfg_dirty();
                    changed = true;
                }
            }
            _ => {}
        }
        if dirty_out {
            out.push(inst);
        }
    }
    if dirty_out {
        insts.clear();
        insts.extend_from_slice(out);
    }
    f.blocks[b.index()].insts = insts;
    changed
}

/// Assembles an integer/float load from up to [`MAX_PIECES`] wider or adjacent live `mem` facts (little-endian).
fn forward_pieces(f: &mut Function, mem: &[MemFact], l: &Loc, ty: Type, out: &mut SmallVec<[Inst; 8]>) -> Option<Value> {
    const MAX_PIECES: usize = 3;
    let is_scalar = |t: Type| (t.is_int() && t.bits() <= 64) || matches!(t, Type::F32 | Type::F64);
    let int_ty = |t: Type| if t.is_int() { t } else { Type::int(t.bits()).unwrap() };
    if !is_scalar(ty) || mem.is_empty() {
        return None;
    }
    let load_ity = int_ty(ty);
    // (value, offset of the first wanted byte in it, position in the load)
    let mut pieces: SmallVec<[(Value, i64, i64); MAX_PIECES]> = SmallVec::new();
    let mut at = 0i64;
    while at < l.size as i64 {
        let pos = l.off.wrapping_add(at);
        if pieces.len() == MAX_PIECES {
            return None;
        }
        let m = mem.iter().rev().find(|m| {
            m.loc.base == l.base && m.loc.size <= 8 && (pos.wrapping_sub(m.loc.off) as u64) < m.loc.size && {
                let vt = f.value_type(m.val);
                is_scalar(vt) && vt.bytes() as u64 == m.loc.size
            }
        })?;
        let skip = pos.wrapping_sub(m.loc.off);
        pieces.push((m.val, skip, at));
        at += m.loc.size as i64 - skip;
    }
    let emit = |f: &mut Function, out: &mut SmallVec<[Inst; 8]>, d: InstData, ty: Type| {
        let (i, r) = make1(f, d, ty);
        out.push(i);
        r
    };
    let mut acc: Option<Value> = None;
    for (v, skip, at) in pieces {
        let orig_vt = f.value_type(v);
        let vt = int_ty(orig_vt);
        let mut x = if orig_vt.is_int() {
            v
        } else {
            emit(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty: vt, arg: v }, vt)
        };
        if skip > 0 {
            let (ci, c) = make_const(f, vt, skip as u128 * 8)?;
            out.push(ci);
            x = emit(f, out, InstData::Binary { op: BinaryOp::Ushr, args: [x, c] }, vt);
        }
        if vt.bits() > load_ity.bits() {
            x = emit(f, out, InstData::Unary { op: UnaryOp::Trunc, ty: load_ity, arg: x }, load_ity);
        } else if vt.bits() < load_ity.bits() {
            x = emit(f, out, InstData::Unary { op: UnaryOp::Uext, ty: load_ity, arg: x }, load_ity);
        }
        if at > 0 {
            let (ci, c) = make_const(f, load_ity, at as u128 * 8)?;
            out.push(ci);
            x = emit(f, out, InstData::Binary { op: BinaryOp::Ishl, args: [x, c] }, load_ity);
        }
        acc = Some(match acc {
            None => x,
            Some(a) => emit(f, out, InstData::Binary { op: BinaryOp::Bor, args: [a, x] }, load_ity),
        });
    }
    let res = acc?;
    Some(if ty.is_int() {
        res
    } else {
        emit(f, out, InstData::Unary { op: UnaryOp::Bitcast, ty, arg: res }, ty)
    })
}

/// Loads through a stored vector: a scalar load of one lane of a stored
/// `v128` is that lane (`transmute::<_, [i32; 4]>(v)[2]`), and a `v128`
/// load of two stored 8-byte constants is a vector constant.
fn forward_vector(f: &mut Function, mem: &[MemFact], l: &Loc, ty: Type, out: &mut SmallVec<[Inst; 8]>) -> Option<Value> {
    if ty == Type::V128 {
        let half = |off: i64| {
            let m = mem.iter().rev().find(|m| m.loc.base == l.base && m.loc.off == off && m.loc.size == 8)?;
            (f.value_type(m.val).bytes() == 8).then_some(m.val)
        };
        let (lo, hi) = (half(l.off)?, half(l.off.checked_add(8)?)?);
        if let (Some((_, a)), Some((_, b))) = (const_of(f, lo), const_of(f, hi)) {
            let (i, v) = make_vconst(f, a | b << 64);
            out.push(i);
            return Some(v);
        }
        // A local filled in machine words and then read as SIMD can pass
        // the two lanes directly, even when their contents are dynamic.
        if !matches!(l.base, Base::Slot(_)) || [lo, hi].iter().any(|&v| f.value_type(v) != Type::I64) {
            return None;
        }
        let shape = VecShape::I64x2;
        let (splat, first) = make1(f, InstData::Splat { shape, arg: lo }, Type::V128);
        out.push(splat);
        if lo == hi {
            return Some(first);
        }
        let (i, v) = make1(f, InstData::InsertLane { shape, lane: 1, args: [first, hi] }, Type::V128);
        out.push(i);
        return Some(v);
    }
    let shape = VecShape::from_lane(ty)?;
    let m = mem.iter().rev().find(|m| {
        m.loc.base == l.base
            && m.loc.size == 16
            && f.value_type(m.val) == Type::V128
            && (l.off.wrapping_sub(m.loc.off) as u64) <= 16 - l.size
            && (l.off.wrapping_sub(m.loc.off) as u64).is_multiple_of(l.size)
    })?;
    let lane = (l.off.wrapping_sub(m.loc.off) as u64 / l.size) as u8;
    let (i, v) = make1(f, InstData::ExtractLane { shape, lane, arg: m.val }, ty);
    out.push(i);
    Some(v)
}

/// [`AliasInfo::may_alias_at`], answered inline for two accesses off the same
/// known base (there it is exactly whether the ranges overlap).
#[inline]
fn may_alias_at(alias: &AliasInfo, b: Block, at: Inst, a: &Loc, c: &Loc) -> bool {
    if a.base == c.base && a.base != Base::Unknown { a.overlaps(c, alias.ptr_32) } else { alias.may_alias_at(b, at, a, c) }
}

fn push_fact(mem: &mut Vec<MemFact>, m: MemFact) {
    if mem.len() >= MAX_MEM_FACTS {
        mem.remove(0);
    }
    mem.push(m);
}

#[test]
fn select_operands_follow_branch_facts_after_condition_cse() {
    let mut m = forge_ir::parse::parse_module(r#"
func @f(i64, i64) -> i64 export {
block0(v0: i64, v1: i64):
  v2 = icmp ult v0, v1
  v3 = icmp ult v0, v1
  v4 = select v3, v0, v1
  brif v2, block1, block2
block1:
  return v4
block2:
  return v4
}
"#).unwrap();
    let f = m.bodies[0].as_mut().unwrap();
    let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
    assert!(cse(f, &cx));
    for (&b, &expected) in f.layout[1..].iter().zip(f.block_params(f.layout[0])) {
        let InstData::Return { args } = *f.inst(f.terminator(b).unwrap()) else { panic!("expected return") };
        assert_eq!(f.list(args), &[expected]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{body, count_ops, interp_check, opt, parse, run_pass_fn, run_passes_fn, text};
    use forge_interp::{Val, check_refines, run_outcome};

    fn check<const N: usize>(src: &str, block: usize, expected: &[Option<u128>], cases: impl IntoIterator<Item = [Val; N]>) {
        let (orig, m, _) = run_pass_fn(src, "f", "cse", crate::OptLevel::O3);
        let f = body(&m, "f");
        let InstData::Return { args } = *f.inst(f.terminator(f.layout[block]).unwrap()) else { panic!("{f}") };
        let actual: Vec<_> = f.list(args).iter().map(|&v| iconst_of(f, v).map(|(_, k)| k)).collect();
        assert_eq!(actual, expected, "{f}");
        let id = orig.decls.func_by_name("f").unwrap();
        for args in cases {
            assert_eq!(run_outcome(&orig, id, &args, 200).result.unwrap(), run_outcome(&m, id, &args, 200).result.unwrap(), "{args:?}\n{src}");
        }
    }

    fn pairs() -> impl Iterator<Item = [Val; 2]> {
        const VALUES: [i8; 10] = [0, 1, 2, 3, 4, 8, 127, -128, -2, -1];
        VALUES.into_iter().flat_map(|a| VALUES.into_iter().map(move |b| [Val::i8(a), Val::i8(b)]))
    }

    fn check_brif(src: &str, block: usize, expected: Option<u128>, ys: &[i8]) {
        let (orig, m, _) = run_pass_fn(src, "f", "cse", crate::OptLevel::O3);
        let f = body(&m, "f");
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(f.layout[block]).unwrap()) else { panic!("{f}") };
        assert_eq!(iconst_of(f, f.resolve(cond)).map(|(_, k)| k), expected, "{f}");
        let id = orig.decls.func_by_name("f").unwrap();
        for x in i8::MIN..=i8::MAX {
            for &y in ys {
                let args = [Val::i8(x), Val::i8(y)];
                assert_eq!(format!("{:?}", run_outcome(&orig, id, &args, 20_000).result), format!("{:?}", run_outcome(&m, id, &args, 20_000).result), "{args:?}\n{src}");
            }
        }
    }

    #[test]
    fn opaque_call_clobbers_a_stack_slot_passed_through_a_value_alias() {
        let mut m = parse("decl @writer(i64) import\nfunc @f(i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(q: i64):\n  p = stack_addr ss0\n  seven = iconst.i64 7\n  store seven, p\n  call @writer(q)\n  loaded = load.i64 p\n  return loaded\n}");
        let id = m.decls.func_by_name("f").unwrap();
        let f = m.bodies[id.index()].as_mut().unwrap();
        let entry = f.layout[0];
        let q = f.block_params(entry)[0];
        let p = f.first_result(f.block_insts(entry)[0]);
        let load = f.block_insts(entry)[4];
        let loaded = f.first_result(load);
        f.replace_uses(q, p);
        let cx = PassCtx { decls: &m.decls, level: crate::OptLevel::O3, attrs: None };
        cse(f, &cx);
        assert!(f.block_insts(entry).contains(&load) && f.resolve(loaded) == loaded, "{f}");
    }

    #[test]
    fn dominating_branch_order_equality_zext_overflow_and_arithmetic_facts() {
        // Order + equality composition across signed/unsigned domains.
        for (first, second, query, expected) in [
            ("ult a, b", "ule b, c", "ult a, c", Some(1)),
            ("ule a, b", "ult b, c", "uge a, c", Some(0)),
            ("ule a, b", "ule b, c", "ult a, c", None),
            ("sle a, b", "slt b, c", "sgt c, a", Some(1)),
            ("slt a, b", "ule b, c", "ult a, c", None),
            ("ult a, b", "ule b, c", "slt a, c", None),
            ("eq a, b", "slt b, c", "slt a, c", Some(1)),
            ("ule a, b", "ne b, a", "ult a, b", Some(1)),
        ] {
            let src = format!("func @f(i8, i8, i8) -> i8 export {{\nblock0(a: i8, b: i8, c: i8):\n  zero = iconst.i8 0\n  p = icmp {first}\n  brif p, block1, block3\nblock1:\n  q = icmp {second}\n  brif q, block2, block3\nblock2:\n  r = icmp {query}\n  return r\nblock3:\n  return zero\n}}");
            let cases = pairs().flat_map(|[a, b]| [0, 1, 2, 127, -128, -1].map(move |c| [a, b, Val::i8(c)]));
            check(&src, 2, &[expected], cases);
        }

        // Strict unsigned upper bound proves length nonzero.
        for (guard, expected) in [("ult", Some(1)), ("ule", None), ("slt", None)] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(i: i8, len: i8):\n  zero = iconst.i8 0\n  p = icmp {guard} i, len\n  brif p, block1, block2\nblock1:\n  r = icmp ult zero, len\n  return r\nblock2:\n  return zero\n}}");
            check(&src, 1, &[expected], pairs());
        }

        // Order facts survive zero-extension in both directions.
        for (narrow_cc, expected) in [("ult", Some(1)), ("slt", None)] {
            let src = format!("func @f(i8, i8, i16) -> i8, i8 export {{\nblock0(i: i8, limit: i8, len: i16):\n  zero = iconst.i8 0\n  five = iconst.i16 5\n  p = icmp {narrow_cc} i, limit\n  brif p, block1, block4\nblock1:\n  wide_limit = uext.i16 limit\n  q = icmp ule wide_limit, len\n  brif q, block2, block4\nblock2:\n  wide_i = uext.i16 i\n  r = icmp ult wide_i, len\n  small = icmp ult wide_i, five\n  brif small, block3, block4\nblock3:\n  four = iconst.i8 4\n  s = icmp ugt i, four\n  return r, s\nblock4:\n  return zero, zero\n}}");
            let cases = pairs().flat_map(|[a, b]| [0, 5, 128, 255, 256, 65535].map(move |c| [a, b, Val::new(Type::I16, c)]));
            check(&src, 3, &[expected, Some(0)], cases);
        }

        // Narrow/masked index bounds vs threshold.
        check(
            "func @f(i8, i16, i16) -> i8, i8 export {\nblock0(i: i8, j: i16, len: i16):\n  threshold = iconst.i16 256\n  p = icmp uge len, threshold\n  zero = iconst.i8 0\n  brif p, block1, block2\nblock1:\n  ix = uext.i16 i\n  mask = iconst.i16 253\n  jx = band j, mask\n  r = icmp ult ix, len\n  s = icmp uge jx, len\n  return r, s\nblock2:\n  return zero, zero\n}",
            1, &[Some(1), Some(0)],
            pairs().flat_map(|[a, b]| [0, 253, 255, 256, 257, 65535].map(move |n| [a, Val::new(Type::I16, b.bits * 257), Val::new(Type::I16, n)])),
        );

        // Modular offset comparisons require wrap boundaries.
        for (guard, q1, q2, expected) in [
            ("uge i, two", "ult i, len", "ult prev, len", Some(1)),
            ("uge i, one", "ult i, len", "ult prev, len", None),
            ("uge i, zero", "ult next, len", "ult i, len", None),
            ("ult i, max", "ult next, len", "ult i, len", Some(1)),
            ("uge len, two", "ult i, shorter", "ult i, len", Some(1)),
            ("uge len, one", "ult i, shorter", "ult i, len", None),
            ("uge i, zero", "ult i, len", "ule next, len", Some(1)),
            ("uge i, zero", "ule i, len", "ule next, len", None),
            ("uge i, zero", "ult i, len", "ugt next, i", Some(1)),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(i: i8, len: i8):\n  zero = iconst.i8 0\n  one = iconst.i8 1\n  two = iconst.i8 2\n  max = iconst.i8 255\n  prev = isub i, two\n  next = iadd i, one\n  shorter = isub len, two\n  a = icmp {guard}\n  brif a, block1, block3\nblock1:\n  b = icmp {q1}\n  brif b, block2, block3\nblock2:\n  r = icmp {q2}\n  return r\nblock3:\n  return zero\n}}");
            check(&src, 2, &[expected], pairs());
        }

        // Compound guards, checked overflow, dynamic urem, dynamic isub, bypassed joins.
        for (op, cmp, branch, expected) in [
            ("bor", "uge", "block2, block1", Some(1)), ("bor", "uge", "block1, block2", None),
            ("band", "ult", "block1, block2", Some(1)), ("band", "ult", "block2, block1", None),
        ] {
            let src = format!("func @f(i8, i8, i8) -> i8 export {{\nblock0(i: i8, len: i8, other: i8):\n  p = icmp {cmp} i, len\n  guard = {op} p, other\n  brif guard, {branch}\nblock1:\n  r = icmp ugt len, i\n  return r\nblock2:\n  zero = iconst.i8 0\n  return zero\n}}");
            check(&src, 1, &[expected], pairs().flat_map(|[a, b]| [0, 1, 2, -1].map(move |c| [a, b, Val::i8(c)])));
        }
        for (op, guard, first, query, expected) in [
            ("uadd", "bor overflow, outside", "uge sum, len", "ult i, len", Some(1)),
            ("sadd", "bor overflow, outside", "uge sum, len", "ult i, len", None),
            ("uadd", "bor sum, outside", "uge sum, len", "ult i, len", None),
            ("usub", "bor overflow, outside", "uge i, len", "ult sum, len", Some(1)),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(i: i8, len: i8):\n  k = iconst.i8 3\n  sum, overflow = {op}_overflow i, k\n  outside = icmp {first}\n  guard = {guard}\n  brif guard, block2, block1\nblock1:\n  r = icmp {query}\n  return r\nblock2:\n  zero = iconst.i8 0\n  return zero\n}}");
            check(&src, 1, &[expected], pairs());
        }
        for (guard, expected) in [("brif d, block1, block2", Some(1)), ("jump block1", None)] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(x: i8, d: i8):\n  {guard}\nblock1:\n  rem = urem x, d\n  r = icmp ult rem, d\n  return r\nblock2:\n  zero = iconst.i8 0\n  return zero\n}}");
            check(&src, 1, &[expected], pairs().filter(|a| a[1] != Val::i8(0)));
        }
        for (guard, expected) in [("ule", Some(1)), ("sle", None)] {
            let src = format!("func @f(i8, i8, i8) -> i8 export {{\nblock0(i: i8, delta: i8, len: i8):\n  p = icmp {guard} delta, i\n  brif p, block1, block3\nblock1:\n  q = icmp ult i, len\n  brif q, block2, block3\nblock2:\n  index = isub i, delta\n  r = icmp ult index, len\n  return r\nblock3:\n  zero = iconst.i8 0\n  return zero\n}}");
            check(&src, 2, &[expected], pairs().flat_map(|[a, b]| [0, 1, 2, 127, -128, -1].map(move |c| [a, b, Val::i8(c)])));
        }
        check(
            "func @f(i8, i8, i8) -> i8 export {\nblock0(i: i8, mid: i8, len: i8):\n  p = icmp ult i, mid\n  brif p, block1, block2\nblock1:\n  q = icmp ule mid, len\n  brif q, block2, block3\nblock2:\n  r = icmp ult i, len\n  return r\nblock3:\n  zero = iconst.i8 0\n  return zero\n}",
            2, &[None],
            pairs().flat_map(|[a, b]| [0, 1, 2, 127, -128, -1].map(move |c| [a, b, Val::i8(c)])),
        );
    }

    #[test]
    fn inductive_and_loop_bounds_offset_scaled_minmax_and_countdown() {
        const YS: &[i8] = &[0, 1, 2, 3, 4, 5, 7, 8, 127, -128, -2, -1];
        // Offset bound `for i in 0..len - 3 { a[i + k] }`.
        for (guard, fact, k, expected) in [
            (4, "ult", 3, Some(1)), (4, "ult", 1, Some(1)), (3, "ult", 3, Some(1)),
            (2, "ult", 3, None), (0, "ult", 1, None), (4, "ult", 4, None),
            (4, "ule", 3, None), (4, "ule", 2, Some(1)), (4, "ult", 255, None),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(len: i8, unused: i8):\n  zero = iconst.i8 0\n  g = iconst.i8 {guard}\n  small = icmp ult len, g\n  brif small, block5, block1\nblock1:\n  m3 = iconst.i8 -3\n  top = iadd len, m3\n  jump block2(zero)\nblock2(i: i8):\n  c = icmp {fact} i, top\n  brif c, block3, block5\nblock3:\n  k = iconst.i8 {k}\n  j = iadd i, k\n  r = icmp ult j, len\n  brif r, block4, block6\nblock4:\n  one = iconst.i8 1\n  n = iadd i, one\n  jump block2(n)\nblock5:\n  return zero\nblock6:\n  bad = iconst.i8 99\n  return bad\n}}");
            check_brif(&src, 3, expected, &[0]);
        }
        // Scaled bound `(i << s) + k < len`.
        for (fact, s, ts, op, k, expected) in [
            ("ult", 1, 1, "iadd", 1, Some(1)), ("ult", 1, 1, "bor", 1, Some(1)), ("ult", 2, 2, "iadd", 3, Some(1)),
            ("ult", 1, 1, "iadd", 0, Some(1)), ("ult", 1, 1, "iadd", 2, None), ("ule", 1, 1, "iadd", 1, None),
            ("ult", 1, 2, "iadd", 1, None), ("ult", 2, 1, "iadd", 1, None),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(i: i8, len: i8):\n  zero = iconst.i8 0\n  ts = iconst.i8 {ts}\n  half = ushr len, ts\n  c = icmp {fact} i, half\n  brif c, block1, block2\nblock1:\n  s = iconst.i8 {s}\n  k = iconst.i8 {k}\n  sh = ishl i, s\n  j = {op} sh, k\n  r = icmp ult j, len\n  brif r, block2, block3\nblock2:\n  return zero\nblock3:\n  bad = iconst.i8 99\n  return bad\n}}");
            check_brif(&src, 1, expected, YS);
        }
        // Min/max operand splitting.
        for (fact, query, expected) in [
            ("ult i, m", "ult i, len", Some(1)), ("ugt m, i", "ult i, other", Some(1)),
            ("ule i, m", "ule i, len", Some(1)), ("ule i, m", "ult i, len", None),
            ("ult i, x", "ult i, len", None), ("ult x, i", "ugt i, len", Some(1)),
            ("ult x, i", "ugt i, other", Some(1)), ("slt i, m", "slt i, len", None),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(i: i8, len: i8):\n  zero = iconst.i8 0\n  five = iconst.i8 5\n  other = iadd len, five\n  m = umin len, other\n  x = umax len, other\n  c = icmp {fact}\n  brif c, block1, block2\nblock1:\n  r = icmp {query}\n  brif r, block2, block3\nblock2:\n  return zero\nblock3:\n  bad = iconst.i8 99\n  return bad\n}}");
            check_brif(&src, 1, expected, YS);
        }
        // Loop from 1..len reading a[i - 1], and `ne` loop bound.
        for (start, step, header, expected) in [
            (1, 1, "ult i, len", Some(1)), (2, 1, "ult i, len", Some(1)), (1, 1, "ugt len, i", Some(1)),
            (0, 1, "ult i, len", None), (1, 2, "ult i, len", None), (1, 1, "ne i, len", None),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(len: i8, unused: i8):\n  zero = iconst.i8 0\n  start = iconst.i8 {start}\n  jump block1(start)\nblock1(i: i8):\n  c = icmp {header}\n  brif c, block2, block4\nblock2:\n  m1 = iconst.i8 -1\n  j = iadd i, m1\n  r = icmp ult j, len\n  brif r, block3, block5\nblock3:\n  step = iconst.i8 {step}\n  n = iadd i, step\n  jump block1(n)\nblock4:\n  return zero\nblock5:\n  bad = iconst.i8 99\n  return bad\n}}");
            check_brif(&src, 2, expected, &[0]);
        }
        for (start, guard, blk, expected) in [
            ("zero", "", 2, Some(1)), ("one", "", 2, None),
            ("one", "ok = icmp uge len, one\n  brif ok, block6, block4\nblock6:", 3, Some(1)),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(len: i8, unused: i8):\n  zero = iconst.i8 0\n  one = iconst.i8 1\n  {guard}\n  jump block1({start})\nblock1(i: i8):\n  c = icmp ne i, len\n  brif c, block2, block4\nblock2:\n  r = icmp ult i, len\n  brif r, block3, block5\nblock3:\n  n = iadd i, one\n  jump block1(n)\nblock4:\n  return zero\nblock5:\n  bad = iconst.i8 99\n  return bad\n}}");
            check_brif(&src, blk, expected, &[0]);
        }
        // Invariant bound & guarded steps: moving bound, step-2 wrap, step-1 ok.
        check_brif("func @f(i8, i8) -> i8 export {\nblock0(len: i8, unused: i8):\n  zero = iconst.i8 0\n  jump block1(zero, len)\nblock1(i: i8, m: i8):\n  c = icmp ult i, m\n  brif c, block2, block3\nblock2:\n  one = iconst.i8 1\n  n = iadd i, one\n  m1 = iconst.i8 -1\n  mm = iadd m, m1\n  jump block1(n, mm)\nblock3:\n  r = icmp ule i, m\n  brif r, block4, block5\nblock4:\n  return zero\nblock5:\n  bad = iconst.i8 99\n  return bad\n}", 3, None, &[0]);
        for (step_ir, expected) in [
            ("two = iconst.i8 2\n  n = iadd i, two\n  ok = icmp ugt n, i\n  brif ok, block1(n), block3", None),
            ("one = iconst.i8 1\n  n = iadd i, one\n  jump block1(n)", Some(1)),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(len: i8, unused: i8):\n  zero = iconst.i8 0\n  jump block1(zero)\nblock1(i: i8):\n  c = icmp ult i, len\n  brif c, block2, block3\nblock2:\n  {step_ir}\nblock3:\n  r = icmp ule i, len\n  brif r, block4, block5\nblock4:\n  return zero\nblock5:\n  bad = iconst.i8 99\n  return bad\n}}");
            check_brif(&src, 3, expected, &[0]);
        }
        // Countdown induction: entry guard, unguarded wrap, constant entry, non-unit step guards, trap preservation.
        const CYS: &[i8] = &[0, 1, 2, 3, 7, 127, -128, -2, -1];
        for (entry_guard, loop_guard, step, expected) in [
            ("ok = icmp ult start, len\n  brif ok, block1, block6", "brif j, block3, block6", -1, Some(1)),
            ("jump block1", "brif j, block3, block6", -1, None),
            ("ok = icmp ule start, len\n  brif ok, block1, block6", "brif j, block3, block6", -1, None),
            ("ok = icmp ult start, len\n  brif ok, block1, block6", "two = iconst.i8 2\n  go = icmp uge j, two\n  brif go, block3, block6", -2, Some(1)),
            ("ok = icmp ult start, len\n  brif ok, block1, block6", "brif j, block3, block6", -2, None),
            ("ok = icmp ult start, len\n  brif ok, block1, block6", "z = iconst.i8 0\n  go = icmp sge j, z\n  brif go, block3, block6", -1, None),
            ("ok = icmp ult start, len\n  brif ok, block1, block6", "z = iconst.i8 0\n  go = icmp sgt j, z\n  brif go, block3, block6", -1, Some(1)),
        ] {
            let src = format!("func @f(i8, i8) -> i8 export {{\nblock0(start: i8, len: i8):\n  zero = iconst.i8 0\n  {entry_guard}\nblock1:\n  jump block2(start)\nblock2(j: i8):\n  {loop_guard}\nblock3:\n  r = icmp ult j, len\n  brif r, block4, block5\nblock4:\n  m = iconst.i8 {step}\n  n = iadd j, m\n  jump block2(n)\nblock5:\n  bad = iconst.i8 99\n  return bad\nblock6:\n  return zero\n}}");
            check_brif(&src, 3, expected, CYS);
        }
        check_brif("func @f(i8, i8) -> i8 export {\nblock0(start: i8, len: i8):\n  zero = iconst.i8 0\n  jump block1(start)\nblock1(j: i8):\n  c = icmp ne j, len\n  brif c, block2, block4\nblock2:\n  r = icmp ult j, len\n  brif r, block3, block5\nblock3:\n  m1 = iconst.i8 -1\n  n = iadd j, m1\n  jump block1(n)\nblock4:\n  return zero\nblock5:\n  bad = iconst.i8 99\n  return bad\n}", 2, None, CYS);
        check_brif("func @f(i8, i8) -> i8 export {\nblock0(start: i8, len: i8):\n  zero = iconst.i8 0\n  five = iconst.i8 5\n  jump block1(five)\nblock1(j: i8):\n  brif j, block2, block4\nblock2:\n  r = icmp ule j, five\n  brif r, block3, block5\nblock3:\n  m1 = iconst.i8 -1\n  n = iadd j, m1\n  jump block1(n)\nblock4:\n  return zero\nblock5:\n  bad = iconst.i8 99\n  return bad\n}", 2, Some(1), CYS);
        check_brif("func @f(i8, i8) -> i8 export {\nblock0(a: i8, b: i8):\n  zero = iconst.i8 0\n  one = iconst.i8 1\n  two = iconst.i8 2\n  jump block1(one, two)\nblock1(j: i8, cnt: i8):\n  brif cnt, block2, block6\nblock2:\n  r = icmp ule j, one\n  brif r, block3, block5\nblock3:\n  m2 = iconst.i8 -2\n  n = iadd j, m2\n  m1 = iconst.i8 -1\n  c = iadd cnt, m1\n  jump block1(n, c)\nblock5:\n  bad = iconst.i8 99\n  return bad\nblock6:\n  return zero\n}", 2, None, CYS);

        // Trap preserved when `start == len`.
        let (orig, m, _) = run_pass_fn(
            "func @f(i8, i8) -> i8 export {\nblock0(start: i8, len: i8):\n  zero = iconst.i8 0\n  ok = icmp ule start, len\n  brif ok, block1, block6\nblock1:\n  jump block2(start)\nblock2(j: i8):\n  brif j, block3, block6\nblock3:\n  r = icmp ult j, len\n  brif r, block4, block5\nblock4:\n  m1 = iconst.i8 -1\n  n = iadd j, m1\n  jump block2(n)\nblock5:\n  trap 1\nblock6:\n  return zero\n}",
            "f", "cse", crate::OptLevel::O3,
        );
        let f = body(&m, "f");
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(f.layout[3]).unwrap()) else { panic!("{f}") };
        assert_eq!(iconst_of(f, f.resolve(cond)), None, "{f}");
        let id = orig.decls.func_by_name("f").unwrap();
        let b = run_outcome(&orig, id, &[Val::i8(5), Val::i8(5)], 200).result;
        assert!(b.is_err() && run_outcome(&m, id, &[Val::i8(5), Val::i8(5)], 200).result == b);
    }

    #[test]
    fn ranges_constant_compares_bounded_exprs_and_cross_width_overflow() {
        // Path-scoped constant comparisons.
        let (_, m, ch) = run_pass_fn(
            "func @f(i8) -> i8, i8, i8 export {\nblock0(v0: i8):\n  v1 = iconst.i8 4\n  v2 = iconst.i8 8\n  v3 = iconst.i8 2\n  v4 = icmp ugt v1, v0\n  brif v4, block1, block2\nblock1:\n  v5 = icmp ult v0, v2\n  v6 = icmp eq v0, v1\n  jump block3(v5, v6)\nblock2:\n  v7 = icmp ult v0, v2\n  v8 = icmp uge v0, v3\n  jump block3(v7, v8)\nblock3(v9: i8, v10: i8):\n  v11 = icmp ult v0, v2\n  return v9, v10, v11\n}",
            "f", "cse", crate::OptLevel::O3,
        );
        assert!(ch);
        let f = body(&m, "f");
        let jconsts = |b: Block| {
            let InstData::Jump { dest } = *f.inst(f.terminator(b).unwrap()) else { panic!() };
            f.list(dest.args).iter().map(|&v| iconst_of(f, v).map(|(_, k)| k)).collect::<Vec<_>>()
        };
        assert_eq!(jconsts(f.layout[1]), [Some(1), Some(0)]);
        assert_eq!(jconsts(f.layout[2]), [None, Some(1)]);
        assert!(matches!(f.inst(f.block_insts(f.layout[3])[0]), InstData::Icmp { .. }));

        // Exhaustive i8 range overlap & constant-turned circular range checks.
        let bounds = [0, 1, 15, 16, 63, 127, 128, 129, 240, 254, 255];
        for &known in IntCC::ALL {
            for a in bounds {
                let Some((lo, hi)) = comparison_range(known, a, 255) else { continue };
                for &query in IntCC::ALL {
                    for b in bounds {
                        let Some(r) = comparison_range(query, b, 255) else { continue };
                        let actual = (0..=255).any(|x| crate::fold::icmp(known, Type::I8, x, a) && crate::fold::icmp(query, Type::I8, x, b));
                        assert_eq!(ranges_overlap((lo, hi), r, 255), actual);
                        for c in 0..=255u128 {
                            let turned = (lo.wrapping_add(c) & 255, hi.wrapping_add(c) & 255);
                            let act_c = (0..=255).any(|y| crate::fold::icmp(known, Type::I8, y, a) && crate::fold::icmp(query, Type::I8, (y + c) & 255, b));
                            assert_eq!(ranges_overlap(turned, r, 255), act_c);
                        }
                    }
                }
            }
        }
        for k in [0, 1 << 127, u128::MAX] {
            assert!(!ranges_overlap(comparison_range(IntCC::Eq, k, u128::MAX).unwrap(), comparison_range(IntCC::Ne, k, u128::MAX).unwrap(), u128::MAX));
        }

        // Bounds of expressions computed from bounded operands.
        const BOUND_ARGS: [i64; 16] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 39, 40, -1, i64::MIN, 1 << 61];
        let compares_after_cse = |src: &str| {
            let (before, after, _) = run_pass_fn(src, "f", "cse", crate::OptLevel::O3);
            let id = before.decls.func_by_name("f").unwrap();
            for &i in &BOUND_ARGS {
                for &j in &BOUND_ARGS {
                    let args = [Val::i64(i), Val::i64(j)];
                    assert_eq!(run_outcome(&before, id, &args, 1000).result.unwrap(), run_outcome(&after, id, &args, 1000).result.unwrap());
                }
            }
            let f = body(&after, "f");
            f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Icmp { .. })).count()
        };
        let expr_src = "func @f(i64, i64) -> i64 export {\nblock0(i: i64, j: i64):\n  five = iconst.i64 5\n  a = icmp ult i, five\n  brif a, block1, block3\nblock1:\n  eight = iconst.i64 8\n  b = icmp ult j, eight\n  brif b, block2, block3\nblock2:\n  one = iconst.i64 1\n  three = iconst.i64 3\n  r = ishl i, three\n  s = iadd j, r\n  forty = iconst.i64 40\n  c1 = icmp ult s, forty\n  t = ishl j, one\n  sixteen = iconst.i64 16\n  c2 = icmp ugt sixteen, t\n  t1 = iadd one, t\n  c3 = icmp ugt sixteen, t1\n  c4 = icmp slt s, forty\n  m = imul i, j\n  k29 = iconst.i64 29\n  c5 = icmp ult m, k29\n  u = udiv s, eight\n  c6 = icmp ult u, five\n  k39 = iconst.i64 39\n  n1 = icmp ult s, k39\n  k62 = iconst.i64 62\n  w = ishl i, k62\n  n2 = icmp ult w, eight\n  four = iconst.i64 4\n  d = isub j, four\n  n3 = icmp ult d, eight\n  x1 = uext.i64 c1\n  x2 = uext.i64 c2\n  x3 = uext.i64 c3\n  x4 = uext.i64 c4\n  x5 = uext.i64 c5\n  x6 = uext.i64 c6\n  y1 = uext.i64 n1\n  y2 = uext.i64 n2\n  y3 = uext.i64 n3\n  s1 = ishl x2, one\n  s2 = ishl x3, three\n  s3 = ishl y1, four\n  s4 = ishl y2, five\n  s5 = imul y3, k39\n  o1 = iadd x1, s1\n  o2 = iadd o1, s2\n  o3 = iadd o2, s3\n  o4 = iadd o3, s4\n  o5 = iadd o4, s5\n  o6 = iadd o5, x4\n  o7 = iadd o6, x5\n  o8 = iadd o7, x6\n  return o8\nblock3:\n  z = iconst.i64 100\n  return z\n}";
        assert_eq!(compares_after_cse(expr_src), 5);
        assert_eq!(compares_after_cse(&expr_src.replace("a = icmp ult i, five", "a = icmp slt i, five")), 9);
        assert_eq!(compares_after_cse("func @f(i64, i64) -> i64 export {\nblock0(i: i64, j: i64):\n  eight = iconst.i64 8\n  b = icmp ult j, eight\n  brif b, block1, block2\nblock1:\n  jump block3\nblock2:\n  jump block3\nblock3:\n  one = iconst.i64 1\n  t = ishl j, one\n  sixteen = iconst.i64 16\n  c = icmp ult t, sixteen\n  x = uext.i64 c\n  return x\n}"), 2);

        // Cross-width upper bound must not prove narrow add no-overflow; same-width does.
        let (orig, m, _) = run_pass_fn(
            "func @f(i32, i64) -> i8, i8 export {\nblock0(x: i32, y: i64):\n  zero = iconst.i8 0\n  wx = uext.i64 x\n  c = icmp ult wx, y\n  brif c, block1, block2\nblock1:\n  one = iconst.i32 1\n  sum, ov = uadd_overflow x, one\n  lt = icmp ult x, sum\n  return ov, lt\nblock2:\n  return zero, zero\n}",
            "f", "cse", crate::OptLevel::O3,
        );
        interp_check(&orig, &m, "f", &[
            vec![Val::new(Type::I32, u32::MAX as u128), Val::i64(1i64 << 32)],
            vec![Val::new(Type::I32, (u32::MAX - 1) as u128), Val::i64(1i64 << 32)],
            vec![Val::new(Type::I32, 0), Val::i64(0)],
        ]);
        let (orig, m, _) = run_pass_fn(
            "func @f(i32, i32) -> i8, i8 export {\nblock0(x: i32, y: i32):\n  zero = iconst.i8 0\n  c = icmp ult x, y\n  brif c, block1, block2\nblock1:\n  one = iconst.i32 1\n  sum, ov = uadd_overflow x, one\n  lt = icmp ult x, sum\n  return ov, lt\nblock2:\n  return zero, zero\n}",
            "f", "cse", crate::OptLevel::O3,
        );
        let f = body(&m, "f");
        let InstData::Return { args } = *f.inst(f.terminator(f.layout[1]).unwrap()) else { panic!("{f}") };
        assert_eq!(f.list(args).iter().map(|&v| iconst_of(f, v).map(|(_, k)| k)).collect::<Vec<_>>(), vec![Some(0), Some(1)]);
        interp_check(&orig, &m, "f", &[
            vec![Val::new(Type::I32, 0), Val::new(Type::I32, 1)],
            vec![Val::new(Type::I32, (u32::MAX - 1) as u128), Val::new(Type::I32, u32::MAX as u128)],
            vec![Val::new(Type::I32, u32::MAX as u128), Val::new(Type::I32, u32::MAX as u128)],
        ]);

        // Acyclic conditional-increment upper bounds, signed/unsigned dominator bridge, and offset-order wrap.
        let mut inc_src = String::from("func @f(i8, i8, i8, i8, i8, i8, i8, i8) -> i64, i8 export {\nblock0(p0: i8, p1: i8, p2: i8, p3: i8, p4: i8, p5: i8, p6: i8, p7: i8):\n  c0 = iconst.i64 0\n  one = iconst.i64 1\n  k8 = iconst.i64 8\n  brif p0, block1, block2(c0)\n");
        for k in 0..8 {
            let (ib, jb) = (2 * k + 1, 2 * k + 2);
            inc_src += &format!("block{ib}:\n  incv{k} = iadd c{k}, one\n  jump block{jb}(incv{k})\n");
            if k + 1 < 8 {
                inc_src += &format!("block{jb}(c{}: i64):\n  brif p{}, block{}, block{}(c{})\n", k + 1, k + 1, 2 * k + 3, 2 * k + 4, k + 1);
            }
        }
        inc_src += "block16(c8: i64):\n  maybe_lt8 = icmp ult c8, k8\n  le8 = icmp ule c8, k8\n  brif le8, block17, block21\nblock17:\n  jump block18(c0, c0)\nblock18(j: i64, acc: i64):\n  in_c = icmp ult j, c8\n  brif in_c, block19, block22\nblock19:\n  bc = icmp ult j, k8\n  brif bc, block20, block21\nblock20:\n  nacc = iadd acc, j\n  nj = iadd j, one\n  jump block18(nj, nacc)\nblock21:\n  trap 1\nblock22:\n  return acc, maybe_lt8\n}";
        let (orig, m, ch) = run_pass_fn(&inc_src, "f", "cse", crate::OptLevel::O3);
        assert!(ch);
        let ir = text(&m, "f");
        assert!(!ir.contains("icmp ule") && count_ops(&ir, "icmp ") == 2, "{ir}");
        let cases: Vec<Vec<Val>> = [0u8, 1, 0b10101010, 0xfe, 0xff].into_iter().map(|mask| (0..8).map(|b| Val::i8(((mask >> b) & 1) as i8)).collect()).collect();
        interp_check(&orig, &m, "f", &cases);

        let (orig, m, ch) = run_pass_fn(
            "func @f(i64, i32) -> i8 export {\nblock0(x: i64, w32: i32):\n  w = uext.i64 w32\n  c1 = icmp ult x, w\n  brif c1, block1, block2\nblock1:\n  z = iconst.i64 0\n  sge0 = icmp sge x, z\n  sltw = icmp slt x, w\n  ultw = icmp ult x, w\n  a = band sge0, sltw\n  b = band a, ultw\n  return b\nblock2:\n  k0 = iconst.i8 0\n  return k0\n}",
            "f", "cse", crate::OptLevel::O2,
        );
        assert!(ch && count_ops(&text(&m, "f"), "icmp ") == 1);
        let cases: Vec<_> = [-1i64, 0, 1, 5, 10].into_iter().flat_map(|x| [0u32, 1, 5, 10].map(move |w| vec![Val::i64(x), Val::new(Type::I32, w as u128)])).collect();
        interp_check(&orig, &m, "f", &cases);

        let (orig, m) = run_passes_fn(
            "func @f(i64, i64) -> i64 export {\nblock0(base: i64, len: i64):\n  k = iconst.i64 3\n  y = iadd base, k\n  nowrap = icmp uge y, k\n  brif nowrap, block1, block4\nblock1:\n  in_len = icmp ule y, len\n  brif in_len, block2, block3\nblock2:\n  chk = icmp ult base, len\n  r = uext.i64 chk\n  return r\nblock3:\n  z = iconst.i64 0\n  return z\nblock4:\n  wrapped_chk = icmp ult base, y\n  r2 = uext.i64 wrapped_chk\n  return r2\n}",
            "f", &["cse", "dce"], crate::OptLevel::O3,
        );
        assert!(!text(&m, "f").contains("icmp ult"));
        let cases: Vec<_> = [(0u64, 5), (2, 5), (3, 5), (u64::MAX - 2, u64::MAX), (u64::MAX - 1, 10), (u64::MAX, 0)].into_iter().map(|(a, b)| vec![Val::u64(a), Val::u64(b)]).collect();
        interp_check(&orig, &m, "f", &cases);
    }

    fn loads_after_cse(body_ir: &str, cases: &[[i64; 3]]) -> usize {
        let src = format!(
            "decl @__forge_test_throw(i64) import\n{body_ir}\nfunc @main(i64, i64, i64) -> i64, i64, i64 export {{\n  ss0 = slot 64 align 8\nblock0(c: i64, x: i64, y: i64):\n  p = stack_addr ss0\n  q = iadd p, y\n  store x, p\n  store c, p+8\n  store x, p+16\n  store x, p+24\n  store x, p+32\n  r = call @f(p, q, c, x)\n  a = load.i64 p\n  b = load.i64 p+8\n  return r, a, b\n}}"
        );
        let (before, after, _) = run_pass_fn(&src, "f", "cse", crate::OptLevel::O3);
        let main = before.decls.func_by_name("main").unwrap();
        for c in cases {
            let args = c.map(Val::i64);
            assert_eq!(run_outcome(&before, main, &args, 2000).result.unwrap(), run_outcome(&after, main, &args, 2000).result.unwrap(), "{c:?}\n{}", text(&after, "f"));
        }
        let f = body(&after, "f");
        f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count()
    }

    const JOIN_CASES: [[i64; 3]; 6] = [[0, 7, 0], [1, 7, 0], [0, 9, 8], [1, 9, 8], [2, -3, 16], [3, 5, 8]];

    #[test]
    fn memory_forwarding_joins_loops_unwind_stale_preds_and_float_pieces() {
        // 1. Dominating load across nested join: disjoint vs clobbers/fences/atomics/volatile/calls.
        for (left, loads) in [
            ("store x, p+16", 1), ("store x, p+8", 2), ("store x, q", 2),
            ("store x, p+16\n  fence seqcst", 2), ("store x, p+16\n  atomic_store seqcst x, p", 2),
            ("store x, p+16\n  a = atomic_load.i64 acquire p", 2), ("store volatile x, p+16", 2),
            ("store x, p+16\n  a = load.i64 volatile p", 3), ("call @clobber(p, x)", 2),
        ] {
            let b = format!("func @clobber(i64, i64) local {{\nblock0(p: i64, x: i64):\n  store x, p+8\n  return\n}}\nfunc @f(i64, i64, i64, i64) -> i64 local {{\nblock0(p: i64, q: i64, c: i64, x: i64):\n  old = load.i64 p+8\n  one = iconst.i64 1\n  two = iconst.i64 2\n  k = band c, one\n  h = band c, two\n  brif k, block1, block5\nblock1:\n  brif h, block2, block3\nblock2:\n  {left}\n  jump block4\nblock3:\n  store x, p+24\n  jump block4\nblock4:\n  jump block6\nblock5:\n  store x, p+16\n  jump block6\nblock6:\n  same = icmp eq c, x\n  brif same, block7, block8\nblock7:\n  return old\nblock8:\n  new = load.i64 p+8\n  r = iadd old, new\n  return r\n}}");
            assert_eq!(loads_after_cse(&b, &JOIN_CASES), loads, "{left}");
        }
        // 2. Overwriting backedge invalidates dominating load.
        assert_eq!(loads_after_cse("func @f(i64, i64, i64, i64) -> i64 local {\nblock0(p: i64, q: i64, c: i64, x: i64):\n  old = load.i64 p+8\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(c)\nblock1(i: i64):\n  done = icmp eq i, zero\n  brif done, block3, block2\nblock2:\n  cur = load.i64 p+8\n  sum = iadd old, cur\n  store sum, p+8\n  next = isub i, one\n  jump block1(next)\nblock3:\n  return old\n}", &JOIN_CASES), 2);

        // 3. Join load takes value from each arm only when unaliased/non-volatile/complete.
        for (left, right, loads) in [
            ("store x, p+8", "store c, p+8", 0),
            ("l = load.i64 p+8\n  store l, p", "store c, p+8", 1),
            ("store x, p+8\n  store c, p+16", "store c, p+8", 0),
            ("store x, p+8\n  store c, q", "store c, p+8", 1),
            ("store x, p+8\n  n = trunc.i8 c\n  store n, p+9", "store c, p+8", 1),
            ("n = trunc.i32 x\n  store n, p+8", "store c, p+8", 1),
            ("store x, p+16", "store c, p+8", 1),
            ("store volatile x, p+8", "store c, p+8", 1),
            ("store x, p+8\n  fence seqcst", "store c, p+8", 1),
        ] {
            let b = format!("func @f(i64, i64, i64, i64) -> i64 local {{\nblock0(p: i64, q: i64, c: i64, x: i64):\n  one = iconst.i64 1\n  k = band c, one\n  brif k, block1, block2\nblock1:\n  {left}\n  jump block3\nblock2:\n  {right}\n  jump block3\nblock3:\n  z = load.i64 p+8\n  return z\n}}");
            assert_eq!(loads_after_cse(&b, &JOIN_CASES), loads, "{left}");
        }

        // 4. Inner joins + address translation; 5. Loop-carried join load; 6. Shared-block diamonds.
        for (il, ir, loads) in [("store x, p+8", "store x, p+8", 0), ("store x, p+8", "store c, p+8", 1), ("store x, p", "store x, p+16", 1)] {
            let b = format!("func @f(i64, i64, i64, i64) -> i64 local {{\nblock0(p: i64, q: i64, c: i64, x: i64):\n  one = iconst.i64 1\n  two = iconst.i64 2\n  k = band c, one\n  h = band c, two\n  brif k, block1, block5\nblock1:\n  brif h, block2, block3\nblock2:\n  {il}\n  jump block4\nblock3:\n  {ir}\n  jump block4\nblock4:\n  jump block6(p)\nblock5:\n  r = iadd p, one\n  store c, r+15\n  jump block6(r)\nblock6(a: i64):\n  jump block7(a)\nblock7(b: i64):\n  z = load.i64 b+8\n  return z\n}}");
            assert_eq!(loads_after_cse(&b, &JOIN_CASES), 1);
            let same = b.replace("store c, r+15", "store c, r+8").replace("block6(a: i64):\n  jump block7(a)\nblock7(b: i64):", "block6(b: i64):");
            assert_eq!(loads_after_cse(&same, &JOIN_CASES), loads);
        }
        for (latch, loads) in [("store t, p+8", 0), ("store t, p+8\n  store t, q", 1), ("store n, p+8\n  store t, p+24", 0)] {
            let b = format!("func @f(i64, i64, i64, i64) -> i64 local {{\nblock0(p: i64, q: i64, c: i64, x: i64):\n  zero = iconst.i64 0\n  brif c, block1, block2\nblock1:\n  store x, p+8\n  jump block3(zero)\nblock2:\n  store c, p+8\n  jump block3(zero)\nblock3(i: i64):\n  n = load.i64 p+8\n  four = iconst.i64 4\n  m = icmp ult i, four\n  brif m, block4, block5\nblock4:\n  one = iconst.i64 1\n  j = iadd i, one\n  t = iadd n, j\n  {latch}\n  jump block3(j)\nblock5:\n  return n\n}}");
            assert_eq!(loads_after_cse(&b, &JOIN_CASES), loads, "{latch}");
        }
        for selects in 0..4 {
            for (arm, loads) in [("", 0), ("store j, s+8", 1)] {
                let mut sel = String::new();
                for k in 0..selects {
                    sel += &format!("  c{k} = icmp ult x, w{k}\n  brif c{k}, block{}(x), block{}(w{k})\nblock{}(w{}: i64):\n", 20 + k, 20 + k, 20 + k, k + 1);
                }
                let b = format!("func @f(i64, i64, i64, i64) -> i64 local {{\n  ss0 = slot 16 align 8\nblock0(p: i64, q: i64, c: i64, x: i64):\n  s = stack_addr ss0\n  zero = iconst.i64 0\n  three = iconst.i64 3\n  store zero, s\n  store three, s+8\n  jump block1(zero)\nblock1(acc: i64):\n  i = load.i64 s\n  e = load.i64 s+8\n  m = icmp ult i, e\n  brif m, block2, block13\nblock2:\n  one = iconst.i64 1\n  j = iadd i, one\n  store j, s\n  jump block3\nblock3:\n  a3 = iadd acc, j\n  jump block4\nblock4:\n  a4 = imul a3, three\n  jump block5\nblock5:\n  a5 = bxor a4, x\n  jump block6\nblock6:\n  a6 = iadd a5, c\n  t6 = icmp ult a6, x\n  brif t6, block7, block8\nblock7:\n  {arm}\n  jump block11(a6)\nblock8:\n  t8 = icmp ult c, a6\n  brif t8, block9, block10\nblock9:\n  jump block11(c)\nblock10:\n  jump block11(zero)\nblock11(w0: i64):\n{sel}  t = iadd acc, w{selects}\n  jump block1(t)\nblock13:\n  return acc\n}}");
                assert_eq!(loads_after_cse(&b, &JOIN_CASES), loads, "sel={selects} arm={arm}");
            }
        }

        // 7. Open loop-header cache isolation, post-loop stale round value, and unwind edge barrier.
        assert_eq!(loads_after_cse("func @f(i64, i64, i64, i64) -> i64 local {\nblock0(p: i64, q: i64, c: i64, x: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  three = iconst.i64 3\n  store three, p+48\n  store c, p+16\n  is_zero = icmp eq c, zero\n  brif is_zero, block5, block1\nblock1:\n  is_one = icmp eq c, one\n  brif is_one, block3, block2\nblock2:\n  f0 = load.i64 p+48\n  fuel = isub f0, one\n  store fuel, p+48\n  more = icmp sgt fuel, zero\n  brif more, block1, block4\nblock3:\n  jump block6\nblock5:\n  store x, p+16\n  jump block4\nblock4:\n  jump block6\nblock6:\n  e = load.i64 p+16\n  return e\n}", &JOIN_CASES), 2);
        loads_after_cse("func @f(i64, i64, i64, i64) -> i64 local {\nblock0(p: i64, q: i64, c: i64, x: i64):\n  zero = iconst.i64 0\n  store zero, p+8\n  jump block1(zero)\nblock1(i: i64):\n  one = iconst.i64 1\n  three = iconst.i64 3\n  j = iadd i, one\n  m = icmp ult i, three\n  brif m, block2, block3\nblock2:\n  store i, p+8\n  jump block1(j)\nblock3:\n  brif c, block4, block5\nblock4:\n  store x, p\n  jump block6\nblock5:\n  jump block6\nblock6:\n  z = load.i64 p+8\n  return z\n}", &JOIN_CASES);
        assert_eq!(loads_after_cse("func @g(i64, i64) local noinline {\nblock0(p: i64, c: i64):\n  store c, p+8\n  brif c, block1, block2\nblock1:\n  call @__forge_test_throw(c)\n  trap 1\nblock2:\n  return\n}\nfunc @f(i64, i64, i64, i64) -> i64 local {\nblock0(p: i64, q: i64, c: i64, x: i64):\n  store x, p+8\n  call @g(p, c)\n  invoke block1, catch block2\nblock1:\n  store x, p+8\n  jump block3\nblock2: cold\n  e = landingpad\n  jump block3\nblock3:\n  z = load.i64 p+8\n  return z\n}", &JOIN_CASES), 1);

        // 8. Header/merge load skips stale predecessor after branch fold.
        let (o1, m1, _) = run_pass_fn("func @f(i64, i64) -> i64 export {\nblock0(p: i64, c: i64):\n  zero = iconst.i64 0\n  brif c, block1, block4\nblock4:\n  jump block3(zero)\nblock1:\n  brif c, block2, block3(zero)\nblock2:\n  return zero\nblock3(i: i64):\n  v = load.i64 p\n  one = iconst.i64 1\n  j = iadd i, one\n  two = iconst.i64 2\n  done = icmp uge j, two\n  brif done, block6, block5\nblock5:\n  store j, p\n  jump block3(j)\nblock6:\n  return v\n}", "f", "cse", crate::OptLevel::O3);
        interp_check(&o1, &m1, "f", &[vec![Val::i64(0), Val::i64(1)]]);
        let (o2, m2, _) = run_pass_fn("func @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(q: i64, c: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  p = stack_addr ss0\n  store c, p\n  brif c, block1, block4\nblock4:\n  store one, p\n  jump block3\nblock1:\n  store c, q\n  brif c, block2, block3\nblock2:\n  return zero\nblock3:\n  v = load.i64 p\n  return v\n}", "f", "cse", crate::OptLevel::O3);
        let f2 = body(&m2, "f");
        assert!(!f2.block_insts(f2.layout[2]).iter().any(|&i| matches!(f2.inst(i), InstData::Load { .. })));
        interp_check(&o2, &m2, "f", &[vec![Val::i64(0), Val::i64(0)], vec![Val::i64(0), Val::i64(1)]]);

        // 9. Partial-word forwarding between i64 and f32 pairs (preserving -0.0 and NaN payload).
        let bits = u64::from((-0.0f32).to_bits()) | (u64::from(0x7fc0_1234u32) << 32);
        let (o1, m1, ch1) = run_pass_fn("func @f(i64) -> f32, f32 export {\n  ss0 = slot 8 align 8\nblock0(w: i64):\n  p = stack_addr ss0\n  store notrap stack w, p\n  a = load.f32 notrap stack p\n  b = load.f32 notrap stack p+4\n  return a, b\n}", "f", "cse", crate::OptLevel::O2);
        assert!(ch1 && !body(&m1, "f").layout_insts().any(|(_, i)| matches!(*body(&m1, "f").inst(i), InstData::Load { .. })));
        interp_check(&o1, &m1, "f", &[vec![Val::i64(bits as i64)]]);
        let (o2, m2, ch2) = run_pass_fn("func @f(f32, f32) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(a: f32, b: f32):\n  p = stack_addr ss0\n  store notrap stack a, p\n  store notrap stack b, p+4\n  w = load.i64 notrap stack p\n  return w\n}", "f", "cse", crate::OptLevel::O2);
        assert!(ch2 && !body(&m2, "f").layout_insts().any(|(_, i)| matches!(*body(&m2, "f").inst(i), InstData::Load { .. })));
        interp_check(&o2, &m2, "f", &[vec![Val::f32(-0.0), Val::f32(f32::from_bits(0x7fc0_1234))]]);
    }

    #[test]
    fn noalias_slots_nonnull_propagation_and_speculative_hoist_soundness() {
        // 1. Late-captured `noalias` Vec header + bounds check (with vs without `noalias`).
        let vec_src = "decl @panic_bounds() import noreturn\ndecl @assign(i64) import\nfunc @f(i64, i64) -> i64 export {\n  noalias_args 0\nblock0(self_p: i64, idx: i64):\n  ptr1 = load.i64 self_p+920\n  len1 = load.i64 self_p+928\n  ok1 = icmp ult idx, len1\n  brif ok1, block1, block_panic1\nblock_panic1:\n  call @panic_bounds()\n  trap 0\nblock1:\n  k6 = iconst.i64 6\n  off = ishl idx, k6\n  elem1 = iadd ptr1, off\n  z = iconst.i32 0\n  store z, elem1+36\n  ptr2 = load.i64 self_p+920\n  len2 = load.i64 self_p+928\n  ok2 = icmp ult idx, len2\n  brif ok2, block2, block_panic2\nblock_panic2:\n  call @panic_bounds()\n  trap 0\nblock2:\n  elem2 = iadd ptr2, off\n  val = load.i64 elem2\n  call @assign(self_p)\n  r = iadd val, len2\n  return r\n}";
        let (_, m, ch) = run_pass_fn(vec_src, "f", "cse", crate::OptLevel::O3);
        let ir = text(&m, "f");
        assert!(ch && count_ops(&ir, "load.i64 v0+920") == 1 && count_ops(&ir, "load.i64 v0+928") == 1 && count_ops(&ir, "icmp ult") == 1);
        let (_, mp, _) = run_pass_fn(&vec_src.replace("  noalias_args 0\n", ""), "f", "cse", crate::OptLevel::O3);
        let irp = text(&mp, "f");
        assert!(count_ops(&irp, "load.i64 v0+920") == 2 && count_ops(&irp, "load.i64 v0+928") == 2 && count_ops(&irp, "icmp ult") == 2);

        // 2. `noalias` len across buffer memset before late capture; 3. loop escape keeps reload; 4. post-loop slot escape drops reload.
        let (_, m, ch) = run_pass_fn("decl @grow(i64) import\nfunc @f(i64, i8) -> i64 export {\n  noalias_args 0\nblock0(self_p: i64, byte: i8):\n  ptr = load.i64 self_p+8\n  len1 = load.i64 self_p+16\n  memset ptr, byte, len1\n  len2 = load.i64 self_p+16\n  brif byte, block1, block2\nblock1:\n  call @grow(self_p)\n  jump block2\nblock2:\n  return len2\n}", "f", "cse", crate::OptLevel::O3);
        assert!(ch && count_ops(&text(&m, "f"), "load.i64 v0+16") == 1);

        let (orig, m, _) = run_pass_fn("func @loop_escape(i64, i64, i64) -> i64 local {\n  noalias_args 0\nblock0(self_p: i64, g: i64, n: i64):\n  jump block1(n)\nblock1(i: i64):\n  ptr = load.i64 g\n  v1 = load.i64 self_p\n  k99 = iconst.i64 99\n  store k99, ptr\n  v2 = load.i64 self_p\n  store self_p, g\n  one = iconst.i64 1\n  next = isub i, one\n  brif next, block1(next), block2\nblock2:\n  return v2\n}\nfunc @main() -> i64 export {\n  ss0 = slot 8 align 8\n  ss1 = slot 8 align 8\n  ss2 = slot 8 align 8\nblock0:\n  p = stack_addr ss0\n  g = stack_addr ss1\n  dummy = stack_addr ss2\n  k7 = iconst.i64 7\n  store k7, p\n  store dummy, g\n  k2 = iconst.i64 2\n  r = call @loop_escape(p, g, k2)\n  return r\n}", "loop_escape", "cse", crate::OptLevel::O3);
        interp_check(&orig, &m, "main", &[vec![]]);
        assert_eq!(count_ops(&text(&m, "loop_escape"), "load.i64 v0"), 2);

        let (_, m, ch) = run_pass_fn("decl @escape(i64) import\nfunc @f(i64, i64) -> i64 export {\n  ss0 = slot 8 align 8\nblock0(q: i64, n: i64):\n  p = stack_addr ss0\n  store n, p\n  jump block1(n)\nblock1(i: i64):\n  x = load.i64 p\n  store x, q\n  y = load.i64 p\n  one = iconst.i64 1\n  next = isub i, one\n  brif next, block1(next), block2\nblock2:\n  call @escape(p)\n  return y\n}", "f", "cse", crate::OptLevel::O3);
        assert!(ch && count_ops(&text(&m, "f"), "load.i64") == 0);

        // 5. Nonnull propagation through deref_args + nonnull back-edge and select back-edge (pos + neg).
        let nn_pos = "func @f(i64, i64) -> i64 export {\n  deref_args 0 8\nblock0(ptr0: i64, end: i64):\n  z = iconst.i64 0\n  jump block1(ptr0, z)\nblock1(ptr: i64, acc: i64):\n  done = icmp eq ptr, end\n  brif done, block3, block2\nblock2:\n  is_null = icmp eq ptr, z\n  brif is_null, block4, block5\nblock5:\n  k8 = iconst.i64 8\n  next_raw = iadd ptr, k8\n  next = nonnull.i64 next_raw\n  nacc = iadd acc, ptr\n  jump block1(next, nacc)\nblock4:\n  trap 1\nblock3:\n  return acc\n}";
        let (_, m, ch) = run_pass_fn(nn_pos, "f", "cse", crate::OptLevel::O2);
        assert!(ch && count_ops(&text(&m, "f"), "icmp eq") == 1);
        let nn_neg = nn_pos.replace("  next = nonnull.i64 next_raw\n", "  next = iadd ptr, k8\n").replace("  next_raw = iadd ptr, k8\n", "");
        let (_, m2, _) = run_pass_fn(&nn_neg, "f", "cse", crate::OptLevel::O2);
        assert_eq!(count_ops(&text(&m2, "f"), "icmp eq"), 2);

        let sel_pos = "func @f(i64, i64) -> i64 export {\n  deref_args 0 64\nblock0(p0: i64, n: i64):\n  k0 = iconst.i64 0\n  k1 = iconst.i64 1\n  k8 = iconst.i64 8\n  jump block1(k0, p0)\nblock1(i: i64, best: i64):\n  off = imul i, k8\n  cand_raw = iadd p0, off\n  cand = nonnull.i64 cand_raw\n  take = icmp ult i, k1\n  sel = select take, cand, best\n  ni = iadd i, k1\n  done = icmp uge ni, n\n  brif done, block2, block1(ni, sel)\nblock2:\n  brif sel, block3, block4\nblock3:\n  return k1\nblock4:\n  return k0\n}";
        let sel_neg = sel_pos.replace("  cand = nonnull.i64 cand_raw\n", "  cand = iconst.i64 0\n");
        for (src, brifs) in [(sel_pos, 1), (sel_neg.as_str(), 2)] {
            let (orig, m, _) = run_pass_fn(src, "f", "cse", crate::OptLevel::O3);
            assert_eq!(count_ops(&text(&m, "f"), "brif "), brifs);
            interp_check(&orig, &m, "f", &[vec![Val::i64(0x1000), Val::i64(1)], vec![Val::i64(0x1000), Val::i64(2)], vec![Val::i64(0x1000), Val::i64(4)]]);
        }

        // 6. Speculatively hoisted `nonnull(p)` via LICM or ifconv must NOT mark `p` nonzero.
        let licm_src = "func @f(i64, i64) -> i64 export {\nblock0(p: i64, n: i64):\n  z = iconst.i64 0\n  jump block1(z, z)\nblock1(i: i64, s: i64):\n  done = icmp uge i, n\n  brif done, block5, block2\nblock2:\n  is_null = icmp eq p, z\n  brif is_null, block3, block4\nblock3:\n  one = iconst.i64 1\n  s1 = iadd s, one\n  jump block6(s1)\nblock4:\n  nn = nonnull.i64 p\n  s2 = iadd s, nn\n  jump block6(s2)\nblock6(sn: i64):\n  one2 = iconst.i64 1\n  ni = iadd i, one2\n  jump block1(ni, sn)\nblock5:\n  return s\n}";
        let (orig, m) = run_passes_fn(licm_src, "f", &["licm", "cse"], crate::OptLevel::O3);
        let licm_cases = [vec![Val::i64(0), Val::i64(3)], vec![Val::i64(5), Val::i64(3)], vec![Val::i64(0), Val::i64(0)]];
        assert_eq!(run_outcome(&orig, orig.decls.func_by_name("f").unwrap(), &licm_cases[0], 500).result, Ok(vec![Val::i64(3)]));
        interp_check(&orig, &m, "f", &licm_cases);
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            interp_check(&orig, &opt(licm_src, level), "f", &licm_cases);
        }

        let ifconv_src = "func @f(i64) -> i64 export {\nblock0(p: i64):\n  z = iconst.i64 0\n  c1 = icmp eq p, z\n  brif c1, block1, block2\nblock1:\n  k7 = iconst.i64 7\n  jump block3(k7)\nblock2:\n  nn = nonnull.i64 p\n  jump block3(nn)\nblock3(a: i64):\n  c2 = icmp eq p, z\n  brif c2, block4, block5\nblock4:\n  k100 = iconst.i64 100\n  r1 = iadd a, k100\n  return r1\nblock5:\n  return a\n}";
        let (orig, m) = run_passes_fn(ifconv_src, "f", &["ifconv", "cse"], crate::OptLevel::O3);
        let if_cases = [vec![Val::i64(0)], vec![Val::i64(5)]];
        assert_eq!(run_outcome(&orig, orig.decls.func_by_name("f").unwrap(), &if_cases[0], 500).result, Ok(vec![Val::i64(107)]));
        interp_check(&orig, &m, "f", &if_cases);
        for level in [crate::OptLevel::O2, crate::OptLevel::O3] {
            interp_check(&orig, &opt(ifconv_src, level), "f", &if_cases);
        }
    }

    #[test]
    fn pure_math_libcalls_and_errnomem_cse_soundness() {
        let cases: &[(&str, &str, usize)] = &[
            ("same block", "decl @tanf(f32) -> f32 import nounwind\nfunc @f(f32, i64) -> f32 export {\n  noalias_args 1\nblock0(x: f32, p: i64):\n  a = call @tanf(x)\n  store notrap a, p\n  b = call @tanf(x)\n  s = fadd a, b\n  return s\n}", 1),
            ("clean diamond", "decl @tanf(f32) -> f32 import nounwind\nfunc @f(f32, i8) -> f32 export {\nblock0(x: f32, c: i8):\n  a = call @tanf(x)\n  brif c, block1, block2\nblock1:\n  k1 = fconst.f32 0x3f800000\n  y1 = fadd a, k1\n  jump block3(y1)\nblock2:\n  jump block3(a)\nblock3(acc: f32):\n  b = call @tanf(x)\n  s = fadd acc, b\n  return s\n}", 1),
            ("intervening call", "decl @tanf(f32) -> f32 import nounwind\ndecl @bar() import nounwind\nfunc @f(f32) -> f32 export {\nblock0(x: f32):\n  a = call @tanf(x)\n  call @bar()\n  b = call @tanf(x)\n  s = fadd a, b\n  return s\n}", 2),
            ("diamond call", "decl @tanf(f32) -> f32 import nounwind\ndecl @bar() import nounwind\nfunc @f(f32, i8) -> f32 export {\nblock0(x: f32, c: i8):\n  a = call @tanf(x)\n  brif c, block1, block2\nblock1:\n  call @bar()\n  jump block2\nblock2:\n  b = call @tanf(x)\n  s = fadd a, b\n  return s\n}", 2),
            ("fence", "decl @tanf(f32) -> f32 import nounwind\nfunc @f(f32) -> f32 export {\nblock0(x: f32):\n  a = call @tanf(x)\n  fence seqcst\n  b = call @tanf(x)\n  s = fadd a, b\n  return s\n}", 2),
            ("errno accessor", "decl @tanf(f32) -> f32 import nounwind\ndecl @__errno_location() -> i64 import nounwind\nfunc @f(f32) -> f32 export {\nblock0(x: f32):\n  ep = call @__errno_location()\n  a = call @tanf(x)\n  z = iconst.i32 0\n  store z, ep\n  b = call @tanf(x)\n  s = fadd a, b\n  return s\n}", 2),
            ("diff args", "decl @tanf(f32) -> f32 import nounwind\nfunc @f(f32, f32) -> f32 export {\nblock0(x: f32, y: f32):\n  a = call @tanf(x)\n  b = call @tanf(y)\n  s = fadd a, b\n  return s\n}", 2),
            ("unwinding", "unwind\ndecl @tanf(f32) -> f32 import\nfunc @f(f32) -> f32 export {\nblock0(x: f32):\n  a = call @tanf(x)\n  b = call @tanf(x)\n  s = fadd a, b\n  return s\n}", 2),
            ("wrong sig", "decl @tanf(f32, f32) -> f32 import nounwind\nfunc @f(f32) -> f32 export {\nblock0(x: f32):\n  a = call @tanf(x, x)\n  b = call @tanf(x, x)\n  s = fadd a, b\n  return s\n}", 2),
        ];
        let count_tanf = |m: &Module| {
            let f = body(m, "f");
            f.layout_insts().filter(|&(_, i)| matches!(*f.inst(i), InstData::Call { callee, .. } if m.decls.func(callee).name == "tanf")).count()
        };
        for &(name, src, expect) in cases {
            let (_, m) = run_passes_fn(src, "f", &["cse", "dce"], crate::OptLevel::O3);
            assert_eq!(count_tanf(&m), expect, "{name}:\n{}", text(&m, "f"));
        }

        // Issue #1275: iter_mut length fold preserves noalias & CSEs tanf.
        let m = opt("decl @tanf(f32) -> f32 import nounwind\nfunc @f(i64) -> f32 export {\n  deref_args 0 32\n  noalias_args 0\nblock0(v: i64):\n  nn0 = nonnull.i64 v\n  c8 = iconst.i64 8\n  c16 = iconst.i64 16\n  c2 = iconst.i64 2\n  p1 = iadd nn0, c8\n  nn1 = nonnull.i64 p1\n  p2 = iadd c16, nn0\n  len_bytes = isub p2, nn1\n  len = ushr len_bytes, c2\n  ok = icmp ugt len, c2\n  brif ok, block2, block1\nblock1:\n  e0 = load.f32 notrap v+24\n  g0 = call @tanf(e0)\n  store notrap g0, v\n  e1 = load.f32 notrap v+24\n  g1 = call @tanf(e1)\n  store notrap g1, v+4\n  s = fadd g0, g1\n  return s\nblock2:\n  z = fconst.f32 0x0\n  return z\n}", crate::OptLevel::O3);
        let f = body(&m, "f");
        assert_eq!(f.layout_insts().filter(|&(_, i)| matches!(f.inst(i), InstData::Load { .. })).count(), 1);
        assert_eq!(count_tanf(&m), 1);
        assert!(!text(&m, "f").contains("isub"));

        // Issue #1286: captured noalias aggregate forwards across tanf (black_box & out_of_line),
        // blocked by opaque call, OOB index, or raw non-noalias errno pointer.
        let bb_src = "decl @tanf(f32) -> f32 import nounwind\nfunc @f(i64, i64) -> f32 export {\n  deref_args 0 648\n  noalias_args 0\n  ss0 = slot 8 align 8\nblock0(s: i64, vi: i64):\n  k640 = iconst.i64 640\n  clk = iadd s, k640\n  sp = stack_addr ss0\n  store notrap stack clk, sp\n  _bb = load.i64 volatile sp\n  k16 = iconst.i64 16\n  lt = icmp ult vi, k16\n  brif lt, block1, block3\nblock1:\n  k40 = iconst.i64 40\n  off = imul vi, k40\n  v = iadd s, off\n  stage = load.i8 notrap v+37\n  brif stage, block2, block3\nblock2:\n  e0 = load.f32 notrap v+32\n  g0 = call @tanf(e0)\n  store notrap g0, v+16\n  e1 = load.f32 notrap v+32\n  g1 = call @tanf(e1)\n  store notrap g1, v+20\n  s0 = fadd g0, g1\n  return s0\nblock3:\n  fz = fconst.f32 0x0\n  return fz\n}";
        let ool = format!("decl @start_out_of_line(i64) import\n{}", bb_src.replace("  k640 = iconst.i64 640\n  clk = iadd s, k640\n  sp = stack_addr ss0\n  store notrap stack clk, sp\n  _bb = load.i64 volatile sp\n", "  call @start_out_of_line(s)\n"));
        let opaque = format!("decl @opaque() import\n{}", bb_src.replace("  store notrap g0, v+16\n", "  store notrap g0, v+16\n  call @opaque()\n"));
        let oob = bb_src.replace("k16 = iconst.i64 16", "k16 = iconst.i64 17");
        for (label, src, expect) in [("bb", bb_src, 1), ("ool", ool.as_str(), 1), ("opaque", opaque.as_str(), 2), ("oob", oob.as_str(), 2)] {
            assert_eq!(count_tanf(&opt(src, crate::OptLevel::O3)), expect, "{label}");
        }
        let m_err = opt("decl @logf(f32) -> f32 import nounwind\nfunc @f(i64, f32) -> i32 export {\nblock0(ep: i64, x: f32):\n  z = iconst.i32 0\n  store z, ep\n  _y = call @logf(x)\n  err = load.i32 ep\n  return err\n}", crate::OptLevel::O3);
        assert_eq!(body(&m_err, "f").layout_insts().filter(|&(_, i)| matches!(body(&m_err, "f").inst(i), InstData::Load { .. })).count(), 1);
    }

    const READER: &str = "decl @seen(T) import\ndecl @panic(T, T) import\nfunc @f(T, T) -> T export {\nblock0(i: T, len: T):\n  zero = iconst.T 0\nGUARD\nblock1:\n  call @seen(i)\n  c0 = icmp ult i, len\n  brif c0, block2, block10\nblock2:\n  one = iconst.T 1\n  i1 = iadd i, one\n  call @seen(i1)\n  c1 = icmp ult i1, len\n  brif c1, block3, block11\nblock3:\n  two = iconst.T 2\n  i2 = iadd i, two\n  call @seen(i2)\n  c2 = icmp ugt len, i2\n  brif c2, block4, block12\nblock4:\n  three = iconst.T 3\n  i3 = iadd i, three\n  call @seen(i3)\n  c3 = icmp ule len, i3\n  brif c3, block13, block5\nblock5:\n  r = iadd i3, len\n  return r\nblock9:\n  return zero\nblock10: cold\n  call @panic(i, len)\n  trap 1\nblock11: cold\n  call @panic(i1, len)\n  trap 1\nblock12: cold\n  call @panic(i2, len)\n  trap 1\nblock13: cold\n  call @panic(i3, len)\n  trap 1\nMORE\n}";

    fn check_blocks(f: &Function) -> Vec<Block> {
        let blocks: Vec<Block> = f.layout.iter().copied()
            .filter(|&b| !f.blocks[b.index()].cold && f.block_insts(b).iter().any(|&i| matches!(f.inst(i), InstData::Call { .. })))
            .collect();
        assert_eq!(blocks.len(), 4, "{f}");
        blocks
    }

    fn check_reader(ty: &str, guard: &str, more: &str, folded: [bool; 4], values: &[i128]) {
        let src = READER.replace("GUARD", guard.trim_end()).replace("MORE", more.trim_end()).replace("T", ty);
        let (orig, m, _) = run_pass_fn(&src, "f", "cse", crate::OptLevel::O3);
        let f = body(&m, "f");
        for (j, (&want, b)) in folded.iter().zip(check_blocks(f)).enumerate() {
            let InstData::Brif { cond, .. } = *f.inst(f.terminator(b).unwrap()) else { panic!("{f}") };
            assert_eq!(iconst_of(f, f.resolve(cond)).map(|(_, k)| k), want.then_some(u128::from(j != 3)), "check {j}\n{f}");
        }
        let id = orig.decls.func_by_name("f").unwrap();
        let ir_ty = body(&orig, "f").value_type(body(&orig, "f").block_params(body(&orig, "f").layout[0])[0]);
        for &a in values {
            for &b in values {
                let args = [Val::new(ir_ty, mask(ir_ty, a as u128)), Val::new(ir_ty, mask(ir_ty, b as u128))];
                let before = run_outcome(&orig, id, &args, 20_000);
                assert!(!before.result.as_ref().is_err_and(|t| t.is_ub()), "{args:?}");
                check_refines(&before, &run_outcome(&m, id, &args, 20_000)).unwrap_or_else(|e| panic!("{e}: {args:?}"));
            }
        }
    }

    fn all_i8() -> Vec<i128> { (-128..128).collect() }

    fn edges(bits: u32) -> Vec<i128> {
        let (max, half) = ((1i128 << bits) - 1, 1i128 << (bits - 1));
        let mut v: Vec<i128> = (0..10).collect();
        for k in 0..6 { v.extend([max - k, half - 1 - k, half + k]); }
        v
    }

    #[test]
    fn index_windows_difference_sum_loop_i128_and_word_coalesce() {
        let order_then = |order: &str, cc: &str, w: u32| {
            format!("  g0 = icmp {order}\n  brif g0, block7, block9\nblock7:\n  d = isub len, i\n  w = iconst.T {w}\n  g1 = icmp {cc} d, w\n  brif g1, block1, block9")
        };
        let i8s = all_i8();
        for (guard, folded) in [
            (order_then("ult i, len", "uge", 4), [true; 4]),
            (order_then("ule i, len", "ugt", 3), [true; 4]),
            (order_then("ugt len, i", "uge", 5), [true; 4]),
            (order_then("ule i, len", "uge", 3), [true, true, true, false]),
            (order_then("ult i, len", "uge", 1), [true, false, false, false]),
            (order_then("ne len, zero", "uge", 4), [false, true, true, true]),
            (order_then("ne i, len", "uge", 4), [false, true, true, true]),
            (order_then("slt i, len", "uge", 4), [false, true, true, true]),
            (order_then("ult i, len", "sge", 4), [true; 4]),
            (order_then("ult i, len", "sgt", 4), [true; 4]),
        ] {
            check_reader("i8", &guard, "", folded, &i8s);
        }
        check_reader("i8", "  d = isub len, i\n  w = iconst.T 4\n  g1 = icmp uge d, w\n  brif g1, block7, block9\nblock7:\n  g0 = icmp ule i, len\n  brif g0, block1, block9", "", [true; 4], &i8s);
        check_reader("i8", "  d = isub len, i\n  w = iconst.T 4\n  g1 = icmp uge d, w\n  g0 = icmp ult i, len\n  g = band g0, g1\n  brif g, block1, block9", "", [true; 4], &i8s);
        for (ty, bits) in [("i32", 32), ("i64", 64)] {
            let es = edges(bits);
            check_reader(ty, &order_then("ult i, len", "uge", 4), "", [true; 4], &es);
            check_reader(ty, &order_then("ne len, zero", "uge", 4), "", [false, true, true, true], &es);
            check_reader(ty, &order_then("ule i, len", "uge", 3), "", [true, true, true, false], &es);
        }

        // Signed check must not use the unsigned window.
        let src_signed = READER.replace("c1 = icmp ult i1, len", "c1 = icmp slt i1, len")
            .replace("GUARD", &order_then("ult i, len", "uge", 4)).replace("MORE", "").replace("T", "i8");
        let (orig, m, _) = run_pass_fn(&src_signed, "f", "cse", crate::OptLevel::O3);
        let f = body(&m, "f");
        let InstData::Brif { cond, .. } = *f.inst(f.terminator(check_blocks(f)[1]).unwrap()) else { panic!() };
        assert_eq!(iconst_of(f, f.resolve(cond)), None);
        let id = orig.decls.func_by_name("f").unwrap();
        for a in i8::MIN..=i8::MAX {
            for b in i8::MIN..=i8::MAX {
                let args = [Val::i8(a), Val::i8(b)];
                check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
            }
        }

        // Sum window requires a non-wrapping sum.
        let then_sum = |sum: &str, cc: &str| format!("  {sum}\n  brif o, block9, block7\nblock7:\n  g = icmp {cc}\n  brif g, block1, block9");
        let checked = |w: u32| format!("w = iconst.T {w}\n  s, o = uadd_overflow i, w");
        let wrapping = "w = iconst.T 4\n  s = iadd i, w\n  o = iconst.i8 0";
        for (guard, folded) in [
            (then_sum(&checked(4), "ule s, len"), [true; 4]),
            (then_sum(&checked(4), "uge len, s"), [true; 4]),
            (then_sum(&checked(3), "ult s, len"), [true; 4]),
            (then_sum(&checked(3), "ule s, len"), [true, true, true, false]),
            ("  w = iconst.T 4\n  s, o = uadd_overflow i, w\n  brif o, block7, block9\nblock7:\n  g = icmp ule s, len\n  brif g, block1, block9".into(), [false; 4]),
            (then_sum(wrapping, "ule s, len"), [false; 4]),
            (then_sum(wrapping, "ult s, len"), [false; 4]),
        ] {
            check_reader("i8", &guard, "", folded, &i8s);
        }
        for first in ["ule i, s", "uge s, w"] {
            check_reader("i8", &format!("  {wrapping}\n  h = icmp {first}\n  brif h, block7, block9\nblock7:\n  g = icmp ule s, len\n  brif g, block1, block9"), "", [true; 4], &i8s);
        }
        for (lim, folded) in [(-5, [true; 4]), (-4, [false; 4])] {
            check_reader("i8", &format!("  lim = iconst.T {lim}\n  g0 = icmp ule len, lim\n  brif g0, block6, block9\nblock6:\n  g1 = icmp ule i, len\n  brif g1, block7, block9\nblock7:\n  w = iconst.T 4\n  s = iadd i, w\n  g = icmp ule s, len\n  brif g, block1, block9"), "", folded, &i8s);
        }
        for (ty, bits) in [("i32", 32), ("i64", 64)] {
            let es = edges(bits);
            check_reader(ty, &then_sum(&checked(4), "ule s, len"), "", [true; 4], &es);
            check_reader(ty, &then_sum(wrapping, "ule s, len"), "", [false; 4], &es);
        }

        // Loop keeping 4 bytes in room (steps 4, 3, 5).
        for (step, folded) in [(4, [true; 4]), (3, [true; 4]), (5, [false, true, true, true])] {
            let src = READER
                .replace("block0(i: T, len: T):\n  zero = iconst.T 0\nGUARD", "block0(len: T, unused: T):\n  zero = iconst.T 0\n  jump block6(zero)")
                .replace("  r = iadd i3, len\n  return r", &format!("  step = iconst.T {step}\n  n = iadd i, step\n  jump block6(n)"))
                .replace("MORE", "block6(i: T):\n  d = isub len, i\n  w = iconst.T 4\n  g = icmp uge d, w\n  brif g, block1, block9")
                .replace("block9:\n  return zero", "block9:\n  return unused")
                .replace("T", "i8");
            let (orig, m, _) = run_pass_fn(&src, "f", "cse", crate::OptLevel::O3);
            let f = body(&m, "f");
            for (j, (&want, b)) in folded.iter().zip(check_blocks(f)).enumerate() {
                let InstData::Brif { cond, .. } = *f.inst(f.terminator(b).unwrap()) else { panic!() };
                assert_eq!(iconst_of(f, f.resolve(cond)).map(|(_, k)| k), want.then_some(u128::from(j != 3)));
            }
            let id = orig.decls.func_by_name("f").unwrap();
            for len in i8::MIN..=i8::MAX {
                let args = [Val::i8(len), Val::i8(7)];
                let before = run_outcome(&orig, id, &args, 100_000);
                assert!(!matches!(before.result, Err(forge_interp::Trap::StepLimit)));
                check_refines(&before, &run_outcome(&m, id, &args, 100_000)).unwrap();
            }
        }

        // i128 `-1` offset and checked-sum wrap soundness.
        let mut e128: Vec<i128> = (0..10).collect();
        for k in 0..4 { e128.extend([-1 - k, i128::MAX - k, i128::MIN + k]); }
        let check_i128 = |src: &str| {
            let (orig, m, _) = run_pass_fn(src, "f", "cse", crate::OptLevel::O3);
            let id = orig.decls.func_by_name("f").unwrap();
            for &a in &e128 {
                for &b in &e128 {
                    let args = [Val::i128(a), Val::i128(b)];
                    check_refines(&run_outcome(&orig, id, &args, 1000), &run_outcome(&m, id, &args, 1000)).unwrap();
                }
            }
            m
        };
        for minus_one in ["m = iconst.i128 -1\n  x = iadd i, m", "m = iconst.i128 1\n  x = isub i, m"] {
            let m = check_i128(&format!("func @f(i128, i128) -> i8, i8, i8 export {{\nblock0(i: i128, len: i128):\n  zero = iconst.i8 0\n  g0 = icmp ult i, len\n  brif g0, block1, block9\nblock1:\n  d = isub len, i\n  four = iconst.i128 4\n  g1 = icmp uge d, four\n  brif g1, block2, block9\nblock2:\n  three = iconst.i128 3\n  x3 = iadd i, three\n  ok = icmp ult x3, len\n  {minus_one}\n  lt = icmp ult x, len\n  ge = icmp uge x, len\n  return ok, lt, ge\nblock9: cold\n  return zero, zero, zero\n}}"));
            let f = body(&m, "f");
            let ret = f.layout.iter().filter(|&&b| !f.blocks[b.index()].cold).filter_map(|&b| f.terminator(b)).find(|&t| matches!(f.inst(t), InstData::Return { .. })).unwrap();
            assert_eq!(f.inst_args(ret).iter().map(|&v| iconst_of(f, f.resolve(v)).map(|(_, k)| k)).collect::<Vec<_>>(), [Some(1), None, None]);
            assert_eq!(run_outcome(&m, m.decls.func_by_name("f").unwrap(), &[Val::i128(0), Val::i128(4)], 1000).result.unwrap(), [Val::i8(1), Val::i8(0), Val::i8(1)]);
        }
        for sum in ["s, o = uadd_overflow i, m", "s, o = uadd_overflow m, i"] {
            for chk in ["ult s, len", "ugt len, s"] {
                check_i128(&format!("func @f(i128, i128) -> i8 export {{\nblock0(i: i128, len: i128):\n  zero = iconst.i8 0\n  m = iconst.i128 -1\n  {sum}\n  g = icmp {chk}\n  brif o, block9, block1\nblock1:\n  brif g, block2, block9\nblock2:\n  c = icmp ult i, len\n  return c\nblock9:\n  return zero\n}}"));
            }
        }

        // End-to-end O3: 4 proved byte checks coalesce into one i32 load.
        let (mut bdy, mut cold) = (String::new(), String::new());
        for j in 0..4 {
            let idx = if j == 0 { "i".to_string() } else { format!("i{j}") };
            if j > 0 { bdy += &format!("  k{j} = iconst.i64 {j}\n  i{j} = iadd i, k{j}\n"); }
            bdy += &format!("  c{j} = icmp ult {idx}, len\n  brif c{j}, block{}, block{}\nblock{}:\n  a{j} = iadd p, {idx}\n  b{j} = load.i8 notrap aligned a{j}\n  e{j} = uext.i32 b{j}\n", 10 + j, 20 + j, 10 + j);
            cold += &format!("block{}: cold\n  call @panic({idx}, len)\n  trap 1\n", 20 + j);
        }
        let wsrc = format!(
            "decl @panic(i64, i64) import\nfunc @read(i64, i64, i64) -> i32 export {{\nblock0(p: i64, len: i64, i: i64):\n  zero = iconst.i32 0\n  g0 = icmp ult i, len\n  brif g0, block1, block9\nblock1:\n  d = isub len, i\n  four = iconst.i64 4\n  g1 = icmp uge d, four\n  brif g1, block2, block9\nblock2:\n{bdy}  s8 = iconst.i32 8\n  s16 = iconst.i32 16\n  s24 = iconst.i32 24\n  h1 = ishl e1, s8\n  h2 = ishl e2, s16\n  h3 = ishl e3, s24\n  o1 = bor e0, h1\n  o2 = bor o1, h2\n  w = bor o2, h3\n  return w\nblock9:\n  return zero\n{cold}}}\nfunc @drive(i64, i64) -> i32 export {{\n  ss0 = slot 8 align 8\nblock0(i: i64, len: i64):\n  p = stack_addr ss0\n  bytes = iconst.i64 {}\n  store bytes, p\n  r = call @read(p, len, i)\n  return r\n}}",
            0x0807_0605_0403_0201u64
        );
        let orig = parse(&wsrc);
        let m = opt(&wsrc, crate::OptLevel::O3);
        let insts: Vec<InstData> = body(&m, "read").layout_insts().map(|(_, i)| *body(&m, "read").inst(i)).collect();
        assert!(!insts.iter().any(|d| matches!(d, InstData::Call { .. })));
        assert_eq!(insts.iter().filter(|d| matches!(d, InstData::Load { .. })).count(), 1);
        assert!(insts.iter().any(|d| matches!(d, InstData::Load { ty: Type::I32, .. })));
        let drive = orig.decls.func_by_name("drive").unwrap();
        for i in (0..10u64).chain((0..4).map(|k| u64::MAX - k)) {
            for len in 0..=8u64 {
                let args = [Val::u64(i), Val::u64(len)];
                let before = run_outcome(&orig, drive, &args, 1000);
                assert!(!before.result.as_ref().is_err_and(|t| t.is_ub()));
                check_refines(&before, &run_outcome(&m, drive, &args, 1000)).unwrap();
            }
        }
    }
}
