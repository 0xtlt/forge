//! Store-to-load forwarding from one trip of a loop to the next
//! (`carry_store`).
//!
//! ```text
//! p:  store x0, row                      p:  store x0, row
//!     jump h(0)                              jump h(0, x0)
//! h(i):                                  h(i, c):
//!     ...                                    ...
//!     c = load row + 4 * i                   (the load is gone)
//!     y = f(c, ...)                          y = f(c, ...)
//!     store y, row + 4 * (i + 1)             store y, row + 4 * (i + 1)
//!     jump h(i + 1)                          jump h(i + 1, y)
//! ```
//! A loop that reads the element its previous trip wrote (the 2-row
//! Wagner-Fischer DP `cur[i + 1] = min(prev[i + 1] + 1, cur[i] + 1, ...)`,
//! prefix sums `out[i] = out[i - 1] + a[i]`, linear recurrences over an
//! array) carries the value through memory: every trip waits for the store
//! of the previous one to forward to its load, on the path that goes from
//! trip to trip. The value is passed in a new header parameter instead, and
//! the load goes.
//!
//! The load `L` and the store `S` qualify when:
//! * the loop has one preheader (its only predecessor outside the loop)
//!   and one latch;
//! * `S` is the only instruction of the loop that may write memory (no
//!   call, no other store, no atomic or fence), and its block dominates
//!   the latch: every trip that goes on to the next one ran it;
//! * `L` never runs after `S` in a trip: `L`'s block cannot be reached
//!   from `S`'s without going round the loop (or is it, `L` first), and
//!   both are in no inner loop;
//! * as sums of `coefficient * value` and a constant (through `iadd`,
//!   `isub`, `ishl`/`imul` by constants and `nonnull`, wrapping like the
//!   addresses), the address of `L` with the header's parameters replaced by
//!   what the latch passes them is the address of `S`, and both have the
//!   same type: what `L` reads in a trip is what `S` wrote in the one
//!   before, and nothing wrote it since;
//! * on the way in, the location `L` reads on the first trip was last
//!   stored or loaded, with the same type, in the preheader (or in a chain
//!   of single predecessors above it) with nothing that may write it in
//!   between: that value is the parameter's first. No load is added where
//!   the program had none.
//!
//! Addresses only made of values defined before the loop and the header's
//! parameters are compared, so both sides are evaluated with the same
//! values for every trip.

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;
use crate::util::*;

/// Terms of an address sum.
const MAX_TERMS: usize = 6;
/// Instructions an address is followed through.
pub(crate) const MAX_WALK: u32 = 32;
/// Single-predecessor blocks above the preheader searched for the first
/// value.
const MAX_UP: usize = 4;

/// `sum(coef * atom) + k`, wrapping at 64 bits (the values are at most 64
/// bits wide and every operation followed wraps the same way at their
/// width).
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub(crate) struct Lin {
    pub(crate) terms: SmallVec<[(Value, u64); MAX_TERMS]>,
    pub(crate) k: u64,
}

impl Lin {
    pub(crate) fn atom(v: Value) -> Lin {
        let mut l = Lin::default();
        l.terms.push((v, 1));
        l
    }

    pub(crate) fn add_scaled(&mut self, o: &Lin, scale: u64) -> Option<()> {
        for &(v, c) in &o.terms {
            let c = c.wrapping_mul(scale);
            match self.terms.iter().position(|t| t.0 == v) {
                Some(p) => {
                    self.terms[p].1 = self.terms[p].1.wrapping_add(c);
                    if self.terms[p].1 == 0 {
                        self.terms.remove(p);
                    }
                }
                None if c != 0 => {
                    if self.terms.len() == MAX_TERMS {
                        return None;
                    }
                    self.terms.push((v, c));
                }
                None => {}
            }
        }
        self.k = self.k.wrapping_add(o.k.wrapping_mul(scale));
        Some(())
    }

    pub(crate) fn scaled(&self, scale: u64) -> Lin {
        let mut l = Lin::default();
        l.add_scaled(self, scale).expect("scaling keeps the terms");
        l
    }

    pub(crate) fn sorted(mut self) -> Lin {
        self.terms.sort_unstable_by_key(|t| t.0);
        self
    }
}

/// `v` as a [`Lin`], down to the values no followed operation computes.
/// `None` when the walk is too long or a term too many.
pub(crate) fn lin(f: &Function, v: Value, budget: &mut u32) -> Option<Lin> {
    let v = f.resolve(v);
    if let Some((ty, bits)) = iconst_of(f, v) {
        return Some(Lin { terms: SmallVec::new(), k: sext(ty, bits) as u64 });
    }
    *budget = budget.checked_sub(1)?;
    // The amount is taken modulo the width: only a smaller one multiplies.
    let bits = u128::from(f.value_type(v).bits().min(64));
    let shift = |f: &Function, s: Value| iconst_of(f, s).map(|(_, s)| s).filter(|&s| s < bits);
    match f.value_inst_data(v) {
        Some(&InstData::Binary { op: BinaryOp::Iadd, args: [a, b] }) => {
            let mut l = lin(f, a, budget)?;
            l.add_scaled(&lin(f, b, budget)?, 1)?;
            Some(l)
        }
        Some(&InstData::Binary { op: BinaryOp::Isub, args: [a, b] }) => {
            let mut l = lin(f, a, budget)?;
            l.add_scaled(&lin(f, b, budget)?, u64::MAX)?;
            Some(l)
        }
        Some(&InstData::Binary { op: BinaryOp::Ishl, args: [a, s] }) if shift(f, s).is_some() => {
            Some(lin(f, a, budget)?.scaled(1u64 << shift(f, s)?))
        }
        Some(&InstData::Binary { op: BinaryOp::Imul, args: [a, b] }) => match (iconst_of(f, a), iconst_of(f, b)) {
            (_, Some((ty, c))) => Some(lin(f, a, budget)?.scaled(sext(ty, c) as u64)),
            (Some((ty, c)), _) => Some(lin(f, b, budget)?.scaled(sext(ty, c) as u64)),
            _ => Some(Lin::atom(v)),
        },
        Some(&InstData::Unary { op: UnaryOp::NonNull, arg, .. }) => lin(f, arg, budget),
        _ => Some(Lin::atom(v)),
    }
}

fn addr_lin(f: &Function, addr: Value, offset: i32) -> Option<Lin> {
    // The sums wrap at 64 bits, as 64-bit addresses do.
    if f.value_type(addr) != Type::I64 {
        return None;
    }
    let mut budget = MAX_WALK;
    let mut l = lin(f, addr, &mut budget)?;
    l.k = l.k.wrapping_add(i64::from(offset) as u64);
    Some(l.sorted())
}

/// `l` with each parameter of `h` replaced by `args`, the values an edge
/// passes them.
fn substitute(f: &Function, l: &Lin, h: Block, args: &[Value]) -> Option<Lin> {
    let mut out = Lin { terms: SmallVec::new(), k: l.k };
    for &(v, c) in &l.terms {
        match f.value_def(v) {
            ValueDef::Param(b, n) if b == h => {
                let mut budget = MAX_WALK;
                out.add_scaled(&lin(f, *args.get(n as usize)?, &mut budget)?, c)?;
            }
            _ => out.add_scaled(&Lin::atom(v), c)?,
        }
    }
    Some(out.sorted())
}

/// Whether two accesses of `sa` and `sb` bytes at `a` and `b` are apart:
/// same terms, constants at least the larger size away (both ways round).
fn apart(a: &Lin, sa: u64, b: &Lin, sb: u64) -> bool {
    a.terms == b.terms && {
        let d = b.k.wrapping_sub(a.k);
        d >= sa && d.wrapping_neg() >= sb
    }
}

pub fn run(f: &mut Function, _cx: &PassCtx) -> bool {
    if !may_have_loops(f) {
        return false;
    }
    let mut changed = false;
    // One forwarding a round: each changes the loop it is in.
    for _ in 0..8 {
        match plan(f) {
            Some(p) => {
                apply(f, &p);
                changed = true;
            }
            None => break,
        }
    }
    changed
}

struct Plan {
    header: Block,
    ty: Type,
    /// The edges into the header that pass the first value, and that value.
    entry: SmallVec<[(Inst, usize); 2]>,
    first: Value,
    /// The latch's edges into the header, and the value they pass.
    back: SmallVec<[(Inst, usize); 2]>,
    stored: Value,
    loads: SmallVec<[(Block, Inst); 2]>,
}

fn plan(f: &Function) -> Option<Plan> {
    let ana = analyses_loops(f);
    let (cfg, dt, li) = (&ana.cfg, ana.dt(), ana.li());
    let mut iblock: Option<Vec<Block>> = None;
    let mut in_loop = BitSet::new(f.blocks.len());
    let mut after = BitSet::new(f.blocks.len());
    let mut work: Vec<Block> = Vec::new();
    for (li_idx, l) in li.loops.iter().enumerate() {
        let h = l.header;
        let own = |b: Block| li.block_loop[b.index()] == Some(li_idx as u32);
        in_loop.clear();
        for &b in &l.blocks {
            in_loop.insert(b.index());
        }
        // One preheader and one latch, and no other way in.
        let (mut ph, mut latch, mut other) = (None, None, false);
        for &p in cfg.preds(h) {
            let slot = if in_loop.contains(p.index()) { &mut latch } else { &mut ph };
            other |= !dt.is_reachable(p) || slot.is_some_and(|q| q != p);
            *slot = Some(p);
        }
        let (Some(ph), Some(latch), false) = (ph, latch, other) else { continue };
        // The only write of the loop.
        let mut store: Option<(Block, Inst)> = None;
        let mut clean = true;
        'blocks: for &b in &l.blocks {
            for &i in f.block_insts(b) {
                let d = f.inst(i);
                match *d {
                    InstData::Store { flags, .. } if !flags.contains(MemFlags::VOLATILE) && store.is_none() => store = Some((b, i)),
                    _ if d.writes_memory() || d.is_sync_barrier() || matches!(d, InstData::AtomicLoad { .. }) => {
                        clean = false;
                        break 'blocks;
                    }
                    _ => {}
                }
            }
        }
        let Some((sb, si)) = store.filter(|_| clean) else { continue };
        // In no inner loop, and run by every trip that goes on.
        if !own(sb) || !dt.dominates(sb, latch) {
            continue;
        }
        let InstData::Store { value, addr, offset, .. } = *f.inst(si) else { unreachable!() };
        let ty = f.value_type(value);
        if !(ty.is_int() && ty.bits() <= 64 || ty.is_float()) {
            continue;
        }
        let iblock = iblock.get_or_insert_with(|| inst_blocks(f));
        let invariant_or_param = |v: Value| match f.value_def(v) {
            ValueDef::Param(b, _) => b == h || !in_loop.contains(b.index()),
            ValueDef::Result(i, _) => iblock.get(i.index()).is_some_and(|b| b.is_valid() && !in_loop.contains(b.index())),
            ValueDef::Alias(_) => false,
        };
        let Some(sl) = addr_lin(f, addr, offset).filter(|s| s.terms.iter().all(|t| invariant_or_param(t.0))) else { continue };
        let Some(lt) = f.terminator(latch) else { continue };
        let back: SmallVec<[(Inst, usize); 2]> = (0..num_edges(f, lt)).filter(|&e| edge(f, lt, e).block == h).map(|e| (lt, e)).collect();
        let Some(&(_, e0)) = back.first() else { continue };
        let latch_args: SmallVec<[Value; 8]> = f.list(edge(f, lt, e0).args).iter().copied().collect();
        if back.iter().any(|&(t, e)| f.list(edge(f, t, e).args) != &latch_args[..]) {
            continue;
        }
        // The blocks a trip can reach after the store without going round:
        // a load there may run after it in the same trip.
        after.clear();
        work.clear();
        work.extend(cfg.succs(sb).iter().copied());
        while let Some(b) = work.pop() {
            if b != h && in_loop.contains(b.index()) && after.insert(b.index()) {
                work.extend(cfg.succs(b).iter().copied());
            }
        }
        // Loads before the store in the trip, of the location the store
        // writes for the next one.
        let mut loads: SmallVec<[(Block, Inst); 2]> = SmallVec::new();
        let mut al: Option<Lin> = None;
        for &b in &l.blocks {
            if !own(b) || after.contains(b.index()) {
                continue;
            }
            for &i in f.block_insts(b) {
                if i == si {
                    break;
                }
                let InstData::Load { ty: lty, flags, addr, offset } = *f.inst(i) else { continue };
                if lty != ty || flags.contains(MemFlags::VOLATILE) {
                    continue;
                }
                let Some(ll) = addr_lin(f, addr, offset).filter(|x| x.terms.iter().all(|t| invariant_or_param(t.0))) else { continue };
                if al.as_ref().is_some_and(|a| *a != ll) {
                    continue;
                }
                if substitute(f, &ll, h, &latch_args).is_some_and(|next| next == sl) {
                    al = Some(ll);
                    loads.push((b, i));
                }
            }
        }
        let Some(al) = al else { continue };
        // The first trip's location, and what the way in last left there.
        let Some(pt) = f.terminator(ph) else { continue };
        if !matches!(f.inst(pt), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            continue;
        }
        let entry: SmallVec<[(Inst, usize); 2]> = (0..num_edges(f, pt)).filter(|&e| edge(f, pt, e).block == h).map(|e| (pt, e)).collect();
        let Some(&(_, pe0)) = entry.first() else { continue };
        let entry_args: SmallVec<[Value; 8]> = f.list(edge(f, pt, pe0).args).iter().copied().collect();
        if entry.iter().any(|&(t, e)| f.list(edge(f, t, e).args) != &entry_args[..]) {
            continue;
        }
        let Some(want) = substitute(f, &al, h, &entry_args) else { continue };
        let Some(first) = first_value(f, cfg, ph, &want, ty) else { continue };
        return Some(Plan { header: h, ty, entry, first, back, stored: f.resolve(value), loads });
    }
    None
}

/// The value the location `want` (of type `ty`) holds at the end of `b`:
/// the last store or load of it, with nothing that may write it after.
fn first_value(f: &Function, cfg: &forge_ir::analysis::Cfg, mut b: Block, want: &Lin, ty: Type) -> Option<Value> {
    let size = u64::from(ty.bytes());
    let mut want = want.clone();
    for up in 0..=MAX_UP {
        for &i in f.block_insts(b).iter().rev() {
            match *f.inst(i) {
                InstData::Store { flags, value, addr, offset } => {
                    let a = addr_lin(f, addr, offset)?;
                    let vty = f.value_type(value);
                    if a == want && vty == ty && !flags.contains(MemFlags::VOLATILE) {
                        return Some(f.resolve(value));
                    }
                    if !apart(&a, u64::from(vty.bytes()), &want, size) {
                        return None;
                    }
                }
                InstData::Load { ty: lty, flags, addr, offset } => {
                    if lty == ty && !flags.contains(MemFlags::VOLATILE) && addr_lin(f, addr, offset).is_some_and(|a| a == want) {
                        return Some(f.resolve(f.first_result(i)));
                    }
                }
                ref d if d.writes_memory() || d.is_sync_barrier() || matches!(d, InstData::AtomicLoad { .. }) => return None,
                _ => {}
            }
        }
        // Up through a single predecessor. There the location is a sum of
        // what it passes for this block's parameters: a block that only
        // forwards them (a preheader made for the loop) hides nothing.
        if up == MAX_UP {
            break;
        }
        let [p] = cfg.preds(b) else { return None };
        let t = f.terminator(*p)?;
        if !matches!(f.inst(t), InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. }) {
            return None;
        }
        let mut edges = (0..num_edges(f, t)).map(|e| edge(f, t, e)).filter(|c| c.block == b);
        let args = f.list(edges.next()?.args);
        if edges.any(|c| f.list(c.args) != args) {
            return None;
        }
        want = substitute(f, &want, b, args)?;
        b = *p;
    }
    None
}

fn apply(f: &mut Function, p: &Plan) {
    let c = f.append_block_param(p.header, p.ty);
    for &(t, e) in &p.entry {
        append_edge_args(f, t, e, &[p.first]);
    }
    for &(t, e) in &p.back {
        append_edge_args(f, t, e, &[p.stored]);
    }
    for &(b, i) in &p.loads {
        let r = f.first_result(i);
        f.replace_uses(r, c);
        f.blocks[b.index()].insts.retain(|&x| x != i);
    }
    f.resolve_all_aliases();
}
