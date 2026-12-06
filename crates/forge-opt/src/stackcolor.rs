//! Stack coloring: slots whose live ranges never meet share storage (docs/architecture.md, "Stack slot lifetimes").

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

/// 64-bit words the per-block liveness sets and the conflict matrix may take together (8 MiB).
const MEM_WORDS: usize = 1 << 20;
/// Bit-set word operations one function may spend; past it the remaining slots keep their own storage.
const WORK_WORDS: u64 = 1 << 27;

/// Rounds of the provenance fixed point before the function keeps its slots.
const MAX_ROUNDS: usize = 64;

const NO_IDX: u32 = u32::MAX;

// Provenance lattice: BOTTOM < CONST < (a slot | OPAQUE) < MULTI; a value below MULTI that is not a constant is a slot index.
const BOTTOM: u32 = u32::MAX;
const CONST: u32 = u32::MAX - 1;
const OPAQUE: u32 = u32::MAX - 2;
const MULTI: u32 = u32::MAX - 3;

#[inline]
fn is_slot(s: u32) -> bool {
    s < MULTI
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let colored = color(f, cx);
    let mut emptied = false;
    for bi in 0..f.layout.len() {
        let insts = f.block_insts(f.layout[bi]);
        emptied |= insts.len() > 1 && insts[..insts.len() - 1].iter().all(|&i| f.inst(i).is_lifetime_marker());
    }
    if !crate::util::strip_lifetime_markers(f) {
        return colored;
    }
    // Blocks that only held markers are plain jumps now: let them be bypassed as before.
    if emptied && f.layout.len() >= 2 {
        crate::cfg_simplify::run(f, cx);
    }
    true
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ev {
    Read(u32),
    Write(u32, bool),
    Start(u32),
    End(u32),
    Addr(u32),
    Observe(u32),
    Unknown,
}

#[inline]
fn set(w: &mut [u64], i: u32) {
    w[i as usize / 64] |= 1 << (i % 64);
}

#[inline]
fn clear(w: &mut [u64], i: u32) {
    w[i as usize / 64] &= !(1 << (i % 64));
}

#[inline]
fn has(w: &[u64], i: u32) -> bool {
    w[i as usize / 64] >> (i % 64) & 1 != 0
}

fn or_into(dst: &mut [u64], src: &[u64]) -> bool {
    let mut changed = false;
    for (d, &s) in dst.iter_mut().zip(src) {
        let n = *d | s;
        changed |= n != *d;
        *d = n;
    }
    changed
}

/// Least upper bound of two provenances (a select or a block parameter).
fn join(a: u32, b: u32) -> u32 {
    match (a, b) {
        (BOTTOM, x) | (x, BOTTOM) => x,
        (x, y) if x == y => x,
        // A constant is null or dangling: an access through it is undefined, so it adds no object.
        (CONST, x) | (x, CONST) => x,
        _ => MULTI,
    }
}

/// Provenance of `a + b` (also `band`/`bor`): a pointer plus an integer stays in the pointer's object.
fn arith(a: u32, b: u32) -> u32 {
    match (a, b) {
        (MULTI, _) | (_, MULTI) => MULTI,
        (x, y) if is_slot(x) && is_slot(y) => {
            if x == y {
                x
            } else {
                MULTI
            }
        }
        (x, _) | (_, x) if is_slot(x) => x,
        (OPAQUE, _) | (_, OPAQUE) => OPAQUE,
        (CONST, _) | (_, CONST) => CONST,
        _ => BOTTOM,
    }
}

/// Provenance of `a - b`: a pointer minus an integer, or the distance between two addresses of one slot.
fn difference(a: u32, b: u32) -> u32 {
    match (a, b) {
        (MULTI, _) | (_, MULTI) => MULTI,
        (x, y) if is_slot(x) && x == y => OPAQUE,
        (x, y) if is_slot(x) && is_slot(y) => MULTI,
        (x, _) if is_slot(x) => x,
        (_, y) if is_slot(y) => OPAQUE,
        (x, y) => arith(x, y),
    }
}

/// Pointer provenance on the lattice above, and the slots whose address escapes.
struct Provenance {
    src: Vec<u32>,
    off: Vec<Option<i64>>,
    escaped: Vec<bool>,
    /// (block parameter, argument) for every edge out of a reachable block, sorted by parameter.
    phis: Vec<(Value, Value)>,
    entry: Option<Block>,
}

impl Provenance {
    fn escape(&mut self, s: u32) {
        if is_slot(s) {
            self.escaped[s as usize] = true;
        }
    }

    fn of(&self, f: &Function, v: Value) -> u32 {
        self.src[f.resolve(v).index()]
    }

    fn offset(&self, f: &Function, v: Value) -> Option<i64> {
        self.off[f.resolve(v).index()]
    }

    fn define(&mut self, v: Value, s: u32, off: Option<i64>) -> bool {
        let i = v.index();
        let changed = self.src[i] != s || self.off[i] != off;
        self.src[i] = s;
        self.off[i] = off;
        changed
    }

    /// The join of `vals`, with their common offset when all are in one slot; with `esc`, a MULTI result escapes their slots.
    fn merge(&mut self, f: &Function, vals: impl Iterator<Item = Value> + Clone, esc: bool) -> (u32, Option<i64>) {
        let mut s = BOTTOM;
        let mut off: Option<Option<i64>> = None;
        for v in vals.clone() {
            let (vs, vo) = (self.of(f, v), self.offset(f, v));
            s = join(s, vs);
            if vs != BOTTOM {
                let o = if is_slot(vs) { vo } else { None };
                off = Some(match off {
                    None => o,
                    Some(p) if p == o => p,
                    Some(_) => None,
                });
            }
        }
        if esc && s == MULTI {
            for v in vals {
                self.escape(self.of(f, v));
            }
        }
        (s, if is_slot(s) { off.flatten() } else { None })
    }

    /// `None` when the fixed point is not reached within [`MAX_ROUNDS`] (a difference of one slot's addresses is not monotone).
    fn compute(f: &Function, cx: &PassCtx, rpo: &[Block]) -> Option<Self> {
        let mut p = Provenance {
            src: vec![BOTTOM; f.values.len()],
            off: vec![None; f.values.len()],
            escaped: vec![false; f.slots.len()],
            phis: Vec::new(),
            entry: rpo.first().copied(),
        };
        if let Some(e) = p.entry {
            for &q in f.block_params(e) {
                p.src[q.index()] = OPAQUE;
            }
        }
        for &b in rpo {
            for &i in f.block_insts(b) {
                let seed = match *f.inst(i) {
                    InstData::Iconst { .. } | InstData::Fconst { .. } | InstData::Vconst { .. } => CONST,
                    InstData::StackAddr { .. }
                    | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor, .. }
                    | InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. }
                    | InstData::Select { .. } => continue,
                    _ => OPAQUE,
                };
                for r in f.inst_results(i) {
                    p.src[r.index()] = seed;
                }
            }
            if let Some(t) = f.terminator(b) {
                let phis = &mut p.phis;
                f.for_each_dest(t, |bc| phis.extend(f.block_params(bc.block).iter().copied().zip(f.list(bc.args).iter().copied())));
            }
        }
        p.phis.sort_unstable_by_key(|&(q, _)| q.index());
        for round in 0.. {
            if round == MAX_ROUNDS {
                return None;
            }
            let mut changed = false;
            for &b in rpo {
                changed |= p.params(f, b, false);
                for &i in f.block_insts(b) {
                    changed |= p.step(f, i, false);
                }
            }
            if !changed {
                break;
            }
        }
        for &b in rpo {
            p.params(f, b, true);
            for &i in f.block_insts(b) {
                p.step(f, i, true);
                p.uses(f, cx, i);
            }
        }
        Some(p)
    }

    /// Recomputes the parameters of `b` from every reachable edge into it.
    fn params(&mut self, f: &Function, b: Block, esc: bool) -> bool {
        if Some(b) == self.entry {
            return false;
        }
        let mut changed = false;
        for &q in f.block_params(b) {
            let lo = self.phis.partition_point(|&(x, _)| x.index() < q.index());
            let hi = lo + self.phis[lo..].partition_point(|&(x, _)| x == q);
            let phis = std::mem::take(&mut self.phis);
            let (s, off) = self.merge(f, phis[lo..hi].iter().map(|&(_, a)| a), esc);
            self.phis = phis;
            changed |= self.define(q, s, off);
        }
        changed
    }

    fn step(&mut self, f: &Function, i: Inst, esc: bool) -> bool {
        let konst = |v: Value| match f.value_inst_data(v) {
            Some(&InstData::Iconst { imm, .. }) => Some(imm),
            _ => None,
        };
        match *f.inst(i) {
            InstData::StackAddr { slot, offset } => self.define(f.first_result(i), slot.index() as u32, Some(offset.into())),
            InstData::Binary { op, args: [a, b] } if matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor) => {
                let (sa, sb) = (self.of(f, a), self.of(f, b));
                let s = if op == BinaryOp::Isub { difference(sa, sb) } else { arith(sa, sb) };
                if esc && (s == MULTI || (op == BinaryOp::Isub && !is_slot(sa))) {
                    self.escape(sa);
                    self.escape(sb);
                }
                let off = match op {
                    BinaryOp::Iadd if is_slot(sa) && !is_slot(sb) => self.offset(f, a).zip(konst(b)).and_then(|(o, k)| o.checked_add(k)),
                    BinaryOp::Iadd if is_slot(sb) && !is_slot(sa) => self.offset(f, b).zip(konst(a)).and_then(|(o, k)| o.checked_add(k)),
                    BinaryOp::Isub if is_slot(sa) && !is_slot(sb) => self.offset(f, a).zip(konst(b)).and_then(|(o, k)| o.checked_sub(k)),
                    _ => None,
                };
                self.define(f.first_result(i), s, if is_slot(s) { off } else { None })
            }
            InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, arg, .. } => {
                let (s, off) = (self.of(f, arg), self.offset(f, arg));
                self.define(f.first_result(i), s, off)
            }
            InstData::Select { args: [a, b], .. } => {
                let (s, off) = self.merge(f, [a, b].into_iter(), esc);
                self.define(f.first_result(i), s, off)
            }
            _ => false,
        }
    }

    /// Escapes the slots that `i` uses as something else than an address it accesses or carries.
    fn uses(&mut self, f: &Function, cx: &PassCtx, i: Inst) {
        let d = *f.inst(i);
        match d {
            InstData::StackAddr { .. }
            | InstData::LifetimeStart { .. }
            | InstData::LifetimeEnd { .. }
            | InstData::Load { .. }
            | InstData::AtomicLoad { .. }
            | InstData::Icmp { .. }
            | InstData::Jump { .. }
            | InstData::Invoke { .. } => {}
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor, .. } => {}
            InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, .. } => {}
            InstData::Select { cond, .. } => self.escape(self.of(f, cond)),
            InstData::Brif { cond, .. } => self.escape(self.of(f, cond)),
            InstData::Switch { arg, .. } => self.escape(self.of(f, arg)),
            InstData::Store { value, .. } | InstData::AtomicStore { value, .. } | InstData::AtomicRmw { value, .. } => {
                self.escape(self.of(f, value))
            }
            InstData::AtomicCas { expected, replacement, .. } => {
                self.escape(self.of(f, expected));
                self.escape(self.of(f, replacement));
            }
            InstData::MemOp { kind, args: [_, src, len] } => {
                self.escape(self.of(f, len));
                if kind == MemOpKind::Set {
                    self.escape(self.of(f, src));
                }
            }
            InstData::Call { callee, args } => {
                let summary = crate::fnattr::summary_of(cx, callee);
                for (k, &a) in f.list(args).iter().enumerate() {
                    if !summary.is_some_and(|sm| sm.arg_nocapture(k)) {
                        self.escape(self.of(f, a));
                    }
                }
            }
            _ => {
                let mut esc: SmallVec<[u32; 4]> = SmallVec::new();
                f.for_each_arg(i, |v| esc.push(self.of(f, v)));
                for s in esc {
                    self.escape(s);
                }
            }
        }
    }
}

/// What instruction `i` does to the candidate slots (`out`), given each value's provenance.
fn events(f: &Function, cx: &PassCtx, prov: &Provenance, idx: &[u32], started: &[bool], i: Inst, out: &mut SmallVec<[Ev; 4]>) {
    let d = *f.inst(i);
    let slot_of = |v: Value| -> Option<u32> { Some(prov.of(f, v)).filter(|&s| is_slot(s)) };
    let mut unknown = false;
    let mut access = |out: &mut SmallVec<[Ev; 4]>, addr: Value, read: bool, write: Option<bool>| {
        let Some(s) = slot_of(addr) else {
            unknown = true;
            return;
        };
        let k = idx[s as usize];
        if k != NO_IDX {
            if read {
                out.push(Ev::Read(k));
            }
            if let Some(full) = write {
                out.push(Ev::Write(k, full));
            }
        }
    };
    let full = |addr: Value, extra: i64, len: Option<u64>| -> bool {
        let Some(s) = slot_of(addr) else { return false };
        prov.offset(f, addr).and_then(|o| o.checked_add(extra)) == Some(0) && len.is_some_and(|n| n >= u64::from(f.slots[s as usize].size))
    };
    match d {
        InstData::StackAddr { slot, .. } => {
            let k = idx[slot.index()];
            if k != NO_IDX && !started[slot.index()] {
                out.push(Ev::Addr(k));
            }
        }
        InstData::LifetimeStart { slot } => {
            if idx[slot.index()] != NO_IDX {
                out.push(Ev::Start(idx[slot.index()]));
            }
        }
        InstData::LifetimeEnd { slot } => {
            if idx[slot.index()] != NO_IDX {
                out.push(Ev::End(idx[slot.index()]));
            }
        }
        InstData::Icmp { cc, args: [a, b] } => {
            let is_zero = |v: Value| matches!(f.value_inst_data(v), Some(&InstData::Iconst { imm: 0, .. }));
            let is_inbounds = |v: Value| {
                let Some(s) = slot_of(v) else { return false };
                prov.offset(f, v).is_some_and(|o| o >= 0 && o <= i64::from(f.slots[s as usize].size))
            };
            if !(matches!(cc, IntCC::Eq | IntCC::Ne) && ((is_inbounds(a) && is_zero(b)) || (is_inbounds(b) && is_zero(a)))) {
                for v in [a, b] {
                    let s = prov.of(f, v);
                    if is_slot(s) {
                        if idx[s as usize] != NO_IDX {
                            out.push(Ev::Observe(idx[s as usize]));
                        }
                    } else if s == MULTI {
                        unknown = true;
                    }
                }
            }
        }
        InstData::Binary { .. }
        | InstData::Unary { .. }
        | InstData::Select { .. }
        | InstData::Brif { .. }
        | InstData::Switch { .. }
        | InstData::Jump { .. }
        | InstData::Invoke { .. } => {}
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => access(out, addr, true, None),
        InstData::Store { value, addr, offset, flags: _ } => {
            let whole = full(addr, offset.into(), Some(u64::from(f.value_type(value).bytes())));
            access(out, addr, false, Some(whole));
        }
        InstData::AtomicStore { addr, .. } => access(out, addr, false, Some(false)),
        InstData::AtomicRmw { addr, .. } | InstData::AtomicCas { addr, .. } => access(out, addr, true, Some(false)),
        InstData::MemOp { kind, args: [dst, src, len] } => {
            let n = match f.value_inst_data(len) {
                Some(&InstData::Iconst { imm, .. }) => Some(imm as u64),
                _ => None,
            };
            if matches!(kind, MemOpKind::Copy | MemOpKind::Move) {
                access(out, src, true, None);
            }
            access(out, dst, false, Some(full(dst, 0, n)));
        }
        InstData::Call { callee, args } => {
            unknown = true;
            let summary = crate::fnattr::summary_of(cx, callee);
            for (k, &a) in f.list(args).iter().enumerate() {
                if let Some(s) = slot_of(a)
                    && idx[s as usize] != NO_IDX
                    && summary.is_some_and(|sm| sm.arg_nocapture(k))
                {
                    out.push(Ev::Read(idx[s as usize]));
                    out.push(Ev::Write(idx[s as usize], false));
                }
            }
        }
        _ => unknown |= d.reads_memory() || d.writes_memory() || d.is_call(),
    }
    if unknown {
        out.push(Ev::Unknown);
    }
}

/// Candidates that fit [`MEM_WORDS`] next to `nb` blocks of three liveness sets: how many of them stay.
fn fitting(n: usize, nb: usize) -> usize {
    let mut nw = n.div_ceil(64);
    while nw > 0 {
        let k = n.min(nw * 64);
        if (3 * nb + k).saturating_mul(nw) <= MEM_WORDS {
            return k;
        }
        nw -= 1;
    }
    0
}

fn color(f: &mut Function, cx: &PassCtx) -> bool {
    let nslots = f.slots.len();
    if nslots < 2 {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let rpo: Vec<Block> = ana.rpo().to_vec();
    let cfg = &ana.cfg;

    let mut addressed = vec![false; nslots];
    let mut at_entry = vec![false; nslots];
    let mut started = vec![false; nslots];
    let mut bounded = vec![false; nslots];
    for &b in &rpo {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::StackAddr { slot, .. } => {
                    addressed[slot.index()] = true;
                    at_entry[slot.index()] |= b == rpo[0];
                }
                InstData::LifetimeStart { slot } => {
                    started[slot.index()] = true;
                    bounded[slot.index()] = true;
                }
                InstData::LifetimeEnd { slot } => bounded[slot.index()] = true,
                _ => {}
            }
        }
    }
    if addressed.iter().filter(|&&a| a).count() < 2 {
        return false;
    }
    let Some(prov) = Provenance::compute(f, cx, &rpo) else { return false };

    // Candidates: addressed slots, except escaped unmarked ones addressed in the entry block (open on every path from there on).
    let mut cands: Vec<usize> = (0..nslots).filter(|&s| addressed[s] && !(prov.escaped[s] && !bounded[s] && at_entry[s])).collect();
    cands.sort_unstable_by(|&a, &b| {
        let (sa, sb) = (f.slots[a], f.slots[b]);
        (sb.size, sb.align, a).cmp(&(sa.size, sa.align, b))
    });
    let nb = f.blocks.len();
    cands.truncate(fitting(cands.len(), nb));
    if cands.len() < 2 {
        return false;
    }
    let n = cands.len();
    let mut idx = vec![NO_IDX; nslots];
    for (k, &s) in cands.iter().enumerate() {
        idx[s] = k as u32;
    }
    let nw = n.div_ceil(64);
    let mut work: u64 = 0;

    // Per-instruction slot events, then per-block transfer functions.
    let mut evs: Vec<(u32, Ev)> = Vec::new();
    let mut block_evs: Vec<(u32, u32)> = vec![(0, 0); nb];
    let mut buf: SmallVec<[Ev; 4]> = SmallVec::new();
    for &b in &rpo {
        let first = evs.len() as u32;
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            buf.clear();
            events(f, cx, &prov, &idx, &started, i, &mut buf);
            evs.extend(buf.iter().map(|&e| (pos as u32, e)));
        }
        block_evs[b.index()] = (first, evs.len() as u32);
    }
    let mut esc = vec![0u64; nw];
    for (k, &s) in cands.iter().enumerate() {
        if prov.escaped[s] {
            set(&mut esc, k as u32);
        }
    }
    let block_events = |b: Block| -> &[(u32, Ev)] {
        let (a, z) = block_evs[b.index()];
        &evs[a as usize..z as usize]
    };
    let step_cost = |b: Block| (2 + 2 * cfg.succs(b).len().max(cfg.preds(b).len()) as u64) * nw as u64;

    // Forward: open (between markers, or from the first address of an unmarked slot) and written.
    let fwd = |ev: &Ev, open: &mut [u64], wr: &mut [u64]| match *ev {
        Ev::Start(s) => {
            set(open, s);
            clear(wr, s);
        }
        Ev::End(s) => clear(open, s),
        Ev::Addr(s) => set(open, s),
        Ev::Write(s, _) => set(wr, s),
        Ev::Read(_) | Ev::Observe(_) | Ev::Unknown => {}
    };
    let mut open_in = vec![0u64; nb * nw];
    let mut wr_in = vec![0u64; nb * nw];
    let mut open = vec![0u64; nw];
    let mut wr = vec![0u64; nw];
    loop {
        let mut changed = false;
        for &b in &rpo {
            work += step_cost(b);
            let r = b.index() * nw..(b.index() + 1) * nw;
            open.copy_from_slice(&open_in[r.clone()]);
            wr.copy_from_slice(&wr_in[r]);
            for (_, ev) in block_events(b) {
                fwd(ev, &mut open, &mut wr);
            }
            for &s in cfg.succs(b) {
                let r = s.index() * nw..(s.index() + 1) * nw;
                changed |= or_into(&mut open_in[r.clone()], &open);
                changed |= or_into(&mut wr_in[r], &wr);
            }
        }
        if work > WORK_WORDS {
            return false;
        }
        if !changed {
            break;
        }
    }

    // Backward: may still be read by a direct access before the slot is restarted or overwritten whole.
    let bwd = |evs: &[(u32, Ev)], rd: &mut [u64]| {
        for &(_, ev) in evs.iter().rev() {
            match ev {
                Ev::Write(s, true) | Ev::Start(s) => clear(rd, s),
                Ev::Read(s) => set(rd, s),
                _ => {}
            }
        }
    };
    let mut rd_out = vec![0u64; nb * nw];
    let mut rd = vec![0u64; nw];
    loop {
        let mut changed = false;
        for &b in rpo.iter().rev() {
            work += step_cost(b);
            let r = b.index() * nw..(b.index() + 1) * nw;
            rd.copy_from_slice(&rd_out[r]);
            bwd(block_events(b), &mut rd);
            for &p in cfg.preds(b) {
                let r = p.index() * nw..(p.index() + 1) * nw;
                changed |= or_into(&mut rd_out[r], &rd);
            }
        }
        if work > WORK_WORDS {
            return false;
        }
        if !changed {
            break;
        }
    }

    // Conflicts, recorded where a slot is touched against everything live there.
    let mut conflict = vec![0u64; n * nw];
    let mut live_b = vec![0u64; nw];
    let mut live_a = vec![0u64; nw];
    let mut data_b = vec![0u64; nw];
    let mut touched: SmallVec<[u32; 4]> = SmallVec::new();
    let mut observed: SmallVec<[u32; 2]> = SmallVec::new();
    let mut open_before = vec![0u64; nw];
    let mut groups: Vec<(usize, usize)> = Vec::new();
    // Per group, the read-later bits its events change, as they are after it (replayed forward instead of a snapshot per group).
    let mut after: Vec<(u32, bool)> = Vec::new();
    let mut after_at: Vec<(u32, u32)> = Vec::new();
    for &b in &rpo {
        let be = block_events(b);
        if be.is_empty() {
            continue;
        }
        groups.clear();
        let mut k = 0;
        while k < be.len() {
            let mut z = k + 1;
            while z < be.len() && be[z].0 == be[k].0 {
                z += 1;
            }
            groups.push((k, z));
            k = z;
        }
        after.clear();
        after_at.clear();
        after_at.resize(groups.len(), (0, 0));
        rd.copy_from_slice(&rd_out[b.index() * nw..(b.index() + 1) * nw]);
        for (g, &(a, z)) in groups.iter().enumerate().rev() {
            let first = after.len() as u32;
            for &(_, ev) in &be[a..z] {
                if let Ev::Write(s, true) | Ev::Start(s) | Ev::Read(s) = ev {
                    after.push((s, has(&rd, s)));
                }
            }
            after_at[g] = (first, after.len() as u32);
            bwd(&be[a..z], &mut rd);
        }
        open.copy_from_slice(&open_in[b.index() * nw..(b.index() + 1) * nw]);
        wr.copy_from_slice(&wr_in[b.index() * nw..(b.index() + 1) * nw]);
        work += (2 + groups.len() as u64) * nw as u64;
        let mut dirty = true;
        for (g, &(a, z)) in groups.iter().enumerate() {
            let grp = &be[a..z];
            let unknown = grp.iter().any(|(_, e)| *e == Ev::Unknown);
            touched.clear();
            observed.clear();
            for (_, e) in grp {
                match *e {
                    Ev::Read(s) | Ev::Write(s, _) if !touched.contains(&s) => touched.push(s),
                    Ev::Observe(s) if !observed.contains(&s) => observed.push(s),
                    _ => {}
                }
            }
            let accesses = !touched.is_empty() || (unknown && dirty);
            if accesses {
                for w in 0..nw {
                    data_b[w] = rd[w] & wr[w];
                    live_b[w] = (open[w] & esc[w]) | data_b[w];
                }
            }
            if accesses && unknown {
                open_before.copy_from_slice(&open);
            }
            for (_, e) in grp {
                fwd(e, &mut open, &mut wr);
                if let Ev::Start(s) | Ev::Addr(s) = *e
                    && has(&esc, s)
                {
                    work += nw as u64;
                    let row = &mut conflict[s as usize * nw..(s as usize + 1) * nw];
                    for w in 0..nw {
                        row[w] |= open[w] & esc[w];
                    }
                }
            }
            for &s in &observed {
                work += nw as u64;
                let row = &mut conflict[s as usize * nw..(s as usize + 1) * nw];
                or_into(row, &open);
                for &t in &observed {
                    set(row, t);
                }
            }
            let (s0, s1) = after_at[g];
            for &(s, bit) in &after[s0 as usize..s1 as usize] {
                if bit {
                    set(&mut rd, s);
                } else {
                    clear(&mut rd, s);
                }
            }
            let structural = grp.iter().any(|(_, e)| !matches!(e, Ev::Unknown));
            if accesses {
                work += (3 + touched.len() as u64) * nw as u64;
                for w in 0..nw {
                    live_a[w] = (open[w] & esc[w]) | (rd[w] & wr[w]) | live_b[w];
                }
                for &s in &touched {
                    set(&mut live_a, s);
                }
                for &s in &touched {
                    or_into(&mut conflict[s as usize * nw..(s as usize + 1) * nw], &live_a);
                }
                if unknown && dirty {
                    // Open escaped slots against the slots holding data here, from the smaller side; two open escaped slots met where the later one opened.
                    let mut held = 0;
                    let mut opened = 0;
                    for w in 0..nw {
                        open_before[w] &= esc[w];
                        data_b[w] |= rd[w] & wr[w];
                        opened += open_before[w].count_ones();
                        held += data_b[w].count_ones();
                    }
                    for &s in &touched {
                        held += u32::from(!has(&data_b, s));
                        set(&mut data_b, s);
                    }
                    work += u64::from(opened.min(held)) * nw as u64;
                    let (rows, with) = if opened <= held { (&open_before, &live_a) } else { (&data_b, &open_before) };
                    for (w, &bits) in rows.iter().enumerate() {
                        let mut x = bits;
                        while x != 0 {
                            let s = w * 64 + x.trailing_zeros() as usize;
                            x &= x - 1;
                            or_into(&mut conflict[s * nw..(s + 1) * nw], with);
                        }
                    }
                }
            }
            if unknown && !structural {
                dirty = false;
            } else if structural {
                dirty = true;
            }
        }
        if work > WORK_WORDS {
            return false;
        }
    }

    // Greedy coloring, largest first, into the first compatible color; past the work budget the rest keep their storage.
    struct Color {
        rep: usize,
        size: u32,
        align: u32,
        members: Vec<u64>,
        rows: Vec<u64>,
    }
    let basic = f.stack_protector == StackProtector::Basic;
    let mut colors: Vec<Color> = Vec::new();
    let mut remap: Vec<StackSlot> = (0..nslots).map(StackSlot::new).collect();
    let mut changed = false;
    for (k, &s) in cands.iter().enumerate() {
        if work > WORK_WORDS {
            break;
        }
        let sd = f.slots[s];
        let row = &conflict[k * nw..(k + 1) * nw];
        let scanned = std::cell::Cell::new(3 * colors.len() as u64);
        let fits = |c: &Color| {
            let cd = StackSlotData { size: c.size, align: c.align };
            // `-Z stack-protector=basic` keys on byte buffers: keep them alignment 1 and in a buffer color.
            let canary_safe = !basic
                || if StackProtector::is_basic_buffer(&cd) { sd.align <= 1 } else { !StackProtector::is_basic_buffer(&sd) };
            canary_safe && c.size >= sd.size && (c.align >= sd.align || sd.align <= 16) && !has(&c.rows, k as u32) && {
                let clash = c.members.iter().zip(row).position(|(m, r)| m & r != 0);
                scanned.set(scanned.get() + clash.map_or(nw, |w| w + 1) as u64);
                clash.is_none()
            }
        };
        let picked = colors
            .iter()
            .position(|c| c.size == sd.size && c.align == sd.align && fits(c))
            .or_else(|| colors.iter().position(|c| c.align >= sd.align && fits(c)))
            .or_else(|| colors.iter().position(fits));
        work += scanned.get();
        match picked {
            Some(ci) => {
                let c = &mut colors[ci];
                set(&mut c.members, k as u32);
                or_into(&mut c.rows, row);
                c.align = c.align.max(sd.align);
                remap[s] = StackSlot::new(c.rep);
                changed = true;
            }
            None => {
                let mut members = vec![0u64; nw];
                set(&mut members, k as u32);
                colors.push(Color { rep: s, size: sd.size, align: sd.align, members, rows: row.to_vec() });
            }
        }
    }
    if !changed {
        return false;
    }
    for c in &colors {
        f.slots[c.rep].align = c.align;
    }
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for ii in 0..f.blocks[b.index()].insts.len() {
            let i = f.blocks[b.index()].insts[ii];
            match f.inst_mut(i) {
                InstData::StackAddr { slot, .. } | InstData::LifetimeStart { slot } | InstData::LifetimeEnd { slot } => {
                    *slot = remap[slot.index()];
                }
                _ => {}
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use std::fmt::Write;

    use forge_interp::{Val, run_outcome};
    use forge_ir::{parse::parse_module, verify::verify_module};

    use super::*;
    use crate::OptLevel;

    fn color(src: &str) -> (Module, Module, FuncId, bool) {
        let orig = parse_module(src).unwrap();
        verify_module(&orig).unwrap();
        let mut opt = orig.clone();
        let id = opt.decls.func_by_name("f").unwrap();
        let changed = color_body(&mut opt, id);
        (orig, opt, id, changed)
    }

    fn color_body(m: &mut Module, id: FuncId) -> bool {
        let cx = PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None };
        let changed = crate::run_pass("stack_color", m.bodies[id.index()].as_mut().unwrap(), &cx);
        verify_module(m).unwrap();
        changed
    }

    fn used_slots(f: &Function) -> Vec<StackSlot> {
        let mut used: Vec<_> = f.layout_insts().filter_map(|(_, i)| match *f.inst(i) {
            InstData::StackAddr { slot, .. } => Some(slot),
            _ => None,
        }).collect();
        used.sort_unstable();
        used.dedup();
        used
    }

    fn frame_bytes(f: &Function) -> u32 {
        used_slots(f).iter().map(|s| f.slots[s.index()].size).sum()
    }

    fn markers(f: &Function) -> usize {
        f.layout_insts().filter(|&(_, i)| f.inst(i).is_lifetime_marker()).count()
    }

    fn result(m: &Module, id: FuncId, args: &[u64]) -> Vec<Val> {
        let args: Vec<_> = args.iter().copied().map(Val::u64).collect();
        run_outcome(m, id, &args, 1_000_000).result.unwrap()
    }

    #[test]
    fn disjoint_marked_slots_share_storage() {
        let (orig, opt, id, changed) = color(r#"
decl @use(ptr) import
func @f() export {
  ss0 = slot 4096 align 8
  ss1 = slot 4096 align 8
block0:
  lifetime_start ss0
  a = stack_addr ss0
  call @use(a)
  lifetime_end ss0
  lifetime_start ss1
  b = stack_addr ss1
  call @use(b)
  lifetime_end ss1
  return
}
"#);
        assert!(changed);
        assert_eq!(frame_bytes(orig.body(id).unwrap()), 8192);
        let f = opt.body(id).unwrap();
        assert_eq!(frame_bytes(f), 4096, "{opt}");
        assert_eq!(markers(f), 0, "{opt}");
    }

    #[test]
    fn overlapping_marked_slots_stay_apart() {
        let (_, opt, id, _) = color(r#"
decl @use(ptr) import
func @f() export {
  ss0 = slot 4096 align 8
  ss1 = slot 4096 align 8
block0:
  lifetime_start ss0
  lifetime_start ss1
  a = stack_addr ss0
  b = stack_addr ss1
  call @use(a)
  call @use(b)
  call @use(a)
  lifetime_end ss1
  lifetime_end ss0
  return
}
"#);
        let f = opt.body(id).unwrap();
        assert_eq!(frame_bytes(f), 8192, "{opt}");
        assert_eq!(markers(f), 0, "{opt}");
    }

    #[test]
    fn smaller_slot_fits_into_a_larger_one_with_raised_alignment() {
        let (_, opt, id, changed) = color(r#"
decl @use(ptr) import
func @f() export {
  ss0 = slot 64 align 16
  ss1 = slot 24 align 8
block0:
  lifetime_start ss1
  b = stack_addr ss1
  call @use(b)
  lifetime_end ss1
  lifetime_start ss0
  a = stack_addr ss0
  call @use(a)
  lifetime_end ss0
  return
}
"#);
        assert!(changed);
        let f = opt.body(id).unwrap();
        let used = used_slots(f);
        assert_eq!(used.len(), 1, "{opt}");
        assert!(f.slots[used[0].index()].size >= 64 && f.slots[used[0].index()].align >= 16, "{opt}");
    }

    #[test]
    fn escaped_unmarked_slot_stays_live_after_its_last_direct_use() {
        let src = r#"
data @saved local data align 8 zero 8
func @capture(ptr) local {
block0(p: ptr):
  cell = symbol_addr @saved
  store p, cell
  return
}
func @peek() -> i64 local {
block0:
  cell = symbol_addr @saved
  p = load.ptr cell
  v = load.i64 p
  return v
}
func @f() -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  p = stack_addr ss0
  seven = iconst.i64 7
  store seven, p
  call @capture(p)
  q = stack_addr ss1
  nine = iconst.i64 9
  store nine, q
  r = call @peek()
  v = load.i64 q
  s = iadd r, v
  return s
}
"#;
        let (orig, opt, id, _) = color(src);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{opt}");
        assert_eq!(result(&orig, id, &[]), vec![Val::i64(16)]);
        assert_eq!(result(&opt, id, &[]), vec![Val::i64(16)]);
        let marked = src.replace("  p = stack_addr ss0", "  lifetime_start ss0\n  p = stack_addr ss0").replace("  s = iadd", "  lifetime_end ss0\n  s = iadd");
        let (_, opt, id, _) = color(&marked);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{opt}");
        assert_eq!(result(&opt, id, &[]), vec![Val::i64(16)]);
    }

    #[test]
    fn escaped_slot_live_across_a_loop_keeps_its_storage() {
        let (orig, opt, id, _) = color(r#"
func @bump(ptr) local {
block0(p: ptr):
  v = load.i64 p
  one = iconst.i64 1
  w = iadd v, one
  store w, p
  return
}
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(n: i64):
  lifetime_start ss0
  a = stack_addr ss0
  zero = iconst.i64 0
  store zero, a
  jump block1(zero)
block1(i: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  lifetime_start ss1
  t = stack_addr ss1
  hundred = iconst.i64 100
  store hundred, t
  call @bump(t)
  call @bump(a)
  lifetime_end ss1
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j)
block3:
  r = load.i64 a
  lifetime_end ss0
  return r
}
"#);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{opt}");
        assert_eq!(result(&orig, id, &[3]), vec![Val::i64(3)]);
        assert_eq!(result(&opt, id, &[3]), vec![Val::i64(3)]);
    }

    #[test]
    fn value_carried_over_a_loop_backedge_keeps_its_slot() {
        let src = r#"
func @f(i64) -> i64 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(n: i64):
  x = stack_addr ss0
  zero = iconst.i64 0
  store zero, x
  jump block1(zero, zero)
block1(i: i64, acc: i64):
  c = icmp ult i, n
  brif c, block2, block3
block2:
  v = load.i64 x
  w = iadd v, i
  store w, x
  lifetime_start ss1
  y = stack_addr ss1
  big = iconst.i64 1000
  store big, y
  u = load.i64 y
  acc2 = iadd acc, u
  lifetime_end ss1
  one = iconst.i64 1
  j = iadd i, one
  jump block1(j, acc2)
block3:
  r = load.i64 x
  s = iadd r, acc
  return s
}
"#;
        let (orig, opt, id, _) = color(src);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{opt}");
        assert_eq!(result(&orig, id, &[3]), vec![Val::i64(3003)]);
        assert_eq!(result(&opt, id, &[3]), vec![Val::i64(3003)]);
        // Storing x after y's lifetime leaves x's old value dead while y lives, so they may share.
        let late = src.replace("  store w, x\n", "").replace("  lifetime_end ss1\n", "  lifetime_end ss1\n  store w, x\n");
        let (_, opt, id, _) = color(&late);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 1, "{opt}");
        assert_eq!(result(&opt, id, &[3]), vec![Val::i64(3003)]);
    }

    #[test]
    fn inlined_callee_frames_share_storage_across_two_calls() {
        let mut m = parse_module(r#"
decl @use(ptr) import
func @callee() local {
  ss0 = slot 4096 align 8
block0:
  p = stack_addr ss0
  call @use(p)
  return
}
func @f() export {
block0:
  call @callee()
  call @callee()
  return
}
"#).unwrap();
        let callee_id = m.decls.func_by_name("callee").unwrap();
        let id = m.decls.func_by_name("f").unwrap();
        let callee = m.bodies[callee_id.index()].clone().unwrap();
        let caller = m.bodies[id.index()].as_mut().unwrap();
        loop {
            let site = caller.layout.iter().find_map(|&b| {
                caller.block_insts(b).iter().position(|&i| matches!(*caller.inst(i), InstData::Call { callee, .. } if callee == callee_id)).map(|pos| (b, pos, caller.block_insts(b)[pos]))
            });
            let Some((b, pos, call)) = site else { break };
            let (cloned, cont) = crate::inline::inline_call(caller, b, pos, call, &callee);
            caller.layout.extend(cloned);
            caller.layout.push(cont);
        }
        verify_module(&m).unwrap();
        let f = m.body(id).unwrap();
        assert_eq!(frame_bytes(f), 8192, "{m}");
        assert_eq!(markers(f), 4, "{m}");
        assert!(color_body(&mut m, id));
        let f = m.body(id).unwrap();
        assert_eq!(frame_bytes(f), 4096, "{m}");
        assert_eq!(markers(f), 0, "{m}");
    }

    #[test]
    fn cfgs_beyond_2048_blocks_are_colored() {
        let mut src = String::from("decl @use(ptr) import\nfunc @f(i64) export {\n  ss0 = slot 4096 align 8\n  ss1 = slot 4096 align 8\n  ss2 = slot 4096 align 8\nblock0(n: i64):\n  lifetime_start ss2\n  k = stack_addr ss2\n  call @use(k)\n  lifetime_start ss0\n  a = stack_addr ss0\n  call @use(a)\n  lifetime_end ss0\n  jump block1\n");
        let blocks = 3000;
        for b in 1..blocks {
            let _ = write!(src, "block{b}:\n  e{b} = iconst.i64 {b}\n  c{b} = icmp eq n, e{b}\n  brif c{b}, block{blocks}, block{}\n", b + 1);
        }
        let _ = write!(src, "block{blocks}:\n  lifetime_start ss1\n  b = stack_addr ss1\n  call @use(b)\n  lifetime_end ss1\n  call @use(k)\n  lifetime_end ss2\n  return\n}}\n");
        let (_, opt, id, changed) = color(&src);
        assert!(changed);
        let f = opt.body(id).unwrap();
        assert!(f.layout.len() > 2048);
        assert_eq!(frame_bytes(f), 8192, "{} slots", used_slots(f).len());
        assert_eq!(markers(f), 0);
    }

    #[test]
    fn tagged_pointer_bxor_and_shifts_escape_slot() {
        for (name, encode, decode) in [
            (
                "bxor",
                "  mask = iconst.i64 5\n  t = bxor p, mask",
                "  p2 = bxor t, mask",
            ),
            (
                "ushr_ishl",
                "  sh = iconst.i64 3\n  t = ushr p, sh",
                "  p2 = ishl t, sh",
            ),
        ] {
            let src = format!(
                r#"
func @f() -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  lifetime_start ss0
  p = stack_addr ss0
  seven = iconst.i64 7
  store seven, p
{encode}
  lifetime_start ss1
  q = stack_addr ss1
  nine = iconst.i64 9
  store nine, q
  v1 = load.i64 q
  lifetime_end ss1
{decode}
  v0 = load.i64 p2
  lifetime_end ss0
  sum = iadd v0, v1
  return sum
}}
"#
            );
            let (orig, opt, id, _) = color(&src);
            assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{name}:\n{opt}");
            assert_eq!(result(&orig, id, &[]), vec![Val::i64(16)], "{name}");
            assert_eq!(result(&opt, id, &[]), vec![Val::i64(16)], "{name}");
        }
    }

    #[test]
    fn non_preserving_unary_ops_escape_slot() {
        for (op_name, op) in [("bnot", "bnot.i64"), ("ineg", "ineg.i64")] {
            let src = format!(
                r#"
func @f() -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  lifetime_start ss0
  p = stack_addr ss0
  seven = iconst.i64 7
  store seven, p
  t = {op} p
  lifetime_start ss1
  q = stack_addr ss1
  nine = iconst.i64 9
  store nine, q
  v1 = load.i64 q
  lifetime_end ss1
  p2 = {op} t
  v0 = load.i64 p2
  lifetime_end ss0
  sum = iadd v0, v1
  return sum
}}
"#
            );
            let (orig, opt, id, _) = color(&src);
            assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{op_name}:\n{opt}");
            assert_eq!(result(&orig, id, &[]), vec![Val::i64(16)], "{op_name}");
            assert_eq!(result(&opt, id, &[]), vec![Val::i64(16)], "{op_name}");
        }
    }

    #[test]
    fn icmp_address_comparison_keeps_simultaneously_live_slots_apart() {
        // Non-overlapping rd/wr windows while both ss0 and ss1 are open, plus a disjoint ss2.
        let src = r#"
func @f() -> i8 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
  ss2 = slot 8 align 8
block0:
  lifetime_start ss0
  a = stack_addr ss0
  one = iconst.i64 1
  store one, a
  _v0 = load.i64 a
  lifetime_start ss1
  b = stack_addr ss1
  two = iconst.i64 2
  store two, b
  _v1 = load.i64 b
  eq = icmp eq a, b
  lifetime_end ss1
  lifetime_end ss0
  lifetime_start ss2
  c = stack_addr ss2
  three = iconst.i64 3
  store three, c
  _v2 = load.i64 c
  lifetime_end ss2
  return eq
}
"#;
        let (orig, opt, id, _) = color(src);
        // ss0 and ss1 stay apart (ptr::eq must stay false), while disjoint ss2 shares storage with one of them.
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{opt}");
        assert_eq!(result(&orig, id, &[]), vec![Val::i8(0)]);
        assert_eq!(result(&opt, id, &[]), vec![Val::i8(0)]);

        // Comparing only addresses with no memory accesses at all must also keep them apart.
        let addr_only = r#"
func @f() -> i8 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  lifetime_start ss0
  a = stack_addr ss0
  lifetime_start ss1
  b = stack_addr ss1
  eq = icmp eq a, b
  lifetime_end ss1
  lifetime_end ss0
  return eq
}
"#;
        let (orig, opt, id, _) = color(addr_only);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 2, "{opt}");
        assert_eq!(result(&orig, id, &[]), vec![Val::i8(0)]);
        assert_eq!(result(&opt, id, &[]), vec![Val::i8(0)]);

        // Null checks against constant 0 do not observe slot identity and still allow coloring.
        let null_check = r#"
func @f() -> i8 export {
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0:
  lifetime_start ss0
  a = stack_addr ss0
  one = iconst.i64 1
  store one, a
  _v0 = load.i64 a
  zero = iconst.i64 0
  na = icmp ne a, zero
  lifetime_start ss1
  b = stack_addr ss1
  two = iconst.i64 2
  store two, b
  _v1 = load.i64 b
  nb = icmp ne b, zero
  lifetime_end ss1
  lifetime_end ss0
  both = band na, nb
  return both
}
"#;
        let (orig, opt, id, _) = color(null_check);
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 1, "{opt}");
        assert_eq!(result(&orig, id, &[]), vec![Val::i8(1)]);
        assert_eq!(result(&opt, id, &[]), vec![Val::i8(1)]);
    }

    /// `p` merges `stack_addr ss2` with a pointer to escaped ss1 that `get` returns; the unknown accesses come before ss1 opens.
    fn merged_with_unknown_pointer(get: &str, merge: &str) -> String {
        format!(
            r#"
data @cell local data align 8 zero 8
func @stash(ptr) local noinline {{
block0(p: ptr):
  cell = symbol_addr @cell
  store p, cell
  return
}}
func @peek() -> ptr local noinline {{
block0:
  cell = symbol_addr @cell
  p = load.ptr cell
  return p
}}
func @f(i64) -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
  ss2 = slot 8 align 8
block0(c: i64):
  lifetime_start ss0
  x = stack_addr ss0
  forty = iconst.i64 40
  store forty, x
  t = stack_addr ss1
  call @stash(t)
{get}
  s = stack_addr ss2
{merge}
  lifetime_start ss1
  lifetime_start ss2
  one = iconst.i64 1
  store one, p
  lifetime_end ss2
  lifetime_end ss1
  r = load.i64 x
  lifetime_end ss0
  return r
}}
"#
        )
    }

    const RELOAD: &str = "  cell = symbol_addr @cell\n  q = load.ptr cell";
    const CALL: &str = "  q = call @peek()";
    const SELECT: &str = "  p = select c, s, q";
    const PHI: &str = "  brif c, block1, block2\nblock1:\n  jump block3(s)\nblock2:\n  jump block3(q)\nblock3(p: ptr):";

    fn check_unknown_merge(get: &str, merge: &str) {
        let (orig, opt, id, _) = color(&merged_with_unknown_pointer(get, merge));
        assert_eq!(result(&orig, id, &[0]), vec![Val::i64(40)]);
        assert_eq!(result(&opt, id, &[0]), vec![Val::i64(40)], "{opt}");
        assert_eq!(result(&opt, id, &[1]), vec![Val::i64(40)], "{opt}");
    }

    #[test]
    fn select_of_a_slot_and_a_reloaded_pointer_is_an_unknown_access() {
        check_unknown_merge(RELOAD, SELECT);
    }

    #[test]
    fn block_param_of_a_slot_and_a_reloaded_pointer_is_an_unknown_access() {
        check_unknown_merge(RELOAD, PHI);
    }

    #[test]
    fn call_results_merged_with_a_slot_are_unknown_accesses() {
        check_unknown_merge(CALL, SELECT);
        check_unknown_merge(CALL, PHI);
    }

    #[test]
    fn slot_merged_with_null_keeps_its_provenance() {
        for merge in [
            "  p = select c, s, zero",
            "  brif c, block1, block2\nblock1:\n  jump block3(s)\nblock2:\n  jump block3(zero)\nblock3(p: ptr):",
        ] {
            // Unmarked: an escape would take ss0 out of coloring, so sharing storage proves it kept `Slot(ss0)`.
            let src = format!(
                r#"
func @f(i64) -> i64 export {{
  ss0 = slot 8 align 8
  ss1 = slot 8 align 8
block0(c: i64):
  s = stack_addr ss0
  seven = iconst.i64 7
  store seven, s
  zero = iconst.i64 0
{merge}
  v = load.i64 p
  u = stack_addr ss1
  nine = iconst.i64 9
  store nine, u
  w = load.i64 u
  r = iadd v, w
  return r
}}
"#
            );
            let (orig, opt, id, changed) = color(&src);
            assert!(changed, "{merge}");
            assert_eq!(used_slots(opt.body(id).unwrap()).len(), 1, "{opt}");
            assert_eq!(result(&orig, id, &[1]), vec![Val::i64(16)]);
            assert_eq!(result(&opt, id, &[1]), vec![Val::i64(16)]);
        }
    }

    /// `n` escaped slots (`marked`: open from their address to the exit), addressed in the entry block or the next one, `blocks` blocks, and two marked slots that may share.
    fn wide_function(n: usize, blocks: usize, marked: bool, in_entry: bool) -> String {
        let mut src = String::from("decl @use(ptr) import\nfunc @f(i64) export {\n");
        for s in 0..n + 2 {
            let _ = writeln!(src, "  ss{s} = slot 16 align 8");
        }
        let mut wide = String::new();
        for s in 0..n {
            if marked {
                let _ = writeln!(wide, "  lifetime_start ss{s}");
            }
            let _ = writeln!(wide, "  a{s} = stack_addr ss{s}\n  call @use(a{s})");
        }
        let (x, y) = (n, n + 1);
        let _ = writeln!(src, "block0(k: i64):\n{}  lifetime_start ss{x}\n  x = stack_addr ss{x}\n  call @use(x)\n  lifetime_end ss{x}\n  jump block1", if in_entry { wide.as_str() } else { "" });
        for b in 1..blocks {
            let _ = writeln!(src, "block{b}:\n{}  e{b} = iconst.i64 {b}\n  c{b} = icmp eq k, e{b}\n  brif c{b}, block{blocks}, block{}", if b == 1 && !in_entry { wide.as_str() } else { "" }, b + 1);
        }
        let _ = writeln!(src, "block{blocks}:\n  lifetime_start ss{y}\n  y = stack_addr ss{y}\n  call @use(y)\n  lifetime_end ss{y}");
        if marked {
            for s in 0..n {
                let _ = writeln!(src, "  lifetime_end ss{s}");
            }
        }
        src.push_str("  return\n}\n");
        src
    }

    #[test]
    fn unmarked_escaped_slots_stay_out_of_coloring() {
        let (_, opt, id, changed) = color(&wide_function(300, 40, false, true));
        assert!(changed);
        let f = opt.body(id).unwrap();
        assert_eq!(used_slots(f).len(), 301, "the two marked slots share, the 300 others keep their own");
        assert_eq!(markers(f), 0);
    }

    #[test]
    #[ignore = "timing: cargo test -p forge-opt --release --lib -- --ignored --nocapture stress_wide_cfgs"]
    fn stress_wide_cfgs() {
        for (n, blocks, marked, in_entry) in [
            (8192, 16384, false, true),
            (8192, 65536, false, true),
            (8192, 16384, false, false),
            (8192, 65536, false, false),
            (8192, 16384, true, true),
            (8192, 65536, true, true),
            (2048, 4096, false, false),
        ] {
            let m = parse_module(&wide_function(n, blocks, marked, in_entry)).unwrap();
            let id = m.decls.func_by_name("f").unwrap();
            let mut m2 = m.clone();
            let decls = m2.decls.clone();
            let cx = PassCtx { decls: &decls, level: OptLevel::O3, attrs: None };
            let t = std::time::Instant::now();
            let changed = crate::run_pass("stack_color", m2.bodies[id.index()].as_mut().unwrap(), &cx);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let f = m2.body(id).unwrap();
            eprintln!("stress {n} slots (marked {marked}, entry {in_entry}) x {blocks} blocks: stack_color {ms:.1} ms, changed {changed}, {} slots used", used_slots(f).len());
            verify_module(&m2).unwrap();
            assert_eq!(markers(f), 0);
        }
    }

    #[test]
    fn memory_budget_shrinks_the_candidates() {
        // 3 sets x 40k blocks leave room for 8 words (512 slots) under the memory budget.
        assert_eq!(fitting(4096, 40_000), 512);
        assert_eq!(fitting(4096, 400_000), 0);
        assert_eq!(fitting(100, 10), 100);
    }

    fn canary_buffer_src(extra: &str) -> String {
        format!(
            r#"
decl @use(ptr) import
func @f() export {{
  stack_protector basic
  ss0 = slot 4096 align 1
  ss1 = slot 4096 align 8
  ss2 = slot 4096 align 1
block0:
  lifetime_start ss0
  a = stack_addr ss0
  call @use(a)
  lifetime_end ss0
  lifetime_start ss1
  b = stack_addr ss1
  call @use(b)
  lifetime_end ss1
{extra}
  return
}}
"#
        )
    }

    #[test]
    fn basic_stack_protector_keeps_its_byte_buffer() {
        let basic_buffer = |f: &Function| used_slots(f).iter().any(|s| StackProtector::is_basic_buffer(&f.slots[s.index()]));
        // A lone buffer beside a disjoint word slot: neither may take the other in.
        let (orig, opt, id, _) = color(&canary_buffer_src(""));
        assert!(basic_buffer(orig.body(id).unwrap()));
        let f = opt.body(id).unwrap();
        assert!(basic_buffer(f), "{opt}");
        assert_eq!(used_slots(f).len(), 2, "{opt}");
        // Two disjoint buffers still share, at alignment 1.
        let (_, opt, id, _) = color(&canary_buffer_src("  lifetime_start ss2\n  c = stack_addr ss2\n  call @use(c)\n  lifetime_end ss2"));
        let f = opt.body(id).unwrap();
        assert!(basic_buffer(f), "{opt}");
        assert_eq!(used_slots(f).len(), 2, "{opt}");
        // Without the protector the word slot and the buffers all share.
        let (_, opt, id, _) = color(&canary_buffer_src("").replace("  stack_protector basic\n", ""));
        assert_eq!(used_slots(opt.body(id).unwrap()).len(), 1, "{opt}");
    }
}
