//! Stack coloring: slots whose live ranges never meet share storage (docs/architecture.md, "Stack slot lifetimes").

use forge_ir::*;
use smallvec::SmallVec;

use crate::PassCtx;

/// Most slots colored at once (the conflict matrix is `n * n` bits); the rest keep their own storage.
const MAX_COLORED: usize = 8192;

const NONE: u32 = u32::MAX;
const MULTI: u32 = u32::MAX - 1;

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

/// Pointer provenance: the slot each value points into (`NONE`, a slot index, or `MULTI`).
struct Provenance {
    src: Vec<u32>,
    off: Vec<Option<i64>>,
    escaped: Vec<bool>,
}

impl Provenance {
    fn escape(&mut self, s: u32) {
        if s < MULTI {
            self.escaped[s as usize] = true;
        }
    }

    fn merge(&mut self, a: u32, b: u32) -> u32 {
        match (a, b) {
            (NONE, x) | (x, NONE) => x,
            (x, y) if x == y => x,
            (x, y) => {
                self.escape(x);
                self.escape(y);
                MULTI
            }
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

    fn compute(f: &Function, rpo: &[Block]) -> Self {
        let mut p = Provenance { src: vec![NONE; f.values.len()], off: vec![None; f.values.len()], escaped: vec![false; f.slots.len()] };
        loop {
            let mut changed = false;
            for &b in rpo {
                for &i in f.block_insts(b) {
                    changed |= p.step(f, i);
                }
            }
            if !changed {
                break;
            }
        }
        p
    }

    fn step(&mut self, f: &Function, i: Inst) -> bool {
        let d = *f.inst(i);
        match d {
            InstData::StackAddr { slot, offset } => self.define(f.first_result(i), slot.index() as u32, Some(offset.into())),
            InstData::Binary { op, args: [a, b] } if matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor) => {
                let (sa, sb) = (self.of(f, a), self.of(f, b));
                if sa == NONE && sb == NONE {
                    return false;
                }
                let s = self.merge(sa, sb);
                let konst = |v: Value| match f.value_inst_data(v) {
                    Some(&InstData::Iconst { imm, .. }) => Some(imm),
                    _ => None,
                };
                let off = match op {
                    BinaryOp::Iadd if sb == NONE => self.offset(f, a).zip(konst(b)).and_then(|(o, k)| o.checked_add(k)),
                    BinaryOp::Iadd if sa == NONE => self.offset(f, b).zip(konst(a)).and_then(|(o, k)| o.checked_add(k)),
                    BinaryOp::Isub if sb == NONE => self.offset(f, a).zip(konst(b)).and_then(|(o, k)| o.checked_sub(k)),
                    _ => None,
                };
                self.define(f.first_result(i), s, off)
            }
            InstData::Unary { op: UnaryOp::NonNull | UnaryOp::Bitcast, arg, .. } => {
                let s = self.of(f, arg);
                if s == NONE {
                    return false;
                }
                let off = self.offset(f, arg);
                self.define(f.first_result(i), s, off)
            }
            InstData::Select { args: [a, b], .. } => {
                let (sa, sb) = (self.of(f, a), self.of(f, b));
                if sa == NONE && sb == NONE {
                    return false;
                }
                let s = self.merge(sa, sb);
                let off = if self.offset(f, a) == self.offset(f, b) { self.offset(f, a) } else { None };
                self.define(f.first_result(i), s, off)
            }
            InstData::Jump { .. } | InstData::Brif { .. } | InstData::Switch { .. } | InstData::Invoke { .. } => {
                let mut changed = false;
                f.for_each_dest(i, |bc| {
                    for (&a, &q) in f.list(bc.args).iter().zip(f.block_params(bc.block)) {
                        let (s, off) = (self.of(f, a), self.offset(f, a));
                        if s == NONE {
                            continue;
                        }
                        let qs = self.src[q.index()];
                        let noff = if qs == NONE || self.off[q.index()] == off { off } else { None };
                        let ns = self.merge(qs, s);
                        changed |= self.define(q, ns, noff);
                    }
                });
                changed
            }
            _ => false,
        }
    }
}

/// What instruction `i` does to slots (`out`), given each value's provenance.
fn events(f: &Function, cx: &PassCtx, prov: &mut Provenance, idx: &[u32], marked: &[bool], i: Inst, out: &mut SmallVec<[Ev; 4]>) {
    let d = *f.inst(i);
    let slot_of = |p: &Provenance, v: Value| -> Option<u32> {
        let s = p.of(f, v);
        (s < MULTI).then_some(s)
    };
    let mut unknown = false;
    let access = |p: &Provenance, out: &mut SmallVec<[Ev; 4]>, addr: Value, read: bool, write: Option<bool>| -> bool {
        let Some(s) = slot_of(p, addr) else { return true };
        if idx[s as usize] != NONE {
            if read {
                out.push(Ev::Read(idx[s as usize]));
            }
            if let Some(full) = write {
                out.push(Ev::Write(idx[s as usize], full));
            }
        }
        false
    };
    let full = |p: &Provenance, addr: Value, extra: i64, len: Option<u64>| -> bool {
        let Some(s) = slot_of(p, addr) else { return false };
        p.offset(f, addr).and_then(|o| o.checked_add(extra)) == Some(0) && len.is_some_and(|n| n >= u64::from(f.slots[s as usize].size))
    };
    match d {
        InstData::StackAddr { slot, .. } => {
            let s = idx[slot.index()];
            if s != NONE && !marked[slot.index()] {
                out.push(Ev::Addr(s));
            }
        }
        InstData::LifetimeStart { slot } => {
            if idx[slot.index()] != NONE {
                out.push(Ev::Start(idx[slot.index()]));
            }
        }
        InstData::LifetimeEnd { slot } => {
            if idx[slot.index()] != NONE {
                out.push(Ev::End(idx[slot.index()]));
            }
        }
        InstData::Binary { op, args: [a, b] } => {
            if !matches!(op, BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Band | BinaryOp::Bor) {
                prov.escape(prov.of(f, a));
                prov.escape(prov.of(f, b));
            }
        }
        InstData::Unary { op, arg, .. } => {
            if !matches!(op, UnaryOp::NonNull | UnaryOp::Bitcast) {
                prov.escape(prov.of(f, arg));
            }
        }
        InstData::Select { cond, .. } => {
            prov.escape(prov.of(f, cond));
        }
        InstData::Icmp { cc, args: [a, b] } => {
            let is_zero = |v: Value| matches!(f.value_inst_data(v), Some(&InstData::Iconst { imm: 0, .. }));
            let is_inbounds = |p: &Provenance, v: Value| {
                let Some(s) = slot_of(p, v) else { return false };
                p.offset(f, v).is_some_and(|o| o >= 0 && o <= i64::from(f.slots[s as usize].size))
            };
            if !(matches!(cc, IntCC::Eq | IntCC::Ne)
                && ((is_inbounds(prov, a) && is_zero(b)) || (is_inbounds(prov, b) && is_zero(a))))
            {
                for v in [a, b] {
                    let s = prov.of(f, v);
                    if s < MULTI {
                        if idx[s as usize] != NONE {
                            out.push(Ev::Observe(idx[s as usize]));
                        }
                    } else if s == MULTI {
                        unknown = true;
                    }
                }
            }
        }
        InstData::Brif { cond, .. } => {
            prov.escape(prov.of(f, cond));
        }
        InstData::Switch { arg, .. } => {
            prov.escape(prov.of(f, arg));
        }
        InstData::Jump { .. } | InstData::Invoke { .. } => {}
        InstData::Load { addr, .. } | InstData::AtomicLoad { addr, .. } => unknown |= access(prov, out, addr, true, None),
        InstData::Store { value, addr, offset, flags: _ } => {
            prov.escape(prov.of(f, value));
            let ty = f.value_type(value);
            let whole = full(prov, addr, offset.into(), Some(u64::from(ty.bytes())));
            unknown |= access(prov, out, addr, false, Some(whole));
        }
        InstData::AtomicStore { value, addr, .. } => {
            prov.escape(prov.of(f, value));
            unknown |= access(prov, out, addr, false, Some(false));
        }
        InstData::AtomicRmw { addr, value, .. } => {
            prov.escape(prov.of(f, value));
            unknown |= access(prov, out, addr, true, Some(false));
        }
        InstData::AtomicCas { addr, expected, replacement, .. } => {
            prov.escape(prov.of(f, expected));
            prov.escape(prov.of(f, replacement));
            unknown |= access(prov, out, addr, true, Some(false));
        }
        InstData::MemOp { kind, args: [dst, src, len] } => {
            prov.escape(prov.of(f, len));
            let n = match f.value_inst_data(len) {
                Some(&InstData::Iconst { imm, .. }) => Some(imm as u64),
                _ => None,
            };
            match kind {
                MemOpKind::Set => prov.escape(prov.of(f, src)),
                MemOpKind::Copy | MemOpKind::Move => unknown |= access(prov, out, src, true, None),
            }
            let whole = full(prov, dst, 0, n);
            unknown |= access(prov, out, dst, false, Some(whole));
        }
        InstData::Call { callee, args } => {
            unknown = true;
            for (k, &a) in f.list(args).iter().enumerate() {
                let s = prov.of(f, a);
                if s == NONE {
                    continue;
                }
                if s < MULTI && crate::fnattr::summary_of(cx, callee).is_some_and(|sm| sm.arg_nocapture(k)) {
                    if idx[s as usize] != NONE {
                        out.push(Ev::Read(idx[s as usize]));
                        out.push(Ev::Write(idx[s as usize], false));
                    }
                } else {
                    prov.escape(s);
                }
            }
        }
        _ => {
            unknown |= d.reads_memory() || d.writes_memory() || d.is_call();
            let mut esc: SmallVec<[u32; 4]> = SmallVec::new();
            f.for_each_arg(i, |v| esc.push(prov.of(f, v)));
            for s in esc {
                prov.escape(s);
            }
        }
    }
    if unknown {
        out.push(Ev::Unknown);
    }
}

fn color(f: &mut Function, cx: &PassCtx) -> bool {
    let nslots = f.slots.len();
    if nslots < 2 {
        return false;
    }
    let ana = crate::util::analyses_rpo(f);
    let rpo: Vec<Block> = ana.rpo().to_vec();
    let cfg = &ana.cfg;

    // Candidates: addressed slots, the largest first when there are too many.
    let mut addressed = vec![false; nslots];
    let mut marked = vec![false; nslots];
    for &b in &rpo {
        for &i in f.block_insts(b) {
            match *f.inst(i) {
                InstData::StackAddr { slot, .. } => addressed[slot.index()] = true,
                InstData::LifetimeStart { slot } => marked[slot.index()] = true,
                _ => {}
            }
        }
    }
    let mut cands: Vec<usize> = (0..nslots).filter(|&s| addressed[s]).collect();
    if cands.len() < 2 {
        return false;
    }
    cands.sort_unstable_by(|&a, &b| {
        let (sa, sb) = (f.slots[a], f.slots[b]);
        (sb.size, sb.align, a).cmp(&(sa.size, sa.align, b))
    });
    cands.truncate(MAX_COLORED);
    let n = cands.len();
    let mut idx = vec![NONE; nslots];
    for (k, &s) in cands.iter().enumerate() {
        idx[s] = k as u32;
    }
    let nw = n.div_ceil(64);

    // Per-instruction slot events, then per-block transfer functions.
    let mut prov = Provenance::compute(f, &rpo);
    let mut evs: Vec<(u32, Ev)> = Vec::new();
    let mut block_evs: Vec<(u32, u32)> = vec![(0, 0); f.blocks.len()];
    let mut buf: SmallVec<[Ev; 4]> = SmallVec::new();
    for &b in &rpo {
        let first = evs.len() as u32;
        for (pos, &i) in f.block_insts(b).iter().enumerate() {
            buf.clear();
            events(f, cx, &mut prov, &idx, &marked, i, &mut buf);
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
    let nb = f.blocks.len();
    let mut open_in = vec![0u64; nb * nw];
    let mut wr_in = vec![0u64; nb * nw];
    let mut open = vec![0u64; nw];
    let mut wr = vec![0u64; nw];
    loop {
        let mut changed = false;
        for &b in &rpo {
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
            let r = b.index() * nw..(b.index() + 1) * nw;
            rd.copy_from_slice(&rd_out[r]);
            bwd(block_events(b), &mut rd);
            for &p in cfg.preds(b) {
                let r = p.index() * nw..(p.index() + 1) * nw;
                changed |= or_into(&mut rd_out[r], &rd);
            }
        }
        if !changed {
            break;
        }
    }

    // Conflicts, recorded where a slot is touched against everything live there.
    let mut conflict = vec![0u64; n * nw];
    let mut snaps: Vec<u64> = Vec::new();
    let mut live_b = vec![0u64; nw];
    let mut live_a = vec![0u64; nw];
    let mut touched: SmallVec<[u32; 4]> = SmallVec::new();
    let mut observed: SmallVec<[u32; 2]> = SmallVec::new();
    let mut open_before = vec![0u64; nw];
    for &b in &rpo {
        let be = block_events(b);
        if be.is_empty() {
            continue;
        }
        // Group the events by instruction; snapshot the read set before and after each group.
        let mut groups: SmallVec<[(usize, usize); 16]> = SmallVec::new();
        let mut k = 0;
        while k < be.len() {
            let mut z = k + 1;
            while z < be.len() && be[z].0 == be[k].0 {
                z += 1;
            }
            groups.push((k, z));
            k = z;
        }
        snaps.clear();
        snaps.resize(groups.len() * 2 * nw, 0);
        rd.copy_from_slice(&rd_out[b.index() * nw..(b.index() + 1) * nw]);
        for (g, &(a, z)) in groups.iter().enumerate().rev() {
            snaps[(2 * g + 1) * nw..(2 * g + 2) * nw].copy_from_slice(&rd);
            bwd(&be[a..z], &mut rd);
            snaps[2 * g * nw..(2 * g + 1) * nw].copy_from_slice(&rd);
        }
        open.copy_from_slice(&open_in[b.index() * nw..(b.index() + 1) * nw]);
        wr.copy_from_slice(&wr_in[b.index() * nw..(b.index() + 1) * nw]);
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
                let rb = &snaps[2 * g * nw..(2 * g + 1) * nw];
                for w in 0..nw {
                    live_b[w] = (open[w] & esc[w]) | (rb[w] & wr[w]);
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
                    let row = &mut conflict[s as usize * nw..(s as usize + 1) * nw];
                    for w in 0..nw {
                        row[w] |= open[w] & esc[w];
                    }
                }
            }
            if !observed.is_empty() {
                for &s in &observed {
                    let row = &mut conflict[s as usize * nw..(s as usize + 1) * nw];
                    or_into(row, &open);
                    for &t in &observed {
                        set(row, t);
                    }
                }
            }
            let structural = grp.iter().any(|(_, e)| !matches!(e, Ev::Unknown));
            if accesses {
                let ra = &snaps[(2 * g + 1) * nw..(2 * g + 2) * nw];
                for w in 0..nw {
                    live_a[w] = (open[w] & esc[w]) | (ra[w] & wr[w]) | live_b[w];
                }
                for &s in &touched {
                    set(&mut live_a, s);
                }
                for &s in &touched {
                    or_into(&mut conflict[s as usize * nw..(s as usize + 1) * nw], &live_a);
                }
                if unknown && dirty {
                    for w in 0..nw {
                        let mut x = open_before[w] & esc[w];
                        while x != 0 {
                            let s = w * 64 + x.trailing_zeros() as usize;
                            x &= x - 1;
                            or_into(&mut conflict[s * nw..(s + 1) * nw], &live_a);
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
    }

    // Greedy coloring, largest first, into the first compatible color.
    struct Color {
        rep: usize,
        size: u32,
        align: u32,
        members: Vec<u64>,
        rows: Vec<u64>,
    }
    let mut colors: Vec<Color> = Vec::new();
    let mut remap: Vec<StackSlot> = (0..nslots).map(StackSlot::new).collect();
    let mut changed = false;
    for (k, &s) in cands.iter().enumerate() {
        let sd = f.slots[s];
        let row = &conflict[k * nw..(k + 1) * nw];
        let fits = |c: &Color| {
            c.size >= sd.size
                && (c.align >= sd.align || sd.align <= 16)
                && !c.members.iter().zip(row).any(|(m, r)| m & r != 0)
                && !has(&c.rows, k as u32)
        };
        let picked = colors
            .iter()
            .position(|c| c.size == sd.size && c.align == sd.align && fits(c))
            .or_else(|| colors.iter().position(|c| c.align >= sd.align && fits(c)))
            .or_else(|| colors.iter().position(fits));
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
}
