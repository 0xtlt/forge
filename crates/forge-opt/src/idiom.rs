//! Loop idioms (`loop_idiom`) and switch lowering (`switch_to_branches`).
//!
//! Recognizes:
//! - Indexed (`p < n` / `p != n`), countdown (`c != 0`), and x86-64 `notrap`
//!   pointer-walk fill loops writing a single repeated byte -> `memset`.
//! - Forward element-copy loops (`load` + `store` advancing by element size) ->
//!   `memcpy` (when proven apart) or `memmove` (when destination starts below
//!   source by a constant offset); post-loop header param uses become `p0 + step * t`.
//! - `switch_to_branches`: folds `Ordering` tests, eliminates `unreachable_traps`
//!   defaults, lowers sparse character-set switches to 1/2-word bit tests or
//!   x86-64 loop-hoisted two-mask checks, and converts <=3-cluster switches to `brif`s.

use forge_ir::analysis::Cfg;
use forge_ir::*;

use crate::PassCtx;
use crate::alias::{AliasInfo, Base, Loc, loc};
use crate::util::*;

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let x86_64 = cx.decls.x86_64;
    let mut changed = false;
    for (h, b) in crate::vectorize::two_block_loops(f) {
        changed |= try_memset(f, h, b, x86_64) || try_memset_countdown(f, h, b, x86_64);
    }
    if changed {
        remove_unreachable_blocks(f);
        // `try_memset_countdown` aliases the post-loop induction value.
        resolve_aliases(f);
    }
    changed | copy_loops(f, cx)
}

const MAX_COPY_BODY: usize = 48;

fn copy_loops(f: &mut Function, cx: &PassCtx) -> bool {
    let copies = |f: &Function| {
        f.layout_insts().any(|(_, i)| {
            matches!(*f.inst(i), InstData::Store { value, .. } if matches!(f.value_inst_data(f.resolve(value)), Some(InstData::Load { .. })))
        })
    };
    if !copies(f) {
        return false;
    }
    let mut cfg = Cfg::compute(f);
    let mut changed = false;
    for chain in crate::vectorize::chain_loops(f, &cfg) {
        if try_copy(f, cx, &cfg, &chain) {
            changed = true;
            remove_unreachable_blocks(f);
            cfg = Cfg::compute(f);
        }
    }
    changed
}

/// Returns `c` if `v` equals `p + c`, tracing through `nonnull` and constant offsets.
pub(crate) fn step_from(f: &Function, mut v: Value, p: Value) -> Option<i64> {
    let mut c = 0i64;
    for _ in 0..8 {
        v = f.resolve(v);
        if v == p {
            return Some(c);
        }
        match *f.value_inst_data(v)? {
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => v = arg,
            InstData::Binary { op: BinaryOp::Iadd, args: [a, b] } => {
                let (a, b) = (f.resolve(a), f.resolve(b));
                if let Some(k) = iconst_sext(f, b) {
                    c = c.wrapping_add(k);
                    v = a;
                } else {
                    c = c.wrapping_add(iconst_sext(f, a)?);
                    v = b;
                }
            }
            InstData::Binary { op: BinaryOp::Isub, args: [a, b] } => {
                c = c.wrapping_sub(iconst_sext(f, f.resolve(b))?);
                v = a;
            }
            _ => return None,
        }
    }
    None
}

struct CopyLoop<'a> {
    chain: &'a [Block],
    body: Vec<Inst>,
    params: Vec<Value>,
    steps: Vec<i64>,
}

impl CopyLoop<'_> {
    fn defines(&self, f: &Function, v: Value) -> bool {
        match f.value_def(f.resolve(v)) {
            ValueDef::Param(b, _) => self.chain.contains(&b),
            ValueDef::Result(i, _) => self.body.contains(&i) || f.block_insts(self.chain[0]).contains(&i),
            ValueDef::Alias(_) => true,
        }
    }

    fn param(&self, f: &Function, v: Value) -> Option<usize> {
        let v = f.resolve(v);
        self.params.iter().position(|&p| p == v)
    }

    /// Per-iteration linear delta of `v` (modulo pointer width), if affine in header params.
    fn delta(&self, f: &Function, v: Value, fuel: &mut u32) -> Option<i64> {
        *fuel = fuel.checked_sub(1)?;
        if let Some(k) = self.param(f, v) {
            return Some(self.steps[k]);
        }
        if !self.defines(f, v) {
            return Some(0);
        }
        match *f.value_inst_data(f.resolve(v))? {
            InstData::Iconst { .. } => Some(0),
            InstData::Unary { op: UnaryOp::NonNull, arg, .. } => self.delta(f, arg, fuel),
            InstData::Binary { op: BinaryOp::Iadd, args: [x, y] } => Some(self.delta(f, x, fuel)?.wrapping_add(self.delta(f, y, fuel)?)),
            InstData::Binary { op: BinaryOp::Isub, args: [x, y] } => Some(self.delta(f, x, fuel)?.wrapping_sub(self.delta(f, y, fuel)?)),
            InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } => {
                let c = iconst_of(f, f.resolve(c))?.1;
                (c < u128::from(f.ptr_ty().bits())).then_some(())?;
                Some(self.delta(f, x, fuel)?.wrapping_shl(c as u32))
            }
            _ => None,
        }
    }

    /// Materializes `v`'s initial-iteration value from `entry` header-param values.
    fn at_entry(&self, f: &mut Function, v: Value, entry: &[Value], out: &mut Vec<Inst>) -> Value {
        let v = f.resolve(v);
        if let Some(k) = self.param(f, v) {
            return entry[k];
        }
        if !self.defines(f, v) {
            return v;
        }
        let ty = f.value_type(v);
        let data = match *f.value_inst_data(v).unwrap() {
            InstData::Unary { op, ty, arg } => InstData::Unary { op, ty, arg: self.at_entry(f, arg, entry, out) },
            InstData::Binary { op, args: [x, y] } => {
                let x = self.at_entry(f, x, entry, out);
                InstData::Binary { op, args: [x, self.at_entry(f, y, entry, out)] }
            }
            constant => constant,
        };
        let (i, r) = make1(f, data, ty);
        out.push(i);
        r
    }
}

/// True when `a` and `b` are proven to access disjoint underlying objects.
fn apart(f: &Function, cfg: &Cfg, a: &Loc, b: &Loc) -> bool {
    let (Base::Val(x), Base::Val(y)) = (a.base, b.base) else { return false };
    crate::vectorize::noalias_roots(f, cfg).is_some_and(|roots| roots[x.index()].proven() && roots[y.index()].proven())
        && !AliasInfo::compute(f).may_alias(a, b)
}

fn try_copy(f: &mut Function, cx: &PassCtx, cfg: &Cfg, chain: &[Block]) -> bool {
    let (h, latch) = (chain[0], chain[chain.len() - 1]);
    let pty = f.ptr_ty();
    let params = f.block_params(h).to_vec();
    if params.iter().any(|&p| f.value_type(p) != pty)
        || chain.iter().any(|&b| f.entry_block() == Some(b))
        || chain[1..].iter().any(|&b| !f.block_params(b).is_empty())
        // Avoid rewriting libc's own memcpy/memmove into self-recursion.
        || matches!(f.name.as_str(), "memcpy" | "memmove")
    {
        return false;
    }
    let body: Vec<Inst> = chain[1..].iter().flat_map(|&b| f.block_insts(b).iter().copied()).collect();
    if body.len() > MAX_COPY_BODY {
        return false;
    }
    let norm = |x: i64| if f.ptr_32 { i64::from(x as i32) } else { x };
    let Some(InstData::Jump { dest }) = f.terminator(latch).map(|t| *f.inst(t)) else { return false };
    if dest.block != h || f.list(dest.args).len() != params.len() {
        return false;
    }
    let Some(steps) = params.iter().zip(f.list(dest.args)).map(|(&p, &next)| step_from(f, next, p).map(norm)).collect::<Option<Vec<i64>>>() else {
        return false;
    };
    let lp = CopyLoop { chain, body, params, steps };
    let (&ht, hbody) = f.block_insts(h).split_last().unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let (stay_true, exit) = match (then_dest.block == chain[1], else_dest.block == chain[1]) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    if !hbody.iter().all(|&i| matches!(f.inst(i), InstData::Icmp { .. } | InstData::Iconst { .. })) {
        return false;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else { return false };
    let (iv, n) = match (cc, stay_true) {
        (IntCC::Ult, true) | (IntCC::Uge, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if lp.param(f, x).is_some() => (x, y),
        (IntCC::Ugt, true) | (IntCC::Ule, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if lp.param(f, y).is_some() => (y, x),
        _ => return false,
    };
    let (iv, n) = (lp.param(f, iv).unwrap(), f.resolve(n));
    let ne_form = matches!(cc, IntCC::Ne | IntCC::Eq);
    if lp.steps[iv] != 1 || lp.defines(f, n) {
        return false;
    }
    // Side exits are only permitted when proven unreachable (`unreachable_traps`).
    for (k, &b) in chain.iter().enumerate().skip(1).take(chain.len() - 2) {
        match f.terminator(b).map(|t| *f.inst(t)) {
            Some(InstData::Jump { .. }) => {}
            Some(InstData::Brif { then_dest, else_dest, .. }) => {
                let side = if then_dest.block == chain[k + 1] { else_dest } else { then_dest };
                if !cx.decls.unreachable_traps || !never_reached(f, &side) {
                    return false;
                }
            }
            _ => return false,
        }
    }
    let (mut load, mut store) = (None, None);
    for &i in &lp.body {
        match *f.inst(i) {
            InstData::Iconst { .. }
            | InstData::Icmp { .. }
            | InstData::Unary { op: UnaryOp::NonNull, .. }
            | InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Isub | BinaryOp::Ishl, .. }
            | InstData::Jump { .. }
            | InstData::Brif { .. } => {}
            InstData::Load { .. } if load.is_none() => load = Some(i),
            InstData::Store { .. } if store.is_none() => store = Some(i),
            _ => return false,
        }
    }
    let (Some(load), Some(store)) = (load, store) else { return false };
    let InstData::Load { ty, flags: lf, addr: la, offset: lo } = *f.inst(load) else { return false };
    let InstData::Store { flags: sf, value, addr: sa, offset: so } = *f.inst(store) else { return false };
    // On ptr32, require `notrap` so the byte-length shift cannot wrap around the 32-bit address space.
    if f.resolve(value) != f.first_result(load)
        || !matches!(ty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || [lf, sf].iter().any(|fl| fl.contains(MemFlags::VOLATILE) || (f.ptr_32 && !fl.contains(MemFlags::NOTRAP)))
    {
        return false;
    }
    let size = ty.bytes();
    let mut fuel = 64;
    for addr in [la, sa] {
        if lp.delta(f, addr, &mut fuel).map(norm) != Some(i64::from(size)) {
            return false;
        }
    }
    let exit_args: Vec<Value> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
    let mut live = vec![false; lp.params.len()];
    for &a in &exit_args {
        match lp.param(f, a) {
            Some(k) => live[k] = true,
            None if lp.defines(f, a) => return false,
            None => {}
        }
    }
    for &blk in &f.layout {
        if chain.contains(&blk) {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| match lp.param(f, v) {
                Some(k) => live[k] = true,
                None => bad |= lp.defines(f, v),
            });
            if bad {
                return false;
            }
        }
    }
    let mut entries: Vec<(Inst, usize)> = Vec::new();
    for &blk in &f.layout {
        if blk == latch {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        entries.extend((0..num_edges(f, t)).filter(|&e| edge(f, t, e).block == h).map(|e| (t, e)));
    }
    if entries.is_empty() {
        return false;
    }
    let entry_args: Option<Vec<Value>> = match entries[..] {
        [(t, e)] => Some(f.list(edge(f, t, e).args).iter().map(|&v| f.resolve(v)).collect()),
        _ => None,
    };
    let kind = if apart(f, cfg, &loc(f, la, i64::from(lo), u64::MAX), &loc(f, sa, i64::from(so), u64::MAX)) {
        MemOpKind::Copy
    } else {
        // Constant negative distance (dst < src) reads each byte before overwriting it -> memmove.
        match crate::vectorize::const_addr_diff(f, la, lo, sa, so, entry_args.as_deref().map(|a| (h, a))) {
            Some(d) if d < 0 => MemOpKind::Move,
            _ => return false,
        }
    };
    let g = f.create_block();
    let merged = entry_args.is_none();
    let entry: Vec<Value> = entry_args.unwrap_or_else(|| lp.params.iter().map(|_| f.append_block_param(g, pty)).collect());
    let mut gi: Vec<Inst> = Vec::new();
    let ins = |f: &mut Function, gi: &mut Vec<Inst>, d: InstData| {
        let (i, v) = make1(f, d, pty);
        gi.push(i);
        v
    };
    let binary = |op, x, y| InstData::Binary { op, args: [x, y] };
    let trips = if iconst_of(f, entry[iv]).is_some_and(|(_, k)| k == 0) {
        n
    } else {
        let top = if ne_form { n } else { ins(f, &mut gi, binary(BinaryOp::Umax, n, entry[iv])) };
        ins(f, &mut gi, binary(BinaryOp::Isub, top, entry[iv]))
    };
    let addr = |f: &mut Function, gi: &mut Vec<Inst>, a: Value, offset: i32| {
        let a = lp.at_entry(f, a, &entry, gi);
        if offset == 0 {
            return a;
        }
        let oc = ins(f, gi, const_data(pty, offset as i64 as u64 as u128).unwrap());
        ins(f, gi, binary(BinaryOp::Iadd, a, oc))
    };
    let src = addr(f, &mut gi, la, lo);
    let dst = addr(f, &mut gi, sa, so);
    let len = if size == 1 {
        trips
    } else {
        let sc = ins(f, &mut gi, const_data(pty, u128::from(size.trailing_zeros())).unwrap());
        ins(f, &mut gi, binary(BinaryOp::Ishl, trips, sc))
    };
    gi.push(f.make_inst(InstData::MemOp { kind, args: [dst, src, len] }, &[]));
    let finals: Vec<Value> = (0..entry.len())
        .map(|k| match lp.steps[k] {
            _ if !live[k] => entry[k],
            0 => entry[k],
            1 => ins(f, &mut gi, binary(BinaryOp::Iadd, entry[k], trips)),
            step => {
                let sc = ins(f, &mut gi, const_data(pty, step as u64 as u128).unwrap());
                let total = ins(f, &mut gi, binary(BinaryOp::Imul, trips, sc));
                ins(f, &mut gi, binary(BinaryOp::Iadd, entry[k], total))
            }
        })
        .collect();
    let out: Vec<Value> = exit_args.iter().map(|&a| lp.param(f, a).map_or(a, |k| finals[k])).collect();
    let ec = f.block_call(exit.block, &out);
    gi.push(f.make_inst(InstData::Jump { dest: ec }, &[]));
    for i in gi {
        f.append_inst(g, i);
    }
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at, g);
    for (t, e) in entries {
        if merged {
            edge_mut(f, t, e).block = g;
        } else {
            let bc = f.block_call(g, &[]);
            *edge_mut(f, t, e) = bc;
        }
    }
    let subst: Vec<(Value, Value)> = lp.params.iter().copied().zip(finals.iter().copied()).collect();
    for blk in f.layout.clone() {
        if chain.contains(&blk) || blk == g {
            continue;
        }
        for i in f.block_insts(blk).to_vec() {
            let mut reads = false;
            f.for_each_arg(i, |v| reads |= lp.param(f, v).is_some());
            if reads {
                resolve_args(f, i);
                f.map_args(i, |v| subst.iter().find(|s| s.0 == v).map_or(v, |s| s.1));
            }
        }
    }
    true
}

/// Repeated byte value written by every iteration of a fill loop.
#[derive(Copy, Clone, PartialEq, Eq)]
pub(crate) enum FillByte {
    Invariant(Value),
    Constant(u8),
}

impl FillByte {
    pub(crate) fn from_store(f: &Function, value: Value, invariant: bool) -> Option<Self> {
        let value = f.resolve(value);
        let ty = f.value_type(value);
        if ty == Type::I8 && invariant {
            return Some(Self::Invariant(value));
        }
        let (_, bits) = const_of(f, value)?;
        let byte = bits as u8;
        (1..ty.bytes()).all(|i| (bits >> (8 * i)) as u8 == byte).then_some(Self::Constant(byte))
    }

    pub(crate) fn materialize(self, f: &mut Function, insts: &mut Vec<Inst>) -> Value {
        match self {
            Self::Invariant(v) => v,
            Self::Constant(byte) => {
                let (i, v) = make_const(f, Type::I8, u128::from(byte)).unwrap();
                insts.push(i);
                v
            }
        }
    }
}

/// Pointer-walk fill (`while p != end { *p = k; p += sizeof(T); }`).
/// Requires `NOTRAP` so `p != end` implies `p < end` with `(end - p) % sizeof(T) == 0` and no wraparound.
#[allow(clippy::too_many_arguments)]
fn memset_pointer_walk(f: &mut Function, h: Block, b: Block, p: Value, end: Value, store: Inst, exit: Block, exit_args: &[Value]) -> bool {
    if exit == h || exit == b {
        return false;
    }
    let InstData::Store { flags, value, offset, .. } = *f.inst(store) else { return false };
    let vty = f.value_type(value);
    if flags.contains(MemFlags::VOLATILE)
        || !flags.contains(MemFlags::NOTRAP)
        || !matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64 | Type::F32 | Type::F64)
    {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    if in_loop(f, end) || exit_args.iter().any(|&a| in_loop(f, a)) {
        return false;
    }
    let invariant = !in_loop(f, value);
    let Some(byte) = FillByte::from_store(f, value, invariant) else { return false };
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= in_loop(f, f.resolve(v)));
            if bad {
                return false;
            }
        }
    }
    let pty = f.ptr_ty();
    f.blocks[h.index()].insts.clear();
    let m = f.create_block();
    let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ne, args: [p, end] }, Type::I8);
    f.append_inst(h, ci);
    let mc = f.block_call(m, &[]);
    let ec = f.block_call(exit, exit_args);
    let br = f.make_inst(InstData::Brif { cond: cv, then_dest: mc, else_dest: ec }, &[]);
    f.append_inst(h, br);
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at + 1, m);
    let mut mi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut mi);
    let (li, len) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [end, p] }, pty);
    mi.push(li);
    let mut dst = p;
    if offset != 0 {
        let (oi, oc) = make1(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        let (ai, av) = make1(f, InstData::Binary { op: BinaryOp::Iadd, args: [p, oc] }, pty);
        mi.extend([oi, ai]);
        dst = av;
    }
    mi.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [dst, k, len] }, &[]));
    let ec2 = f.block_call(exit, exit_args);
    mi.push(f.make_inst(InstData::Jump { dest: ec2 }, &[]));
    for i in mi {
        f.append_inst(m, i);
    }
    true
}

fn try_memset(f: &mut Function, h: Block, b: Block, x86_64: bool) -> bool {
    if f.name == "memset" {
        return false;
    }
    let hp = f.block_params(h);
    if hp.len() != 1 || f.entry_block() == Some(b) {
        return false;
    }
    let p = hp[0];
    let pty = f.ptr_ty();
    if f.value_type(p) != pty {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    let hi = f.block_insts(h);
    let (&ht, hbody) = hi.split_last().unwrap();
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let (stay_true, exit) = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    if !hbody.iter().all(|&i| {
        matches!(f.inst(i), InstData::Icmp { .. } | InstData::Iconst { .. })
            || (x86_64 && matches!(f.inst(i), InstData::Fconst { .. }))
    }) {
        return false;
    }
    let Some(&InstData::Icmp { cc, args: [x, y] }) = f.value_inst_data(f.resolve(cond)) else { return false };
    let (x, y) = (f.resolve(x), f.resolve(y));
    let n = match (cc, stay_true) {
        (IntCC::Ult, true) | (IntCC::Uge, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if x == p => y,
        (IntCC::Ugt, true) | (IntCC::Ule, false) | (IntCC::Ne, true) | (IntCC::Eq, false) if y == p => x,
        _ => return false,
    };
    let ne_form = matches!(cc, IntCC::Ne | IntCC::Eq);
    if in_loop(f, n) || f.list(exit.args).iter().any(|&a| in_loop(f, a)) {
        return false;
    }
    let bi: Vec<Inst> = f
        .block_insts(b)
        .iter()
        .copied()
        .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. }) && !(x86_64 && matches!(f.inst(i), InstData::Fconst { .. })))
        .collect();
    let Some((&bt, brest)) = bi.split_last() else { return false };
    let InstData::Jump { dest } = *f.inst(bt) else { return false };
    if dest.block != h || f.list(dest.args).len() != 1 {
        return false;
    }
    let next = f.resolve(f.list(dest.args)[0]);
    let mut store = None;
    let mut defs: Vec<Inst> = Vec::new();
    for &i in brest {
        match f.inst(i) {
            InstData::Store { .. } if store.is_none() => store = Some(i),
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. } => defs.push(i),
            _ => return false,
        }
    }
    let Some(store) = store else { return false };
    let InstData::Store { flags, value, addr: sa, offset } = *f.inst(store) else { return false };
    let addr = f.resolve(sa);
    let def_in = |f: &Function, v: Value| defs.iter().copied().find(|&i| f.first_result(i) == v);
    let Some(ni) = def_in(f, next) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [i0, i1] } = *f.inst(ni) else { return false };
    let (i0, i1) = (f.resolve(i0), f.resolve(i1));
    let one = if i0 == p { i1 } else if i1 == p { i0 } else { return false };
    // Gated to x86-64: AArch64 prefers inline NEON vector fills over memset calls.
    let vsize = u128::from(f.value_type(value).bytes());
    if x86_64 && addr == p && ne_form && defs.len() == 1 && iconst_of(f, one).map(|x| x.1) == Some(vsize) {
        let exit_args: Vec<Value> = f.list(exit.args).to_vec();
        return memset_pointer_walk(f, h, b, p, n, store, exit.block, &exit_args);
    }
    if iconst_of(f, one).map(|x| x.1) != Some(1) {
        return false;
    }
    let Some(adi) = def_in(f, addr) else { return false };
    if adi == ni {
        return false;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(adi) else { return false };
    let (a0, a1) = (f.resolve(a0), f.resolve(a1));
    let scaled = |f: &Function, v: Value| -> Option<(u32, Option<Inst>)> {
        if v == p {
            return Some((0, None));
        }
        let si = def_in(f, v)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } = *f.inst(si) else { return None };
        let c = iconst_of(f, f.resolve(c))?.1;
        (f.resolve(x) == p && (1..=3).contains(&c)).then_some((c as u32, Some(si)))
    };
    let (base, (shift, shi)) = if let Some(s) = scaled(f, a1) {
        (a0, s)
    } else if let Some(s) = scaled(f, a0) {
        (a1, s)
    } else {
        return false;
    };
    if defs.len() != 2 + shi.is_some() as usize || in_loop(f, base) {
        return false;
    }
    // On ptr32, require `notrap` so `(n - p0) << s` cannot wrap around 32-bit address space.
    let vty = f.value_type(value);
    let ok_ty = matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || (x86_64 && matches!(vty, Type::F32 | Type::F64));
    if flags.contains(MemFlags::VOLATILE)
        || (f.ptr_32 && !flags.contains(MemFlags::NOTRAP))
        || !ok_ty
        || vty.bytes() != 1 << shift
    {
        return false;
    }
    let Some(byte) = FillByte::from_store(f, value, !in_loop(f, value)) else { return false };
    let mut from_zero = f.entry_block() != Some(h);
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= in_loop(f, f.resolve(v)));
            if bad {
                return false;
            }
        }
        if from_zero && let Some(t) = f.terminator(blk) {
            f.for_each_dest(t, |bc| {
                if bc.block == h {
                    from_zero &= matches!(f.list(bc.args), &[v] if iconst_of(f, v).is_some_and(|(_, k)| k == 0));
                }
            });
        }
    }
    let p0 = p;
    let exit_args: Vec<Value> = f.list(exit.args).to_vec();
    f.blocks[h.index()].insts.clear();
    let m = if from_zero {
        // Zero-length memop touches no memory even if `base` is dangling.
        h
    } else {
        let m = f.create_block();
        let (ci, cv) = make1(f, InstData::Icmp { cc: if ne_form { IntCC::Ne } else { IntCC::Ult }, args: [p0, n] }, Type::I8);
        f.append_inst(h, ci);
        let mc = f.block_call(m, &[]);
        let ec = f.block_call(exit.block, &exit_args);
        let br = f.make_inst(InstData::Brif { cond: cv, then_dest: mc, else_dest: ec }, &[]);
        f.append_inst(h, br);
        let at = f.layout.iter().position(|&x| x == h).unwrap();
        f.layout.insert(at + 1, m);
        m
    };
    let mut mi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut mi);
    let mut ins = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = make1(f, d, ty);
        mi.push(i);
        v
    };
    let mut lv = if from_zero { n } else { ins(f, InstData::Binary { op: BinaryOp::Isub, args: [n, p0] }, pty) };
    let mut idx = p0;
    if shift != 0 {
        let sc = ins(f, const_data(pty, u128::from(shift)).unwrap(), pty);
        lv = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [lv, sc] }, pty);
        if !from_zero {
            idx = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sc] }, pty);
        }
    }
    let mut av = if from_zero { base } else { ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, pty) };
    if offset != 0 {
        let oc = ins(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, oc] }, pty);
    }
    let ms = f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [av, k, lv] }, &[]);
    let ec2 = f.block_call(exit.block, &exit_args);
    let j = f.make_inst(InstData::Jump { dest: ec2 }, &[]);
    mi.push(ms);
    mi.push(j);
    for i in mi {
        f.append_inst(m, i);
    }
    true
}

/// Bottom-tested countdown fill: `H(c, i)` stores and tests `c`, `B` decrements `c`.
fn try_memset_countdown(f: &mut Function, h: Block, b: Block, x86_64: bool) -> bool {
    if f.name == "memset" {
        return false;
    }
    let hp = f.block_params(h).to_vec();
    let pty = f.ptr_ty();
    if hp.len() != 2 || hp.iter().any(|&p| f.value_type(p) != pty) || matches!(f.entry_block(), Some(e) if e == h || e == b) {
        return false;
    }
    let in_loop = |f: &Function, v: Value| match f.value_def(f.resolve(v)) {
        ValueDef::Param(pb, _) => pb == h || pb == b,
        ValueDef::Result(i, _) => f.block_insts(h).contains(&i) || f.block_insts(b).contains(&i),
        ValueDef::Alias(_) => true,
    };
    let no_consts = |f: &Function, blk: Block| -> Vec<Inst> {
        f.block_insts(blk)
            .iter()
            .copied()
            .filter(|&i| !matches!(f.inst(i), InstData::Iconst { .. }) && !(x86_64 && matches!(f.inst(i), InstData::Fconst { .. })))
            .collect()
    };
    let [dec, bt] = no_consts(f, b)[..] else { return false };
    let InstData::Jump { dest } = *f.inst(bt) else { return false };
    let InstData::Binary { op, args: [d0, d1] } = *f.inst(dec) else { return false };
    let back: Vec<Value> = f.list(dest.args).iter().map(|&v| f.resolve(v)).collect();
    if dest.block != h || back.len() != 2 {
        return false;
    }
    let cn = f.first_result(dec);
    let ci = if back[0] == cn {
        0
    } else if back[1] == cn {
        1
    } else {
        return false;
    };
    let (c, p, next) = (hp[ci], hp[1 - ci], back[1 - ci]);
    let (d0, d1) = (f.resolve(d0), f.resolve(d1));
    let is_const = |f: &Function, v: Value, k: u64| iconst_of(f, v).map(|x| x.1) == Some(u128::from(k & pty.mask()));
    let steps_down = match op {
        BinaryOp::Iadd => (d0 == c && is_const(f, d1, u64::MAX)) || (d1 == c && is_const(f, d0, u64::MAX)),
        BinaryOp::Isub => d0 == c && is_const(f, d1, 1),
        _ => false,
    };
    if !steps_down {
        return false;
    }
    let hi = no_consts(f, h);
    let Some((&ht, hbody)) = hi.split_last() else { return false };
    let InstData::Brif { cond, then_dest, else_dest } = *f.inst(ht) else { return false };
    let cond = f.resolve(cond);
    let (stay_true, exit) = match (then_dest.block == b, else_dest.block == b) {
        (true, false) => (true, else_dest),
        (false, true) => (false, then_dest),
        _ => return false,
    };
    let mut test = None;
    if cond != c {
        let Some(ti) = f.value_inst(cond) else { return false };
        let InstData::Icmp { cc, args: [x, y] } = *f.inst(ti) else { return false };
        let (x, y) = (f.resolve(x), f.resolve(y));
        let zero = if x == c { y } else if y == c { x } else { return false };
        if !is_const(f, zero, 0) || cc != if stay_true { IntCC::Ne } else { IntCC::Eq } {
            return false;
        }
        test = Some(ti);
    } else if !stay_true {
        return false;
    }
    let mut store = None;
    let mut defs: Vec<Inst> = Vec::new();
    for &i in hbody {
        match f.inst(i) {
            InstData::Store { .. } if store.is_none() => store = Some(i),
            InstData::Binary { op: BinaryOp::Iadd | BinaryOp::Ishl, .. } => defs.push(i),
            InstData::Icmp { .. } if Some(i) == test => {}
            _ => return false,
        }
    }
    let Some(store) = store else { return false };
    let InstData::Store { flags, value, addr: sa, offset } = *f.inst(store) else { return false };
    let addr = f.resolve(sa);
    let def_in = |f: &Function, v: Value| defs.iter().copied().find(|&i| f.first_result(i) == v);
    let Some(ni) = def_in(f, next) else { return false };
    let InstData::Binary { op: BinaryOp::Iadd, args: [i0, i1] } = *f.inst(ni) else { return false };
    let (i0, i1) = (f.resolve(i0), f.resolve(i1));
    let one = if i0 == p { i1 } else if i1 == p { i0 } else { return false };
    if !is_const(f, one, 1) {
        return false;
    }
    let Some(adi) = def_in(f, addr) else { return false };
    if adi == ni {
        return false;
    }
    let InstData::Binary { op: BinaryOp::Iadd, args: [a0, a1] } = *f.inst(adi) else { return false };
    let (a0, a1) = (f.resolve(a0), f.resolve(a1));
    let scaled = |f: &Function, v: Value| -> Option<(u32, Option<Inst>)> {
        if v == p {
            return Some((0, None));
        }
        let si = def_in(f, v)?;
        let InstData::Binary { op: BinaryOp::Ishl, args: [x, c] } = *f.inst(si) else { return None };
        let c = iconst_of(f, f.resolve(c))?.1;
        (f.resolve(x) == p && (1..=3).contains(&c)).then_some((c as u32, Some(si)))
    };
    let (base, (shift, shi)) = if let Some(s) = scaled(f, a1) {
        (a0, s)
    } else if let Some(s) = scaled(f, a0) {
        (a1, s)
    } else {
        return false;
    };
    if defs.len() != 2 + shi.is_some() as usize || in_loop(f, base) {
        return false;
    }
    // Require `notrap` so `c0 + 1` cannot wrap around.
    let vty = f.value_type(value);
    let ok_ty = matches!(vty, Type::I8 | Type::I16 | Type::I32 | Type::I64)
        || (x86_64 && matches!(vty, Type::F32 | Type::F64));
    if flags.contains(MemFlags::VOLATILE)
        || !flags.contains(MemFlags::NOTRAP)
        || !ok_ty
        || vty.bytes() != 1 << shift
    {
        return false;
    }
    let Some(byte) = FillByte::from_store(f, value, !in_loop(f, value)) else { return false };
    let exit_args: Vec<Value> = f.list(exit.args).iter().map(|&v| f.resolve(v)).collect();
    if exit_args.iter().any(|&a| a != next && in_loop(f, a)) {
        return false;
    }
    for &blk in &f.layout {
        if blk == h || blk == b {
            continue;
        }
        for &i in f.block_insts(blk) {
            let mut bad = false;
            f.for_each_arg(i, |v| bad |= f.resolve(v) != next && in_loop(f, v));
            if bad {
                return false;
            }
        }
    }
    let g = f.create_block();
    let mut c0 = f.append_block_param(g, pty);
    let mut p0 = f.append_block_param(g, pty);
    if ci == 1 {
        std::mem::swap(&mut c0, &mut p0);
    }
    let mut gi: Vec<Inst> = Vec::new();
    let k = byte.materialize(f, &mut gi);
    let mut ins = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = make1(f, d, ty);
        gi.push(i);
        v
    };
    let one = ins(f, const_data(pty, 1).unwrap(), pty);
    let trips = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [c0, one] }, pty);
    let end = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [p0, trips] }, pty);
    let (mut lv, mut idx) = (trips, p0);
    if shift != 0 {
        let sc = ins(f, const_data(pty, u128::from(shift)).unwrap(), pty);
        lv = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [trips, sc] }, pty);
        idx = ins(f, InstData::Binary { op: BinaryOp::Ishl, args: [p0, sc] }, pty);
    }
    let mut av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [base, idx] }, pty);
    if offset != 0 {
        let oc = ins(f, const_data(pty, offset as i64 as u64 as u128).unwrap(), pty);
        av = ins(f, InstData::Binary { op: BinaryOp::Iadd, args: [av, oc] }, pty);
    }
    gi.push(f.make_inst(InstData::MemOp { kind: MemOpKind::Set, args: [av, k, lv] }, &[]));
    let out: Vec<Value> = exit_args.iter().map(|&a| if a == next { end } else { a }).collect();
    let ec = f.block_call(exit.block, &out);
    gi.push(f.make_inst(InstData::Jump { dest: ec }, &[]));
    for i in gi {
        f.append_inst(g, i);
    }
    let at = f.layout.iter().position(|&x| x == h).unwrap();
    f.layout.insert(at, g);
    for blk in f.layout.clone() {
        if blk == b || blk == g {
            continue;
        }
        let Some(t) = f.terminator(blk) else { continue };
        for e in 0..num_edges(f, t) {
            if edge(f, t, e).block == h {
                edge_mut(f, t, e).block = g;
            }
        }
    }
    f.replace_uses(next, end);
    true
}

/// True if `bc` targets a single-instruction `trap 1` block (unreachable under `unreachable_traps`).
fn never_reached(f: &Function, bc: &BlockCall) -> bool {
    let insts = f.block_insts(bc.block);
    f.list(bc.args).is_empty() && insts.len() == 1 && matches!(*f.inst(insts[0]), InstData::Trap { code } if code.0 == 1)
}

/// Promotes the most frequent switch destination to default when the default is an unreachable `trap 1`.
fn unreachable_default(f: &mut Function, t: Inst, table: SwitchRef) -> bool {
    let data = &f.switches[table.index()];
    if !never_reached(f, &data.default) || data.cases.is_empty() {
        return false;
    }
    let same = |f: &Function, a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
    // Keep unreachable default on dense multi-way dispatches so the backend can omit the bounds check.
    let mut ordered = data.cases.clone();
    ordered.sort_by_key(|c| c.0);
    let range = ordered.last().unwrap().0.wrapping_sub(ordered[0].0).wrapping_add(1);
    let clusters = 1 + ordered.windows(2).filter(|w| !same(f, &w[0].1, &w[1].1)).count();
    if clusters >= 4 && range != 0 && range <= 3 * ordered.len() as u64 && range <= 1 << 16 {
        return false;
    }
    let mut best = (0usize, data.cases[0].1);
    for &(_, bc) in data.cases.iter() {
        let n = data.cases.iter().filter(|c| same(f, &c.1, &bc)).count();
        if n >= best.0 {
            best = (n, bc);
        }
    }
    let dest = best.1;
    // First duplicate case key wins (`SwitchData`): deduplicate so dropping the first never revives a shadowed duplicate.
    let mut seen = rustc_hash::FxHashSet::default();
    let mut cases: Vec<(u64, BlockCall)> = Vec::with_capacity(data.cases.len());
    for &(k, bc) in data.cases.iter() {
        if seen.insert(k) && !same(f, &bc, &dest) {
            cases.push((k, bc));
        }
    }
    if cases.is_empty() {
        f.insts[t.index()] = InstData::Jump { dest };
        return true;
    }
    let data = &mut f.switches[table.index()];
    data.cases = cases;
    data.default = dest;
    true
}

/// Lowers `t` to a range guard plus a 1- or 2-word bitmask membership test.
#[allow(clippy::too_many_arguments)]
fn bit_test(f: &mut Function, b: Block, t: Inst, x: Value, base: u64, top: u64, set: u128, hit: BlockCall, miss: BlockCall, word32: bool) {
    let ty = f.value_type(x);
    let mut new: Vec<Inst> = Vec::new();
    let d = if base == 0 {
        x
    } else {
        let (ci, cv) = make_const(f, ty, base as u128).unwrap();
        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [x, cv] }, ty);
        new.extend([ci, si]);
        sv
    };
    let (ki, kv) = make_const(f, ty, top as u128).unwrap();
    let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [d, kv] }, Type::I8);
    new.extend([ki, qi]);
    let tb = f.create_block();
    f.blocks[tb.index()].cold = f.blocks[b.index()].cold;
    let hitv: Vec<Value> = f.list(hit.args).to_vec();
    let missv: Vec<Value> = f.list(miss.args).to_vec();
    let tc = f.block_call(tb, &[]);
    let mc = f.block_call(miss.block, &missv);
    let br = f.make_inst(InstData::Brif { cond: qv, then_dest: tc, else_dest: mc }, &[]);
    let p = f.block_insts(b).iter().position(|&i| i == t).unwrap();
    f.blocks[b.index()].insts.splice(p..p + 1, new.into_iter().chain(std::iter::once(br)));
    let wty = if word32 && top < 32 && ty != Type::I64 { Type::I32 } else { Type::I64 };
    let d64 = if ty == wty {
        d
    } else {
        let (i, v) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: wty, arg: d }, wty);
        f.append_inst(tb, i);
        v
    };
    let (si, low) = make_const(f, wty, (set as u64 & wty.mask()) as u128).unwrap();
    f.append_inst(tb, si);
    let word = if top < 64 {
        low
    } else {
        let (si, high) = make_const(f, Type::I64, set >> 64).unwrap();
        let (ki, limit) = make_const(f, ty, 64).unwrap();
        let (ci, first) = make1(f, InstData::Icmp { cc: IntCC::Ult, args: [d, limit] }, Type::I8);
        let (wi, word) = make1(f, InstData::Select { cond: first, args: [low, high] }, Type::I64);
        for i in [si, ki, ci, wi] {
            f.append_inst(tb, i);
        }
        word
    };
    // Shift counts wrap modulo the word width in Forge IR.
    let (hi, hv) = make1(f, InstData::Binary { op: BinaryOp::Ushr, args: [word, d64] }, wty);
    let (oi, ov) = make_const(f, wty, 1).unwrap();
    let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [hv, ov] }, wty);
    for i in [hi, oi, bi] {
        f.append_inst(tb, i);
    }
    let hc = f.block_call(hit.block, &hitv);
    let mc2 = f.block_call(miss.block, &missv);
    let br2 = f.make_inst(InstData::Brif { cond: bv, then_dest: hc, else_dest: mc2 }, &[]);
    f.append_inst(tb, br2);
    let at = f.layout.iter().position(|&blk| blk == b).unwrap();
    f.layout.insert(at + 1, tb);
}

/// Lowers a sparse 3-way byte switch in a small call-free loop to a shared range guard
/// plus two loop-hoisted 64-bit masks. Distinct edge args count as distinct destinations.
fn two_sparse_masks(
    f: &mut Function, b: Block, t: Inst, arg: Value, cases: &[(u64, BlockCall)],
    default: BlockCall, analysis: (&forge_ir::analysis::DomTree, &forge_ir::analysis::LoopInfo, &mut [usize]),
) -> bool {
    let (dt, loops, added_blocks) = analysis;
    if !matches!(f.value_type(arg), Type::I8 | Type::I16 | Type::I32 | Type::I64) {
        return false;
    }
    let same = |a: BlockCall, c: BlockCall| a.block == c.block && f.list(a.args) == f.list(c.args);
    let mut groups: Vec<(BlockCall, u64)> = Vec::new();
    let mut seen = 0u64;
    for &(key, dest) in cases {
        let bit = 1u64 << key;
        if seen & bit != 0 {
            return false;
        }
        seen |= bit;
        if same(dest, default) {
            continue;
        }
        if let Some((_, mask)) = groups.iter_mut().find(|(d, _)| same(*d, dest)) {
            *mask |= bit;
        } else {
            groups.push((dest, bit));
            if groups.len() > 2 {
                return false;
            }
        }
    }
    if groups.len() != 2 || groups.iter().any(|(_, mask)| mask.count_ones() < 2) {
        return false;
    }
    let Some(li) = loops.block_loop[b.index()] else { return false };
    let lp = &loops.loops[li as usize];
    if lp.blocks.len() + added_blocks[li as usize] > 12 || lp.blocks.iter().any(|&bb| f.block_insts(bb).iter().any(|&i| f.inst(i).is_call())) {
        return false;
    }
    let Some(pre) = dt.idom(lp.header) else { return false };
    if lp.blocks.contains(&pre) || f.blocks[pre.index()].cold {
        return false;
    }

    groups.sort_by_key(|(_, mask)| std::cmp::Reverse(mask.count_ones()));
    let top = u64::from(63 - (groups[0].1 | groups[1].1).leading_zeros());
    let ty = f.value_type(arg);
    let first = f.create_block();
    let second = f.create_block();
    for bb in [first, second] {
        f.blocks[bb.index()].cold = f.blocks[b.index()].cold;
    }
    let (ki, kv) = make_const(f, ty, top.into()).unwrap();
    let (ci, cv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [arg, kv] }, Type::I8);
    let first_call = f.block_call(first, &[]);
    let guard = f.make_inst(InstData::Brif { cond: cv, then_dest: first_call, else_dest: default }, &[]);
    let at = f.block_insts(b).iter().position(|&i| i == t).unwrap();
    f.blocks[b.index()].insts.splice(at..at + 1, [ki, ci, guard]);

    let mut masks = Vec::new();
    for (_, bits) in &groups {
        let (mi, mv) = make_const(f, Type::I64, u128::from(*bits)).unwrap();
        let at = f.end_insert_pos(pre);
        f.blocks[pre.index()].insts.insert(at, mi);
        masks.push(mv);
    }
    let idx = if ty == Type::I64 {
        arg
    } else {
        let (ci, cv) = make1(f, InstData::Unary { op: UnaryOp::Uext, ty: Type::I64, arg }, Type::I64);
        f.append_inst(first, ci);
        cv
    };
    let second_call = f.block_call(second, &[]);
    for (k, bb) in [first, second].into_iter().enumerate() {
        let (oi, ov) = make_const(f, Type::I64, 1).unwrap();
        let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [ov, idx] }, Type::I64);
        let (bi, bv) = make1(f, InstData::Binary { op: BinaryOp::Band, args: [masks[k], sv] }, Type::I64);
        for i in [oi, si, bi] {
            f.append_inst(bb, i);
        }
        let miss = if k == 0 { second_call } else { default };
        let branch = f.make_inst(InstData::Brif { cond: bv, then_dest: groups[k].0, else_dest: miss }, &[]);
        f.append_inst(bb, branch);
    }
    let at = f.layout.iter().position(|&bb| bb == b).unwrap();
    f.layout.splice(at + 1..at + 1, [first, second]);
    let mut current = Some(li);
    while let Some(id) = current {
        added_blocks[id as usize] += 2;
        current = loops.loops[id as usize].parent;
    }
    true
}

/// Collects the finite set of possible values of `v` (up to 8) through constants, `ord3`, and params.
fn few_values(f: &Function, v: Value, cfg: &mut Option<forge_ir::analysis::Cfg>, depth: u32, out: &mut Vec<u128>) -> bool {
    let v = f.resolve(v);
    let add = |out: &mut Vec<u128>, x: u128| {
        if !out.contains(&x) {
            out.push(x);
        }
    };
    if let Some((_, c)) = iconst_of(f, v) {
        add(out, c);
        return true;
    }
    if let Some((_, _, _, vals)) = crate::instcombine::ord3(f, v, 0) {
        vals.iter().for_each(|&x| add(out, x));
        return true;
    }
    let ValueDef::Param(b, k) = f.value_def(v) else { return false };
    if depth == 0 || Some(b) == f.entry_block() {
        return false;
    }
    let preds: Vec<Block> = cfg.get_or_insert_with(|| forge_ir::analysis::Cfg::compute(f)).preds(b).to_vec();
    if preds.is_empty() {
        return false;
    }
    for p in preds {
        let Some(t) = f.terminator(p) else { return false };
        let mut args: Vec<Value> = Vec::new();
        f.for_each_dest(t, |bc| {
            if bc.block == b {
                args.push(f.list(bc.args)[k as usize]);
            }
        });
        if args.is_empty() || !args.into_iter().all(|a| few_values(f, a, cfg, depth - 1, out)) {
            return false;
        }
    }
    out.len() <= 8
}

/// Folds constant tests of 3-way `Ordering` values (and selects on folded conditions).
fn fold_ordering_tests(f: &mut Function) -> bool {
    let mut changed = false;
    let mut cfg = None;
    let mut vals: Vec<u128> = Vec::new();
    let mut selects: Vec<(Block, Inst)> = Vec::new();
    for bi in 0..f.layout.len() {
        let b = f.layout[bi];
        for k in 0..f.block_insts(b).len() {
            let i = f.block_insts(b)[k];
            let (cc, t, c) = match *f.inst(i) {
                InstData::Icmp { cc, args: [x, y] } => {
                    if let Some((_, c)) = iconst_of(f, f.resolve(y)) {
                        (cc, x, c)
                    } else if let Some((_, c)) = iconst_of(f, f.resolve(x)) {
                        (cc.swap(), y, c)
                    } else {
                        continue;
                    }
                }
                InstData::Select { .. } => {
                    selects.push((b, i));
                    continue;
                }
                _ => continue,
            };
            let ty = f.value_type(t);
            let known = match crate::instcombine::ord_test(f, t, |v| crate::fold::icmp(cc, ty, v, c)) {
                Some(Err(cmp)) => {
                    f.insts[i.index()] = cmp;
                    changed = true;
                    continue;
                }
                Some(Ok(r)) => Some(r),
                None if matches!(f.value_def(f.resolve(t)), ValueDef::Param(..)) => {
                    vals.clear();
                    let test = |v: u128| crate::fold::icmp(cc, ty, v, c);
                    (few_values(f, t, &mut cfg, 2, &mut vals) && !vals.is_empty() && vals.iter().all(|&v| test(v) == test(vals[0]))).then(|| test(vals[0]))
                }
                None => None,
            };
            if let Some(r) = known {
                f.insts[i.index()] = InstData::Iconst { ty: Type::I8, imm: r as i64 };
                changed = true;
            }
        }
    }
    if !changed {
        return false;
    }
    let mut replaced = false;
    for (b, i) in selects {
        let InstData::Select { cond, args: [x, y] } = *f.inst(i) else { continue };
        if let Some((_, c)) = iconst_of(f, f.resolve(cond)) {
            let r = f.first_result(i);
            f.replace_uses(r, if c != 0 { x } else { y });
            f.blocks[b.index()].insts.retain(|&j| j != i);
            replaced = true;
        }
    }
    if replaced {
        resolve_aliases(f);
    }
    true
}

/// Lowers eligible `switch` instructions into bitmask tests or `brif` chains.
pub fn switch_to_branches(f: &mut Function, cx: &PassCtx) -> bool {
    let mut changed = false;
    let mut dropped = false;
    changed |= fold_ordering_tests(f);
    let mut sparse = Vec::new();
    for b in f.layout.clone() {
        let Some(t) = f.terminator(b) else { continue };
        if let InstData::Brif { cond, then_dest, else_dest } = *f.inst(t)
            && let Some((_, c)) = iconst_of(f, f.resolve(cond))
        {
            f.insts[t.index()] = InstData::Jump { dest: if c != 0 { then_dest } else { else_dest } };
            dropped = true;
            continue;
        }
        if cx.decls.unreachable_traps
            && let InstData::Brif { then_dest, else_dest, .. } = *f.inst(t)
        {
            let (no_then, no_else) = (never_reached(f, &then_dest), never_reached(f, &else_dest));
            if no_then != no_else {
                f.insts[t.index()] = InstData::Jump { dest: if no_then { else_dest } else { then_dest } };
                dropped = true;
            }
            continue;
        }
        let InstData::Switch { mut arg, table } = *f.inst(t) else { continue };
        if cx.decls.unreachable_traps && unreachable_default(f, t, table) {
            dropped = true;
            if !matches!(*f.inst(t), InstData::Switch { .. }) {
                continue;
            }
            if let Some(term) = crate::instcombine::guarded_switch(f, arg, table) {
                f.insts[t.index()] = term;
                let InstData::Switch { arg: new_arg, .. } = term else { continue };
                arg = new_arg;
            }
        }
        let data = f.switches[table.index()].clone();
        if data.cases.len() < 4 && crate::instcombine::ord3(f, arg, 0).is_none() {
            continue;
        }
        let ty = f.value_type(arg);
        if !ty.is_int() || ty.bits() > 64 {
            continue;
        }
        let mut cases = data.cases.clone();
        // Drop case keys outside the zero-extended selector width so they never alias in-range values.
        cases.retain(|c| c.0 <= ty.mask());
        if cases.is_empty() {
            continue;
        }
        cases.sort_by_key(|c| c.0);
        let same = |f: &Function, a: &BlockCall, b: &BlockCall| a.block == b.block && f.list(a.args) == f.list(b.args);
        let mut clusters: Vec<(u64, u64, BlockCall)> = Vec::new();
        for &(v, bc) in &cases {
            match clusters.last_mut() {
                Some((_, hi, d)) if hi.checked_add(1) == Some(v) && same(f, d, &bc) => *hi = v,
                _ => clusters.push((v, v, bc)),
            }
        }
        if clusters.len() >= 2 && clusters.iter().all(|c| same(f, &c.2, &clusters[0].2)) {
            let (min, max) = (cases[0].0, cases[cases.len() - 1].0);
            let two_words = max - min >= 64 && max - min < 128 && clusters.len() >= 6;
            let base = if max < 64 || (two_words && max < 128) { 0 } else { min };
            if max <= ty.mask() && (max - base < 64 || two_words) {
                let set = cases.iter().fold(0u128, |s, c| s | 1 << (c.0 - base));
                bit_test(f, b, t, arg, base, max - base, set, clusters[0].2, data.default, cx.decls.ptr_32);
                changed = true;
                continue;
            }
        }
        if cx.decls.x86_64 && cx.level >= crate::OptLevel::O3
            && f.opt_size == OptSize::None && f.pgo_entry_count.is_none()
            && clusters.len() >= 4 && cases.last().unwrap().0 < 64
        {
            sparse.push((b, t, arg, cases, data.default));
            continue;
        }
        if clusters.len() > 3 {
            continue;
        }
        // wasm32 lowers dense switches to `br_table`.
        let (min, max) = (cases[0].0, cases[cases.len() - 1].0);
        if cx.decls.ptr_32 && clusters.len() >= 2 && max - min < 8 * cases.len() as u64 + 8 {
            continue;
        }
        let mut cur = b;
        let ins_pos = |f: &Function, blk: Block| f.block_insts(blk).len() - usize::from(blk == b);
        for (k, &(lo, hi, dest)) in clusters.iter().enumerate() {
            let mut new: Vec<Inst> = Vec::new();
            let ord = crate::instcombine::ord_test(f, arg, |v| (lo as u128..=hi as u128).contains(&v));
            let cond = if let Some(Err(cmp)) = ord {
                let (qi, qv) = make1(f, cmp, Type::I8);
                new.push(qi);
                qv
            } else if lo == hi {
                let (ci, cv) = make_const(f, ty, lo as u128).unwrap();
                new.push(ci);
                let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Eq, args: [arg, cv] }, Type::I8);
                new.push(qi);
                qv
            } else {
                let sv = if lo == 0 {
                    arg
                } else {
                    let (ci, cv) = make_const(f, ty, lo as u128).unwrap();
                    new.push(ci);
                    let (si, sv) = make1(f, InstData::Binary { op: BinaryOp::Isub, args: [arg, cv] }, ty);
                    new.push(si);
                    sv
                };
                let (ki, kv) = make_const(f, ty, (hi - lo) as u128).unwrap();
                new.push(ki);
                let (qi, qv) = make1(f, InstData::Icmp { cc: IntCC::Ule, args: [sv, kv] }, Type::I8);
                new.push(qi);
                qv
            };
            let hit_args: Vec<Value> = f.list(dest.args).to_vec();
            let hit = f.block_call(dest.block, &hit_args);
            let (miss, next) = if k + 1 < clusters.len() {
                let nb = f.create_block();
                f.blocks[nb.index()].cold = f.blocks[b.index()].cold;
                (f.block_call(nb, &[]), Some(nb))
            } else {
                let dargs: Vec<Value> = f.list(data.default.args).to_vec();
                (f.block_call(data.default.block, &dargs), None)
            };
            let br = f.make_inst(InstData::Brif { cond, then_dest: hit, else_dest: miss }, &[]);
            if cur == b {
                let p = ins_pos(f, b);
                let insts = &mut f.blocks[b.index()].insts;
                insts.splice(p..p + 1, new.into_iter().chain(std::iter::once(br)));
            } else {
                for i in new {
                    f.append_inst(cur, i);
                }
                f.append_inst(cur, br);
            }
            if let Some(nb) = next {
                let at = f.layout.iter().position(|&x| x == cur).unwrap();
                f.layout.insert(at + 1, nb);
                cur = nb;
            }
        }
        changed = true;
    }
    if !sparse.is_empty() {
        use forge_ir::analysis::{DomTree, LoopInfo};
        let cfg = Cfg::compute(f);
        let dt = DomTree::compute(f, &cfg);
        let loops = LoopInfo::compute(f, &cfg, &dt);
        let mut added_blocks = vec![0; loops.loops.len()];
        for (b, t, arg, cases, default) in sparse {
            changed |= two_sparse_masks(f, b, t, arg, &cases, default, (&dt, &loops, &mut added_blocks));
        }
    }
    if dropped {
        crate::util::remove_unreachable_blocks(f);
    }
    changed || dropped
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_util::{check_shared_buf_kernel, fill_bytes, interp_check, opt, parse};
    use crate::OptLevel;
    use forge_interp::{Interpreter, Val};
    use forge_ir::verify::verify_module;

    const BYTE_FILL: &str = "\
func @fill(ptr, i64, i64, i8) export {\n\
block0(base: ptr, start: i64, end: i64, byte: i8):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(start)\n\
block1(i: i64):\n  more = icmp ult i, end\n  brif more, block2, block3\n\
block2:\n  addr = iadd base, i\n  store notrap byte, addr+1\n  next = iadd i, one\n  jump block1(next)\n\
block3: return\n}\n";

    const WORDS: &str = "\
unreachable_traps\n\
func @copy(ptr, i64, ptr, i64) -> i64 export {\n  noalias_args 0 2\n\
block0(src: ptr, words: i64, dst: ptr, bytes: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  two = iconst.i64 2\n  four = iconst.i64 4\n  span = ishl words, two\n  end = iadd src, span\n  jump block1(zero, dst, bytes, src)\n\
block1(i: i64, d: i64, rem: i64, s: i64):\n  more = icmp ugt words, i\n  brif more, block2, block7\n\
block2:\n  i2 = iadd i, one\n  dn = nonnull.i64 d\n  room = icmp ule four, rem\n  brif room, block3, block4\n\
block3:\n  d2 = iadd four, dn\n  back = iconst.i64 -4\n  rem2 = iadd rem, back\n  d3 = nonnull.i64 d2\n  sn = nonnull.i64 s\n  done = icmp eq end, sn\n  brif done, block6, block5\n\
block4: cold trap 1\n\
block5:\n  s2 = iadd four, sn\n  x = load.i32 notrap s\n  store notrap aligned x, d\n  jump block1(i2, d3, rem2, s2)\n\
block6: cold trap 1\n\
block7:\n  read = isub s, src\n  written = isub d, dst\n  a = iadd read, rem\n  b = iadd a, written\n  r = iadd b, i\n  return r\n}\n";

    fn run_idiom(src: &str, x86_64: bool) -> (Module, Module, bool) {
        let mut orig = parse(src);
        orig.decls.x86_64 = x86_64;
        let mut m = orig.clone();
        let changed = run(m.bodies[0].as_mut().unwrap(), &PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None });
        verify_module(&m).unwrap();
        (orig, m, changed)
    }

    fn count_op(m: &Module, op: &str) -> usize {
        let f = m.bodies[0].as_ref().unwrap();
        f.layout_insts().filter(|&(_, i)| f.inst(i).opcode_name() == op).count()
    }

    fn indexed_copy(size: u32, cc: &str, restrict: bool) -> String {
        let (ty, shift) = (format!("i{}", 8 * size), size.trailing_zeros());
        let noalias = if restrict { "  noalias_args 0 1\n" } else { "" };
        format!(
            "func @copy(ptr, ptr, i64, i64) -> i64 export {{\n{noalias}\
             block0(dst: ptr, src: ptr, start: i64, end: i64):\n  one = iconst.i64 1\n  shift = iconst.i64 {shift}\n  jump block1(start)\n\
             block1(i: i64):\n  more = icmp {cc} i, end\n  brif more, block2, block3\n\
             block2:\n  at = ishl i, shift\n  from = iadd src, at\n  x = load.{ty} from+{size}\n  to = iadd at, dst\n  store x, to\n  next = iadd i, one\n  jump block1(next)\n\
             block3: return i\n}}\n"
        )
    }

    #[test]
    fn memset_indexed_countdown_o3_and_self_recursion_guard() {
        for (entry, from_zero) in [("jump block1(zero)", true), ("brif byte, block1(start), block1(zero)", false)] {
            let (orig, m, ch) = run_idiom(&BYTE_FILL.replace("jump block1(start)", entry), false);
            assert!(ch && count_op(&m, "memset") == 1 && count_op(&m, "brif") == if from_zero { 0 } else { 2 });
            let mut vm = Interpreter::new(&m);
            vm.call("fill", &[Val::ptr(0), Val::u64(0), Val::u64(0), Val::i8(-1)]).unwrap();
            let buf = vec![0x55u8; 18];
            for (s, e, b) in [(5, 3, 0x81u8), (3, 3, 0xff), (1, 17, 0xa5), (9, 13, 0)] {
                check_shared_buf_kernel(&orig, &m, "fill", &buf, |p| vec![Val::ptr(p), Val::u64(s), Val::u64(e), Val::i8(b as i8)]);
            }
        }
        assert!(!run_idiom(&BYTE_FILL.replace("store notrap", "store volatile"), false).2);
        assert!(!run_idiom(&BYTE_FILL.replace("store notrap byte", "varying = load.i8 addr\n  store notrap varying"), false).2);

        // O3 pipeline folds indexed `ne` fill to a single branchless memset.
        let ne_src = BYTE_FILL.replace("icmp ult i, end", "icmp ne i, end").replace("jump block1(start)", "jump block1(zero)");
        let (orig, m) = (parse(&ne_src), opt(&ne_src, OptLevel::O3));
        assert_eq!((count_op(&m, "memset"), count_op(&m, "store"), count_op(&m, "brif")), (1, 0, 0));
        let buf = vec![0x55u8; 40];
        for n in [0u64, 1, 3, 5, 31, 38] {
            check_shared_buf_kernel(&orig, &m, "fill", &buf, |p| vec![Val::ptr(p), Val::u64(0), Val::u64(n), Val::i8(-3)]);
        }

        // Countdown fill with swapped header params and returned `next`.
        let cd = "\
func @fill(ptr, i64) -> i64 export {\n\
block0(base: ptr, n: i64):\n  byte = load.i8 base+1\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  jump block1(zero, n)\n\
block1(i: i64, rem: i64):\n  addr = iadd base, i\n  store notrap byte, addr\n  next = iadd i, one\n  brif rem, block2, block3\n\
block2:\n  less = isub rem, one\n  jump block1(next, less)\n\
block3: return next\n}\n";
        let (orig_cd, m_cd, ch_cd) = run_idiom(cd, false);
        assert!(ch_cd && count_op(&m_cd, "memset") == 1);
        let mut cbuf = vec![0u8; 9];
        cbuf[1] = 0x82;
        check_shared_buf_kernel(&orig_cd, &m_cd, "fill", &cbuf, |p| vec![Val::ptr(p), Val::u64(7)]);

        // Never rewrite a function named `@memset` into self-recursion.
        let pw_memset = "\
func @memset(ptr, ptr, i8) export {\n\
block0(p0: ptr, end: ptr, byte: i8): jump block1(p0)\n\
block1(p: ptr):\n  more = icmp ne p, end\n  brif more, block2, block3\n\
block2:\n  store notrap byte, p\n  step = iconst.i64 1\n  next = iadd p, step\n  jump block1(next)\n\
block3: return\n}\n";
        for x86 in [false, true] {
            for src in [BYTE_FILL.replace("@fill", "@memset"), cd.replace("@fill", "@memset"), pw_memset.to_owned()] {
                let (_, m, ch) = run_idiom(&src, x86);
                assert!(!ch && count_op(&m, "memset") == 0);
            }
        }
    }

    #[test]
    fn pointer_walk_float_zero_and_ptr32_fills() {
        let pw = |init: &str, step: u32, off: &str, extra_exit: &str| {
            format!(
                "func @fill(ptr, ptr) {ret}export {{\n\
                 block0(p0: ptr, end: ptr): jump block1(p0)\n\
                 block1(p: ptr):\n  more = icmp ne p, end\n  brif more, block2, block3{extra_exit}\n\
                 block2:\n  {init}\n  store notrap z, p{off}\n  step = iconst.i64 {step}\n  next = iadd p, step\n  jump block1(next)\n\
                 block3{exit_p}: return{exit_r}\n}}\n",
                ret = if extra_exit.is_empty() { "" } else { "-> ptr " },
                exit_p = if extra_exit.is_empty() { "" } else { "(res: ptr)" },
                exit_r = if extra_exit.is_empty() { "" } else { " res" },
            )
        };
        let f32_pw = pw("z = fconst.f32 0x0", 4, "", "");
        assert!(!run_idiom(&f32_pw, false).2);
        let (orig, m, ch) = run_idiom(&f32_pw, true);
        assert!(ch && count_op(&m, "memset") == 1 && count_op(&m, "store") == 0);
        let buf = vec![0x55u8; 24];
        for (s, e) in [(0u64, 0u64), (4, 20)] {
            check_shared_buf_kernel(&orig, &m, "fill", &buf, |p| vec![Val::ptr(p + s), Val::ptr(p + e)]);
        }
        let i8_pw = "\
func @fill(ptr, ptr, i8) export {\n\
block0(p0: ptr, end: ptr, byte: i8): jump block1(p0)\n\
block1(p: ptr):\n  more = icmp ne p, end\n  brif more, block2, block3\n\
block2:\n  store notrap byte, p\n  step = iconst.i64 1\n  next = iadd p, step\n  jump block1(next)\n\
block3: return\n}\n";
        assert!(!run_idiom(i8_pw, false).2 && run_idiom(i8_pw, true).2);

        // Offset +8 with +0.0f64 on x86-64.
        let f64_pw = pw("z = fconst.f64 0x0", 8, "+8", "");
        assert!(!run_idiom(&f64_pw, false).2);
        let (o64, m64, ch64) = run_idiom(&f64_pw, true);
        assert!(ch64);
        check_shared_buf_kernel(&o64, &m64, "fill", &vec![0xaau8; 32], |p| vec![Val::ptr(p), Val::ptr(p + 16)]);

        // Unsound pointer-walk cases: -0.0f32, -0.0f64, trapping store, exit_args using `p`.
        assert!(!run_idiom(&f32_pw.replace("0x0", "0x80000000"), true).2);
        assert!(!run_idiom(&f64_pw.replace("0x0", "0x8000000000000000"), true).2);
        assert!(!run_idiom(&f32_pw.replace("store notrap", "store"), true).2);
        assert!(!run_idiom(&pw("z = fconst.f32 0x0", 4, "", "(p)"), true).2);

        // Indexed f32 +0.0 is x86-64 only; -0.0 rejected.
        let idx_f32 = "\
func @fill(ptr, i64) export {\n\
block0(base: ptr, n: i64):\n  zero = iconst.i64 0\n  one = iconst.i64 1\n  two = iconst.i64 2\n  jump block1(zero)\n\
block1(i: i64):\n  more = icmp ult i, n\n  brif more, block2, block3\n\
block2:\n  off = ishl i, two\n  addr = iadd base, off\n  z = fconst.f32 0x0\n  store notrap z, addr\n  next = iadd i, one\n  jump block1(next)\n\
block3: return\n}\n";
        assert!(!run_idiom(idx_f32, false).2 && run_idiom(idx_f32, true).2);
        assert!(!run_idiom(&idx_f32.replace("0x0", "0x80000000"), true).2);

        // ptr32: i32 lengths, negative offset, trapping store refused, countdown -1, ptr-walk declined off x86-64.
        let fill32 = "\
ptr32\nfunc @fill(i32, i32, i32) export {\n\
block0(base: i32, start: i32, end: i32):\n  one = iconst.i32 1\n  k = iconst.i16 0x0707\n  jump block1(start)\n\
block1(i: i32):\n  more = icmp ult i, end\n  brif more, block2, block3\n\
block2:\n  two = iconst.i32 1\n  idx = ishl i, two\n  addr = iadd base, idx\n  store notrap k, addr-2\n  next = iadd i, one\n  jump block1(next)\n\
block3: return\n}\n";
        let (_, m32, ch32) = run_idiom(fill32, false);
        assert!(ch32);
        let f32 = m32.bodies[0].as_ref().unwrap();
        let [dst, _, len] = f32.layout_insts().find_map(|(_, i)| match *f32.inst(i) { InstData::MemOp { kind: MemOpKind::Set, args } => Some(args), _ => None }).unwrap();
        assert_eq!((f32.value_type(dst), f32.value_type(len)), (Type::I32, Type::I32));
        assert!(f32.layout_insts().any(|(_, i)| matches!(*f32.inst(i), InstData::Iconst { ty: Type::I32, imm: 0xffff_fffe })));
        assert!(!run_idiom(&fill32.replace("store notrap", "store"), false).2);

        let cd32 = "\
ptr32\nfunc @fill(i32, i32) -> i32 export {\n\
block0(base: i32, n: i32):\n  byte = load.i8 base+1\n  zero = iconst.i32 0\n  one = iconst.i32 1\n  minus = iconst.i32 0xffffffff\n  jump block1(zero, n)\n\
block1(i: i32, rem: i32):\n  addr = iadd base, i\n  store notrap byte, addr\n  next = iadd i, one\n  brif rem, block2, block3\n\
block2:\n  less = iadd rem, minus\n  jump block1(next, less)\n\
block3: return next\n}\n";
        assert!(run_idiom(cd32, false).2);
        let pw32 = f32_pw.replace("ptr", "i32").replace("i64", "i32").replace("func @fill", "ptr32\nfunc @fill");
        assert!(!run_idiom(&pw32, false).2);
    }

    #[test]
    fn copy_loops_chunked_indexed_overlap_and_refusals() {
        let mem = fill_bytes(1, 200);
        // 1. Chunked word copy (pass-only + O3) and iterator-exit/noalias refusals.
        let (orig, m, ch) = run_idiom(WORDS, false);
        assert!(ch && (count_op(&m, "memcpy"), count_op(&m, "load"), count_op(&m, "store"), count_op(&m, "brif")) == (1, 0, 0, 0));
        let o3 = opt(WORDS, OptLevel::O3);
        assert_eq!((count_op(&o3, "memcpy"), count_op(&o3, "load"), count_op(&o3, "store")), (1, 0, 0));
        for (words, slack) in [(0u64, 0u64), (0, 3), (1, 2), (5, 1), (16, 3)] {
            check_shared_buf_kernel(&orig, &m, "copy", &mem, |b| vec![Val::ptr(b), Val::u64(words), Val::ptr(b + 81), Val::u64(4 * words + slack)]);
            check_shared_buf_kernel(&orig, &o3, "copy", &mem, |b| vec![Val::ptr(b + 64), Val::u64(words), Val::ptr(b + 1), Val::u64(4 * words + 2)]);
        }
        for bad in [
            WORDS.replace("unreachable_traps\n", ""),
            WORDS.replace("block6: cold trap 1", "block6: cold return zero"),
            WORDS.replace("  noalias_args 0 2\n", ""),
            WORDS.replace("  noalias_args 0 2\n", "  noalias_args 0\n").replace("jump block1(zero, dst, bytes, src)", "jump block1(zero, end, bytes, src)"),
        ] {
            let (_, mb, chb) = run_idiom(&bad, false);
            assert!(!chb && count_op(&mb, "memcpy") + count_op(&mb, "memmove") == 0);
        }

        // 2. Indexed copies of widths 1/2/4/8 x ult/ne.
        for size in [1u32, 2, 4, 8] {
            for cc in ["ult", "ne"] {
                let src = indexed_copy(size, cc, true);
                let (o, m, ch) = run_idiom(&src, false);
                assert!(ch && (count_op(&m, "memcpy"), count_op(&m, "load"), count_op(&m, "store")) == (1, 0, 0));
                let ranges: &[(u64, u64)] = if cc == "ult" { &[(0, 0), (0, 1), (2, 9), (3, 3), (7, 2)] } else { &[(0, 0), (0, 1), (2, 9), (3, 3)] };
                for &(s, e) in ranges {
                    check_shared_buf_kernel(&o, &m, "copy", &mem, |b| vec![Val::ptr(b + 3), Val::ptr(b + 100), Val::u64(s), Val::u64(e)]);
                }
            }
        }

        // 3. Overlapping down -> memmove; overlapping up/same/unknown -> refused.
        let down = indexed_copy(4, "ult", false).replace("to = iadd at, dst", "to = iadd at, src");
        let (od, md, chd) = run_idiom(&down, false);
        assert!(chd && count_op(&md, "memmove") == 1 && count_op(&md, "load") == 0);
        for (s, e) in [(0u64, 0u64), (0, 1), (0, 9), (3, 12), (5, 5)] {
            check_shared_buf_kernel(&od, &md, "copy", &mem, |b| vec![Val::ptr(b), Val::ptr(b + 8), Val::u64(s), Val::u64(e)]);
        }
        let base4 = indexed_copy(4, "ult", true);
        for refused in [
            down.replace("store x, to", "store x, to+12"),
            down.replace("store x, to", "store x, to+4"),
            indexed_copy(4, "ult", false),
            indexed_copy(1, "ult", false).replace("block0(dst:", "  noalias_args 1\nblock0(dst:").replace("to = iadd at, dst", "far = iadd src, end\n  to = iadd at, far"),
            base4.replace("store x, to", "store x, to\n  store x, to+64"),
            base4.replace("store x, to", "y = iadd x, x\n  store y, to"),
            base4.replace("store x, to", "store volatile x, to"),
            base4.replace("x = load.i32 from+4", "x = load.i32 volatile from+4"),
            base4.replace("shift = iconst.i64 2", "shift = iconst.i64 3"),
            base4.replace("one = iconst.i64 1", "one = iconst.i64 2"),
            base4.replace("icmp ult i, end", "icmp slt i, end"),
            base4.replace("block3: return i", "block3:\n  wide = uext.i64 more\n  return wide"),
            base4.replace("next = iadd i, one", "next = isub i, one").replace("icmp ult i, end", "icmp ne i, end"),
        ] {
            assert!(!run_idiom(&refused, false).2, "should refuse:\n{refused}");
        }

        // 4. Merged entries & ptr32 notrap guard.
        let merged = indexed_copy(2, "ult", true).replace("jump block1(start)", "brif start, block1(start), block1(end)");
        let (om, mm, chm) = run_idiom(&merged, false);
        assert!(chm && count_op(&mm, "memcpy") == 1 && count_op(&mm, "load") == 0);
        for (s, e) in [(0u64, 6u64), (2, 6), (6, 6), (9, 4)] {
            check_shared_buf_kernel(&om, &mm, "copy", &mem, |b| vec![Val::ptr(b), Val::ptr(b + 48), Val::u64(s), Val::u64(e)]);
        }
        let p32 = base4.replace("func @copy", "ptr32\nfunc @copy").replace("i64", "i32").replace("ptr,", "i32,").replace(": ptr", ": i32");
        assert!(!run_idiom(&p32, false).2);
        let (_, m32, ch32) = run_idiom(&p32.replace("load.i32 from", "load.i32 notrap from").replace("store x", "store notrap x"), false);
        assert!(ch32);
        let f32 = m32.bodies[0].as_ref().unwrap();
        let args = f32.layout_insts().find_map(|(_, i)| match *f32.inst(i) { InstData::MemOp { kind: MemOpKind::Copy, args } => Some(args), _ => None }).unwrap();
        assert_eq!(args.map(|v| f32.value_type(v)), [Type::I32; 3]);
    }

    #[test]
    fn switch_to_branches_bitmasks_sparse_loops_and_edge_cases() {
        let classify = |ty: Type, keys: &[u64], diff_arg: bool| -> (Module, bool) {
            let cases: String = keys
                .iter()
                .enumerate()
                .map(|(i, k)| format!("{k}: block1({})", if diff_arg && i == 0 { "other" } else { "yes" }))
                .collect::<Vec<_>>()
                .join(", ");
            let src = format!(
                "func @class({ty}) -> i8 export {{\n\
                 block0(x: {ty}):\n  no = iconst.i8 0\n  yes = iconst.i8 1\n  other = iconst.i8 2\n  switch x, block1(no) [{cases}]\n\
                 block1(r: i8): return r\n}}\n"
            );
            let mut m = parse(&src);
            let ch = switch_to_branches(m.bodies[0].as_mut().unwrap(), &PassCtx { decls: &m.decls, level: OptLevel::O3, attrs: None });
            verify_module(&m).unwrap();
            (m, ch)
        };

        // Two-word character sets with wrapping bases, distinct-arg & span refusals, u64::MAX, past-width keys.
        for (ty, base) in [(Type::I8, 0), (Type::I8, 117), (Type::I64, u64::MAX - 127)] {
            let keys = [0, 7, 17, 38, 63, 64, 82, 95, 122, 127].map(|k| base + k);
            let (m, ch) = classify(ty, &keys, false);
            assert!(ch && m.bodies[0].as_ref().unwrap().layout_insts().any(|(_, i)| matches!(m.bodies[0].as_ref().unwrap().inst(i), InstData::Select { .. })));
            let mut vm = Interpreter::new(&m);
            for off in 0..=255u64 {
                let x = base.wrapping_add(off) & ty.mask();
                assert_eq!(vm.call("class", &[Val::new(ty, x.into())]).unwrap()[0].as_u64(), u64::from(keys.contains(&x)));
            }
        }
        assert!(!classify(Type::I32, &[1, 7, 17, 38, 63, 64, 82, 128], true).1);
        assert!(!classify(Type::I32, &[0, 7, 17, 38, 63, 64, 82, 128], false).1);
        let (mmax, chmax) = classify(Type::I64, &[1, 2, u64::MAX, u64::MAX], false);
        assert!(chmax);
        let mut vm = Interpreter::new(&mmax);
        for x in [0u64, 1, 2, 3, u64::MAX - 1, u64::MAX] {
            assert_eq!(vm.call("class", &[Val::new(Type::I64, x.into())]).unwrap()[0].as_u64(), u64::from(matches!(x, 1 | 2 | u64::MAX)));
        }
        for (keys, hits) in [
            (&[5u64, 6, 7, (1 << 32) + 1][..], &[5u64, 6, 7][..]),
            (&[250, 251, 252, u32::MAX as u64, 1 << 32][..], &[250, 251, 252, u32::MAX as u64][..]),
        ] {
            let (mw, chw) = classify(Type::I32, keys, false);
            assert!(chw);
            let mut vm = Interpreter::new(&mw);
            for x in 0..=260u32 {
                assert_eq!(vm.call("class", &[Val::i32(x as i32)]).unwrap()[0].as_u64(), u64::from(hits.contains(&(x as u64))));
            }
        }

        // Shadowed duplicate case keeps its first destination under unreachable_traps.
        let dup = "\
unreachable_traps\nfunc @class(i32) -> i32 export {\n\
block0(x: i32): switch x, block_def [5: block1, 5: block2, 6: block1, 7: block1]\n\
block1:\n  a = iconst.i32 10\n  return a\n\
block2:\n  b = iconst.i32 20\n  return b\n\
block_def: trap 1\n}\n";
        let orig_dup = parse(dup);
        let mut opt_dup = orig_dup.clone();
        assert!(switch_to_branches(opt_dup.bodies[0].as_mut().unwrap(), &PassCtx { decls: &opt_dup.decls, level: OptLevel::O3, attrs: None }));
        verify_module(&opt_dup).unwrap();
        interp_check(&orig_dup, &opt_dup, "class", &[vec![Val::i32(5)], vec![Val::i32(6)], vec![Val::i32(7)]]);

        // Sparse two-destination loop switch + hoist dominance across invoke/catch.
        let sparse_loop = "\
unwind\ndecl @__forge_test_throw(i64) import cold\n\
func @maybe_throw(i64) local {\n\
block0(t: i64): brif t, block1, block2\n\
block1:\n  call @__forge_test_throw(t)\n  trap 1\n\
block2: return\n}\n\
func @class(i8, i32, i64) -> i8 export {\n\
block0(x: i8, n: i32, t: i64):\n  zero = iconst.i8 0\n  one = iconst.i8 1\n  two = iconst.i8 2\n  call @maybe_throw(t)\n  invoke block_n, catch block_c\n\
block_n: jump block1(n, zero)\n\
block_c: cold\n  e = landingpad\n  jump block1(n, zero)\n\
block1(left: i32, flag: i8):\n  done = iconst.i32 0\n  stop = icmp eq left, done\n  brif stop, block4(flag), block2\n\
block2: switch x, block4(flag) [32: block3(two), 9: block3(two), 11: block3(two), 12: block3(two), 10: block3(one), 13: block3(one)]\n\
block3(next: i8):\n  dec = iconst.i32 1\n  left2 = isub left, dec\n  jump block1(left2, next)\n\
block4(r: i8): return r\n}\n";
        let mut orig_sp = parse(sparse_loop);
        orig_sp.decls.x86_64 = true;
        let mut opt_sp = orig_sp.clone();
        let id = opt_sp.decls.func_by_name("class").unwrap();
        let f = opt_sp.bodies[id.index()].as_mut().unwrap();
        assert!(switch_to_branches(f, &PassCtx { decls: &opt_sp.decls, level: OptLevel::O3, attrs: None }));
        assert!(!f.layout_insts().any(|(_, i)| matches!(f.inst(i), InstData::Switch { .. })));
        let entry_insts = f.block_insts(f.entry_block().unwrap());
        assert!(matches!(f.inst(entry_insts[entry_insts.len() - 2]), InstData::Call { .. }));
        verify_module(&opt_sp).unwrap();
        let cases: Vec<Vec<Val>> = [0u64, 9, 10, 11, 12, 13, 32, 33, 63, 64, 255]
            .into_iter()
            .flat_map(|x| [0, 1, 7].into_iter().flat_map(move |n| [0, 1].into_iter().map(move |t| vec![Val::new(Type::I8, x.into()), Val::i32(n), Val::i64(t)])))
            .collect();
        interp_check(&orig_sp, &opt_sp, "class", &cases);
    }
}
