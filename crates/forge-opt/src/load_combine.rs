//! One load for an integer assembled from adjacent smaller ones.
//!
//! ```text
//! a = uext.i32 (load.i8 p)            v = load.i16 p
//! b = uext.i32 (load.i8 p+1)     =>   w = bswap v
//! r = bor (ishl a, 8), b              r = uext.i32 w
//! ```
//! This is how portable code reads integers of a fixed byte order from a
//! buffer (file formats, network packets, `u32::from_be_bytes([b[0], ..])`).
//! The bytes may be in either order, be loads of two or four bytes
//! themselves, and the most significant part may be sign extended.
//!
//! Outside the code of the frontends for C and Go, only the two halves of a
//! 64-bit word are joined ([`joins_any_parts`]).

use forge_ir::*;
use smallvec::SmallVec;

use crate::alias::{Base, decompose};
use crate::{PassCtx, util};

/// Most loads of one integer.
const MAX_PARTS: usize = 8;

/// A load, at `shift` in the assembled integer.
#[derive(Clone, Copy)]
struct Part {
    load: Inst,
    base: Base,
    off: i64,
    bytes: u32,
    shift: u32,
    /// Its bytes are swapped.
    swapped: bool,
    /// Copies of its sign bit fill the bits up to here.
    sign_to: u32,
}

struct Plan {
    block: Block,
    root: Inst,
    /// The load whose address is the lowest, and the load executed last.
    low: Inst,
    last: Inst,
    flags: MemFlags,
    bytes: u32,
    shift: u32,
    swap: bool,
    signed: bool,
}

/// Whether `f` comes from C (the module says so with `join_loads`, or it is
/// Clang's IR, from `forge-llvm-ir`) or from Go: such code reads the integers
/// of a file or a packet byte by byte. Everywhere else, as in Rust code and in
/// what is linked with it, a store may just have written one of the parts, and
/// the wide load would wait for it: the rule there is the one of
/// `vecload::join_bytes`. In particular, keep separately swapped halves as two
/// loads, as in the Rust pipeline.
pub(crate) fn joins_any_parts(f: &Function, decls: &ModuleDecls) -> bool {
    decls.join_loads
        || decls.commute_float_nans && !decls.no_trap_after_noreturn
        || f.sig.call_conv == CallConv::Go
}

pub fn run(f: &mut Function, cx: &PassCtx) -> bool {
    let narrow_loads = (f.layout_insts())
        .filter(|&(_, i)| matches!(f.inst(i), InstData::Load { ty: Type::I8 | Type::I16 | Type::I32, .. }))
        .take(2);
    if narrow_loads.count() < 2 {
        return false;
    }
    let any_parts = joins_any_parts(f, cx.decls);
    let uses = util::use_counts(f);
    let mut plans: Vec<Plan> = Vec::new();
    let mut inner = BitSet::new(f.insts.len());
    for &b in &f.layout {
        let insts = f.block_insts(b);
        // Backwards: the whole of an integer before its halves.
        for (at, &i) in insts.iter().enumerate().rev() {
            if !is_join(f, i) || inner.contains(i.index()) {
                continue;
            }
            let mut nodes: SmallVec<[Inst; 16]> = SmallVec::new();
            let mut parts: SmallVec<[Part; MAX_PARTS]> = SmallVec::new();
            let width = f.value_type(f.first_result(i)).bits();
            if collect_join(f, &uses, i, 0, width, &mut parts, &mut nodes).is_some()
                && (any_parts
                    || parts.len() == 2 && parts.iter().all(|p| p.bytes == 4 && !p.swapped))
                && let Some(p) = plan(f, b, i, &insts[..at], &parts, width)
            {
                nodes.iter().for_each(|n| {
                    inner.insert(n.index());
                });
                plans.push(p);
            }
        }
    }
    if plans.is_empty() {
        return false;
    }
    for p in plans {
        rewrite(f, p);
    }
    util::resolve_aliases(f);
    true
}

/// An instruction that can put two parts together.
fn is_join(f: &Function, i: Inst) -> bool {
    matches!(f.inst(i), InstData::Binary { op: BinaryOp::Bor | BinaryOp::Bxor | BinaryOp::Iadd, .. })
        && matches!(f.value_type(f.first_result(i)), Type::I16 | Type::I32 | Type::I64)
}

/// The parts of both operands of `i`, whose result is `width` bits wide and
/// stands at `shift`.
fn collect_join(f: &Function, uses: &[u32], i: Inst, shift: u32, width: u32, parts: &mut SmallVec<[Part; MAX_PARTS]>, nodes: &mut SmallVec<[Inst; 16]>) -> Option<()> {
    let InstData::Binary { args, .. } = *f.inst(i) else { return None };
    nodes.push(i);
    args.iter().try_for_each(|&a| collect(f, uses, a, shift, 0, width, parts, nodes))
}

/// The parts of `v`, shifted left by `at` in a value of `width` bits that
/// stands at `shift`.
#[allow(clippy::too_many_arguments)]
fn collect(f: &Function, uses: &[u32], v: Value, shift: u32, at: u32, width: u32, parts: &mut SmallVec<[Part; MAX_PARTS]>, nodes: &mut SmallVec<[Inst; 16]>) -> Option<()> {
    let v = f.resolve(v);
    // (What others read has to be computed all the same.)
    if uses[v.index()] != 1 || nodes.len() > 4 * MAX_PARTS {
        return None;
    }
    let ValueDef::Result(i, _) = f.values[v.index()].def else { return None };
    let mut part = |load: Inst, swapped: bool, signed: bool| {
        let InstData::Load { ty, flags, addr, offset } = *f.inst(load) else { return None };
        let bits = ty.bits();
        if !matches!(ty, Type::I8 | Type::I16 | Type::I32) || flags.contains(MemFlags::VOLATILE) || at + bits > width || parts.len() == MAX_PARTS {
            return None;
        }
        let (base, off) = decompose(f, addr, offset.into());
        if base == Base::Unknown {
            return None;
        }
        let shift = shift + at;
        let sign_to = if signed { shift - at + width } else { shift + bits };
        parts.push(Part { load, base, off, bytes: bits / 8, shift, swapped, sign_to });
        Some(())
    };
    match *f.inst(i) {
        InstData::Load { .. } => part(i, false, false),
        InstData::Unary { op: UnaryOp::Bswap, arg, .. } => {
            let l = load_of(f, uses, arg)?;
            part(l, true, false)
        }
        InstData::Unary { op: op @ (UnaryOp::Uext | UnaryOp::Sext), arg, .. } => {
            let signed = op == UnaryOp::Sext;
            if let Some(l) = load_of(f, uses, arg) {
                return part(l, false, signed);
            }
            if let Some(&InstData::Unary { op: UnaryOp::Bswap, arg: x, .. }) = f.value_inst_data(arg)
                && uses[f.resolve(arg).index()] == 1
                && let Some(l) = load_of(f, uses, x)
            {
                return part(l, true, signed);
            }
            let ty = f.value_type(arg);
            // (An extended integer keeps all its bits where it stands.)
            if signed || !ty.is_int() || at + ty.bits() > width {
                return None;
            }
            nodes.push(i);
            collect(f, uses, arg, shift + at, 0, ty.bits(), parts, nodes)
        }
        InstData::Binary { op: BinaryOp::Ishl, args: [x, k] } => {
            let (_, k) = util::iconst_of(f, k)?;
            let k = u32::try_from(k).ok().filter(|&k| at + k < width)?;
            nodes.push(i);
            collect(f, uses, x, shift, at + k, width, parts, nodes)
        }
        InstData::Binary { .. } if at == 0 && is_join(f, i) => collect_join(f, uses, i, shift, width, parts, nodes),
        _ => None,
    }
}

/// The load that only defines `v`.
fn load_of(f: &Function, uses: &[u32], v: Value) -> Option<Inst> {
    let v = f.resolve(v);
    match f.values[v.index()].def {
        ValueDef::Result(i, _) if uses[v.index()] == 1 && matches!(f.inst(i), InstData::Load { .. }) => Some(i),
        _ => None,
    }
}

/// `before`: the instructions before `root` in `block`. `width`: of the
/// assembled integer.
fn plan(f: &Function, block: Block, root: Inst, before: &[Inst], parts: &[Part], width: u32) -> Option<Plan> {
    let mut parts: SmallVec<[Part; MAX_PARTS]> = SmallVec::from_slice(parts);
    parts.sort_by_key(|p| p.shift);
    let (first, top) = (*parts.first()?, *parts.last()?);
    let bytes: u32 = parts.iter().map(|p| p.bytes).sum();
    if parts.len() < 2 || !matches!(bytes, 2 | 4 | 8) || bytes * 8 > width {
        return None;
    }
    // Side by side, and no copies of a sign over the next part.
    if parts.windows(2).any(|w| w[0].base != w[1].base || w[0].shift + 8 * w[0].bytes != w[1].shift || w[0].sign_to > w[1].shift) {
        return None;
    }
    // The least significant part is the first in memory, or the last.
    let up = parts.windows(2).all(|w| w[0].off.checked_add(w[0].bytes.into()) == Some(w[1].off));
    let down = parts.windows(2).all(|w| w[1].off.checked_add(w[1].bytes.into()) == Some(w[0].off));
    // (A byte has no order of its own.)
    if !(up && parts.iter().all(|p| !p.swapped || p.bytes == 1) || down && parts.iter().all(|p| p.swapped || p.bytes == 1)) {
        return None;
    }
    let end = first.shift + 8 * bytes;
    let signed = top.sign_to > end;
    if signed && top.sign_to < width {
        return None;
    }
    // The loads are in this block, and nothing writes memory between them.
    let at = |p: &Part| before.iter().rposition(|&i| i == p.load);
    let mut ends = (usize::MAX, 0);
    for p in &parts {
        let k = at(p)?;
        ends = (ends.0.min(k), ends.1.max(k));
    }
    if before[ends.0..ends.1].iter().any(|&i| {
        let d = f.inst(i);
        d.writes_memory() || d.is_sync_barrier() || matches!(d, InstData::AtomicLoad { .. })
    }) {
        return None;
    }
    let flags = |p: &Part| if let InstData::Load { flags, .. } = *f.inst(p.load) { flags } else { MemFlags::default() };
    let common = parts[1..].iter().fold(flags(&first), |a, p| a.common(flags(p)));
    let flags = common.without(MemFlags::ALIGNED).without(MemFlags::ALIGN16).without(MemFlags::BOOL);
    Some(Plan {
        block,
        root,
        low: if up { first.load } else { top.load },
        last: before[ends.1],
        flags,
        bytes,
        shift: first.shift,
        swap: !up,
        signed,
    })
}

fn rewrite(f: &mut Function, p: Plan) {
    let InstData::Load { addr, offset, .. } = *f.inst(p.low) else { unreachable!("parts are loads") };
    let old = f.first_result(p.root);
    let ty = f.value_type(old);
    let part = Type::int(8 * p.bytes).expect("2, 4 or 8 bytes");
    let (load, mut v) = util::make1(f, InstData::Load { ty: part, flags: p.flags, addr, offset }, part);
    let mut seq: SmallVec<[Inst; 4]> = SmallVec::new();
    let mut then = |f: &mut Function, d: InstData, ty: Type| {
        let (i, v) = util::make1(f, d, ty);
        seq.push(i);
        v
    };
    if p.swap {
        v = then(f, InstData::Unary { op: UnaryOp::Bswap, ty: part, arg: v }, part);
    }
    if part != ty {
        v = then(f, InstData::Unary { op: if p.signed { UnaryOp::Sext } else { UnaryOp::Uext }, ty, arg: v }, ty);
    }
    if p.shift != 0 {
        let (c, k) = util::make_const(f, ty, p.shift.into()).expect("an integer constant");
        seq.push(c);
        let (i, s) = util::make1(f, InstData::Binary { op: BinaryOp::Ishl, args: [v, k] }, ty);
        seq.push(i);
        v = s;
    }
    f.replace_uses(old, v);
    let insts = &mut f.blocks[p.block.index()].insts;
    let at = insts.iter().position(|&i| i == p.root).expect("the integer is in its block");
    insts.splice(at..at + 1, seq);
    let at = insts.iter().position(|&i| i == p.last).expect("in the same block");
    insts.insert(at + 1, load);
}
