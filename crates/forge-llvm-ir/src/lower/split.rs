//! Vectors wider than any register of the target, in pieces that fit one.
//!
//! LLVM's optimizer writes a loop that adds 32-bit integers into a 64-bit sum
//! with `<4 x i64>` on a processor whose registers hold 128 bits, and leaves
//! taking it apart to its code generator. [`split_wide`] does it on the LLVM
//! IR: each value becomes several of its type with fewer lanes, and each
//! instruction on it several. An instruction it does not know the pieces of is
//! refused.

use std::sync::OnceLock;

use rustc_hash::{FxHashMap, FxHashSet};

use super::error::{LResult, LowerError, ReasonKind, unsupported};
use super::func::piece_align;
use crate::ast::{
    ArithFlags, BasicBlock, BinaryOp, CallArg, CallConv, Callee, CastOp, Constant, FastMathFlags, Function, GlobalRef, Inst, InstKind, LocalRef, Operand,
    TailCallKind, Type,
};

/// The first of the names of the new values: LLVM numbers from 0.
const FIRST: u32 = 1 << 31;

/// `f` with each vector of more than `widest` bits in pieces of `widest`
/// bits, or `None` when it has none.
pub(super) fn split_wide<'a>(f: &Function<'a>, widest: u32) -> LResult<Option<Function<'a>>> {
    let mut cx = Splitter { widest, next: FIRST, offset: 0, dbg: None, pieces: FxHashMap::default(), whole: FxHashSet::default(), out: Vec::new() };
    let mut any = false;
    for inst in f.blocks.iter().flat_map(|b| &b.insts) {
        any |= cx.name_pieces(inst);
    }
    if !any {
        return Ok(None);
    }
    let mut blocks = Vec::with_capacity(f.blocks.len());
    for block in &f.blocks {
        for inst in &block.insts {
            (cx.offset, cx.dbg) = (inst.offset, inst.dbg);
            cx.inst(inst)?;
        }
        blocks.push(BasicBlock { label: block.label, insts: std::mem::take(&mut cx.out) });
    }
    for block in &mut blocks {
        cx.join_whole(block)?;
    }
    Ok(Some(Function { blocks, ..f.clone() }))
}

/// The lanes and the element type of a vector type.
fn lanes_of<'t, 'a>(ty: &'t Type<'a>) -> Option<(u32, &'t Type<'a>)> {
    match ty {
        Type::Vector { count, scalable: false, elem } => Some((*count, elem)),
        _ => None,
    }
}

fn vector<'a>(count: u32, elem: &Type<'a>) -> Type<'a> {
    Type::Vector { count, scalable: false, elem: Box::new(elem.clone()) }
}

fn bits_of(elem: &Type<'_>) -> Option<u32> {
    Some(match elem {
        Type::Int(bits @ (8 | 16 | 32 | 64)) => *bits,
        Type::Half => 16,
        Type::Float => 32,
        Type::Double | Type::Ptr(0) => 64,
        _ => return None,
    })
}

/// `n` as the AST writes an integer.
fn number(n: u32) -> LResult<&'static str> {
    static NUMBERS: OnceLock<Vec<String>> = OnceLock::new();
    let numbers = NUMBERS.get_or_init(|| (0..1024).map(|n: u32| n.to_string()).collect());
    numbers.get(n as usize).map(String::as_str).ok_or_else(too_wide)
}

fn too_wide() -> LowerError {
    LowerError::unsupported(ReasonKind::WideVector, "vector wider than the registers of the target")
}

fn refuse<T>(what: impl std::fmt::Display) -> LResult<T> {
    unsupported(ReasonKind::WideVector, format!("{what} of a vector wider than the registers of the target"))
}

fn index(n: u32) -> LResult<Operand<'static>> {
    Ok(Operand::Const(Constant::Int(number(n)?)))
}

/// The elementwise intrinsics: the result's lane `i` depends on the lanes `i`
/// of the arguments, all of the result's type, and on their scalars.
const ELEMENTWISE: &[&str] = &[
    "smax", "smin", "umax", "umin", "abs", "ctpop", "ctlz", "cttz", "bswap", "bitreverse", "fabs", "sqrt", "fma", "fmuladd", "minnum", "maxnum",
    "minimum", "maximum", "copysign", "floor", "ceil", "trunc", "rint", "nearbyint", "round", "roundeven", "uadd.sat", "usub.sat", "sadd.sat",
    "ssub.sat", "fshl", "fshr",
];

/// The instruction or the intrinsic that puts two partial results of
/// `llvm.vector.reduce.<op>` together.
enum Join {
    Op(BinaryOp),
    Call(&'static str),
}

fn join_of(op: &str) -> Option<Join> {
    Some(match op {
        "add" => Join::Op(BinaryOp::Add),
        "mul" => Join::Op(BinaryOp::Mul),
        "and" => Join::Op(BinaryOp::And),
        "or" => Join::Op(BinaryOp::Or),
        "xor" => Join::Op(BinaryOp::Xor),
        "smax" => Join::Call("llvm.smax"),
        "smin" => Join::Call("llvm.smin"),
        "umax" => Join::Call("llvm.umax"),
        "umin" => Join::Call("llvm.umin"),
        "fmax" => Join::Call("llvm.maxnum"),
        "fmin" => Join::Call("llvm.minnum"),
        "fmaximum" => Join::Call("llvm.maximum"),
        "fminimum" => Join::Call("llvm.minimum"),
        _ => return None,
    })
}

/// `llvm.<op>.<types>` without its types.
fn operation(name: &str) -> &str {
    let is_type = |s: &str| {
        let digits = |s: &str| !s.is_empty() && s.bytes().all(|b| b.is_ascii_digit());
        match s.strip_prefix('v').map(|s| s.trim_start_matches(|c: char| c.is_ascii_digit())).unwrap_or(s) {
            "bf16" => true,
            s => s.strip_prefix(['i', 'f', 'p']).is_some_and(digits),
        }
    };
    let mut name = name.strip_prefix("llvm.").unwrap_or(name);
    while let Some((head, tail)) = name.rsplit_once('.')
        && is_type(tail)
    {
        name = head;
    }
    name
}

struct Splitter<'a> {
    widest: u32,
    next: u32,
    /// The place of the instruction taken apart.
    offset: usize,
    dbg: Option<u32>,
    /// The values in pieces: the lanes of one, and their names.
    pieces: FxHashMap<LocalRef<'a>, (u32, Type<'a>, Vec<LocalRef<'a>>)>,
    /// Those an instruction left as it was uses.
    whole: FxHashSet<LocalRef<'a>>,
    out: Vec<Inst<'a>>,
}

impl<'a> Splitter<'a> {
    /// The lanes of a piece of a vector type that is too wide.
    fn piece_lanes(&self, ty: &Type<'a>) -> Option<u32> {
        let (count, elem) = lanes_of(ty)?;
        let bits = bits_of(elem)?;
        let total = count.checked_mul(bits)?;
        (total > self.widest && total % self.widest == 0).then_some(self.widest / bits)
    }

    /// Swift also shuffles the results of comparisons of unlike widths.
    /// Regroup their bits in bytes for computation, independently of the
    /// register width used by each comparison. Memory accesses still need
    /// a real lane type and the corresponding alignment.
    fn value_lanes(&self, ty: &Type<'a>) -> Option<u32> {
        match lanes_of(ty) {
            Some((n @ 65..=128, Type::Int(1))) if n % 8 == 0 => Some(8),
            _ => self.piece_lanes(ty),
        }
    }

    fn fresh(&mut self) -> LocalRef<'a> {
        self.next += 1;
        LocalRef::Numbered(self.next - 1)
    }

    /// Names the pieces of the result of `inst` if it comes in pieces. True
    /// if anything of the instruction is too wide.
    fn name_pieces(&mut self, inst: &Inst<'a>) -> bool {
        let shuffled;
        let (result, operand) = match &inst.kind {
            InstKind::Load { ty, .. } | InstKind::Phi { ty, .. } => (Some(ty), None),
            InstKind::Binary { ty, .. } | InstKind::FNeg { ty, .. } | InstKind::Freeze { ty, .. } => (Some(ty), Some(ty)),
            InstKind::Store { val_ty, .. } => (None, Some(val_ty)),
            InstKind::Cast { from_ty, to_ty, .. } => (Some(to_ty), Some(from_ty)),
            InstKind::ICmp { ty, .. } | InstKind::FCmp { ty, .. } => {
                // One lane of the result for each of the operands'.
                if let (Some(lanes), Some((count, _)), Some(dest)) = (self.piece_lanes(ty), lanes_of(ty), inst.dest) {
                    self.name(dest, count, lanes, Type::Int(1));
                }
                (None, Some(ty))
            }
            InstKind::Select { true_ty, .. } => (Some(true_ty), None),
            InstKind::ExtractElement { vec_ty, .. } => (None, Some(vec_ty)),
            InstKind::InsertElement { vec_ty, .. } => (Some(vec_ty), None),
            InstKind::ShuffleVector { v1_ty, mask_ty, .. } => {
                shuffled = lanes_of(v1_ty).zip(lanes_of(mask_ty)).map(|((_, elem), (count, _))| vector(count, elem));
                (shuffled.as_ref(), Some(v1_ty))
            }
            InstKind::Call { ret_ty, args, .. } => {
                let wide = args.iter().any(|a| self.piece_lanes(&a.ty).is_some());
                if wide && self.piece_lanes(ret_ty).is_none() {
                    return true;
                }
                (Some(ret_ty), None)
            }
            _ => return false,
        };
        let mut any = operand.is_some_and(|ty| self.value_lanes(ty).is_some());
        let chunks = |ty| match &inst.kind {
            InstKind::Binary { .. } | InstKind::ShuffleVector { .. } => self.value_lanes(ty),
            _ => self.piece_lanes(ty),
        };
        if let Some(ty) = result
            && let (Some(lanes), Some((count, elem))) = (chunks(ty), lanes_of(ty))
        {
            any = true;
            if let Some(dest) = inst.dest {
                let elem = elem.clone();
                self.name(dest, count, lanes, elem);
            }
        }
        any
    }

    fn name(&mut self, dest: LocalRef<'a>, count: u32, lanes: u32, elem: Type<'a>) {
        let names = (0..count / lanes).map(|_| self.fresh()).collect();
        self.pieces.insert(dest, (lanes, elem, names));
    }

    fn emit_to(&mut self, dest: Option<LocalRef<'a>>, kind: InstKind<'a>) {
        self.out.push(Inst { dest, kind, dbg: self.dbg, offset: self.offset });
    }

    fn emit(&mut self, kind: InstKind<'a>) -> Operand<'a> {
        let dest = self.fresh();
        self.emit_to(Some(dest), kind);
        Operand::Local(dest)
    }

    /// `shufflevector` of two vectors of `count` lanes.
    fn shuffle(&mut self, count: u32, elem: &Type<'a>, v1: Operand<'a>, v2: Operand<'a>, mask: &[Option<u32>]) -> LResult<Operand<'a>> {
        let lanes = mask.iter().map(|l| Ok((Type::Int(32), l.map_or(Ok(Constant::Poison), |l| number(l).map(Constant::Int))?))).collect::<LResult<_>>()?;
        let ty = vector(count, elem);
        Ok(self.emit(InstKind::ShuffleVector {
            v1_ty: ty.clone(),
            v1,
            v2_ty: ty,
            v2,
            mask_ty: vector(mask.len() as u32, &Type::Int(32)),
            mask: Operand::Const(Constant::Vector(lanes)),
        }))
    }

    /// The lanes `start..start + len` of `val`, a vector of type `ty`.
    fn part(&mut self, ty: &Type<'a>, val: &Operand<'a>, start: u32, len: u32) -> LResult<Operand<'a>> {
        let Some((count, elem)) = lanes_of(ty) else { return Err(too_wide()) };
        let l = match val {
            Operand::Const(c) => {
                return Ok(Operand::Const(match c {
                    Constant::ZeroInitializer | Constant::Undef | Constant::Poison | Constant::Splat { .. } => c.clone(),
                    Constant::Vector(es) if es.len() == count as usize => Constant::Vector(es[start as usize..(start + len) as usize].to_vec()),
                    _ => return refuse("a constant"),
                }));
            }
            Operand::Local(l) => *l,
            Operand::Metadata => return Err(too_wide()),
        };
        let Some((lanes, _, names)) = self.pieces.get(&l) else {
            // A parameter, or what an instruction left as it was gives.
            if self.value_lanes(ty).is_some() {
                return Err(too_wide());
            }
            if len == count {
                return Ok(val.clone());
            }
            let mask: Vec<_> = (start..start + len).map(Some).collect();
            return self.shuffle(count, elem, val.clone(), Operand::Const(Constant::Poison), &mask);
        };
        let lanes = *lanes;
        if len <= lanes {
            let (piece, at) = (Operand::Local(names[(start / lanes) as usize]), start % lanes);
            if len == lanes {
                return Ok(piece);
            }
            let mask: Vec<_> = (at..at + len).map(Some).collect();
            return self.shuffle(lanes, elem, piece, Operand::Const(Constant::Poison), &mask);
        }
        let parts = names[(start / lanes) as usize..((start + len) / lanes) as usize].iter().map(|&n| Operand::Local(n)).collect();
        self.join(elem, parts, lanes)
    }

    /// The vector of the lanes of `parts`, of `lanes` each, one after the
    /// other.
    fn join(&mut self, elem: &Type<'a>, mut parts: Vec<Operand<'a>>, mut lanes: u32) -> LResult<Operand<'a>> {
        while parts.len() > 1 {
            if parts.len() % 2 == 1 {
                return Err(too_wide());
            }
            let mask: Vec<_> = (0..2 * lanes).map(Some).collect();
            let mut joined = Vec::with_capacity(parts.len() / 2);
            for pair in parts.chunks(2) {
                joined.push(self.shuffle(lanes, elem, pair[0].clone(), pair[1].clone(), &mask)?);
            }
            (parts, lanes) = (joined, 2 * lanes);
        }
        parts.pop().ok_or_else(too_wide)
    }

    /// Gives `dest`, a vector of `elem`, the value whose lanes `parts` have,
    /// `lanes` in each.
    fn define(&mut self, dest: Option<LocalRef<'a>>, elem: &Type<'a>, parts: Vec<Operand<'a>>, lanes: u32) -> LResult<()> {
        let Some(dest) = dest else { return Ok(()) };
        let (want, names) = match self.pieces.get(&dest) {
            Some((want, _, names)) => (*want, names.clone()),
            None => (lanes * parts.len() as u32, vec![dest]),
        };
        for (name, parts) in names.into_iter().zip(parts.chunks((want / lanes) as usize)) {
            let val = self.join(elem, parts.to_vec(), lanes)?;
            self.copy(name, vector(want, elem), val);
        }
        Ok(())
    }

    /// Another name for `val`.
    fn copy(&mut self, dest: LocalRef<'a>, ty: Type<'a>, val: Operand<'a>) {
        self.emit_to(Some(dest), InstKind::Cast { op: CastOp::BitCast, fast_math: FastMathFlags::default(), from_ty: ty.clone(), val, to_ty: ty });
    }

    fn address(&mut self, ptr_ty: &Type<'a>, ptr: &Operand<'a>, piece: &Type<'a>, k: u32) -> LResult<Operand<'a>> {
        if k == 0 {
            return Ok(ptr.clone());
        }
        let indices = vec![(Type::Int(64), index(k)?)];
        Ok(self.emit(InstKind::GetElementPtr { inbounds: false, base_ty: piece.clone(), ptr_ty: ptr_ty.clone(), ptr: ptr.clone(), indices }))
    }

    /// The alignment of piece `k` of an access to a vector of `elem`.
    fn align(&self, align: Option<u64>, elem: &Type<'a>, k: u32) -> Option<u64> {
        let whole = align.unwrap_or_else(|| u64::from(bits_of(elem).unwrap_or(8) / 8));
        Some(piece_align(whole, k * self.widest / 8))
    }

    /// An instruction left as it was.
    fn keep(&mut self, inst: &Inst<'a>) -> LResult<()> {
        if let Some(dest) = inst.dest
            && self.pieces.contains_key(&dest)
        {
            return match &inst.kind {
                InstKind::Call { callee: Callee::Global(GlobalRef::Named(name)), .. } => refuse(format!("a call of @{name}")),
                _ => Err(too_wide()),
            };
        }
        super::func::each_operand(&inst.kind, &mut |op| {
            if let Operand::Local(l) = op
                && self.pieces.contains_key(l)
            {
                self.whole.insert(*l);
            }
        });
        self.out.push(inst.clone());
        Ok(())
    }

    fn inst(&mut self, inst: &Inst<'a>) -> LResult<()> {
        let dest = inst.dest;
        match &inst.kind {
            InstKind::Load { ty, ptr_ty, ptr, align, volatile: false, atomic: None } if self.piece_lanes(ty).is_some() => {
                let (lanes, count, elem) = self.wide(ty)?;
                let piece = vector(lanes, elem);
                let names = dest.and_then(|d| self.pieces.get(&d)).map(|(_, _, names)| names.clone()).unwrap_or_default();
                for (k, name) in (0..count / lanes).zip(names) {
                    let ptr = self.address(ptr_ty, ptr, &piece, k)?;
                    let align = self.align(*align, elem, k);
                    self.emit_to(Some(name), InstKind::Load { ty: piece.clone(), ptr_ty: ptr_ty.clone(), ptr, align, volatile: false, atomic: None });
                }
                Ok(())
            }
            InstKind::Store { val_ty, val, ptr_ty, ptr, align, volatile: false, atomic: None } if self.piece_lanes(val_ty).is_some() => {
                let (lanes, count, elem) = self.wide(val_ty)?;
                let piece = vector(lanes, elem);
                for k in 0..count / lanes {
                    let val = self.part(val_ty, val, k * lanes, lanes)?;
                    let ptr = self.address(ptr_ty, ptr, &piece, k)?;
                    let align = self.align(*align, elem, k);
                    let val_ty = piece.clone();
                    self.emit_to(None, InstKind::Store { val_ty, val, ptr_ty: ptr_ty.clone(), ptr, align, volatile: false, atomic: None });
                }
                Ok(())
            }
            InstKind::Binary { op, flags, ty, lhs, rhs } if self.value_lanes(ty).is_some() => self.lanewise(dest, ty, ty, |cx, piece, start, lanes| {
                let (lhs, rhs) = (cx.part(ty, lhs, start, lanes)?, cx.part(ty, rhs, start, lanes)?);
                Ok(InstKind::Binary { op: *op, flags: *flags, ty: piece, lhs, rhs })
            }),
            InstKind::FNeg { flags, ty, val } if self.piece_lanes(ty).is_some() => self.lanewise(dest, ty, ty, |cx, piece, start, lanes| {
                Ok(InstKind::FNeg { flags: *flags, ty: piece, val: cx.part(ty, val, start, lanes)? })
            }),
            InstKind::Freeze { ty, val } if self.piece_lanes(ty).is_some() => {
                self.lanewise(dest, ty, ty, |cx, piece, start, lanes| Ok(InstKind::Freeze { ty: piece, val: cx.part(ty, val, start, lanes)? }))
            }
            InstKind::ICmp { pred, samesign, ty, lhs, rhs } if self.piece_lanes(ty).is_some() => {
                let mask = self.mask_of(ty);
                self.lanewise(dest, ty, &mask, |cx, piece, start, lanes| {
                    let (lhs, rhs) = (cx.part(ty, lhs, start, lanes)?, cx.part(ty, rhs, start, lanes)?);
                    Ok(InstKind::ICmp { pred: *pred, samesign: *samesign, ty: piece, lhs, rhs })
                })
            }
            InstKind::FCmp { pred, flags, ty, lhs, rhs } if self.piece_lanes(ty).is_some() => {
                let mask = self.mask_of(ty);
                self.lanewise(dest, ty, &mask, |cx, piece, start, lanes| {
                    let (lhs, rhs) = (cx.part(ty, lhs, start, lanes)?, cx.part(ty, rhs, start, lanes)?);
                    Ok(InstKind::FCmp { pred: *pred, flags: *flags, ty: piece, lhs, rhs })
                })
            }
            InstKind::Select { flags, cond_ty, cond, true_ty, true_val, false_ty, false_val } if self.piece_lanes(true_ty).is_some() => {
                self.lanewise(dest, true_ty, true_ty, |cx, piece, start, lanes| {
                    let (cond_ty, cond) = match lanes_of(cond_ty) {
                        Some((_, bit)) => (vector(lanes, bit), cx.part(cond_ty, cond, start, lanes)?),
                        None => (cond_ty.clone(), cond.clone()),
                    };
                    let (true_val, false_val) = (cx.part(true_ty, true_val, start, lanes)?, cx.part(false_ty, false_val, start, lanes)?);
                    Ok(InstKind::Select { flags: *flags, cond_ty, cond, true_ty: piece.clone(), true_val, false_ty: piece, false_val })
                })
            }
            InstKind::Cast { op: CastOp::BitCast, from_ty, val, to_ty: Type::Int(128), .. } if matches!(lanes_of(from_ty), Some((128, Type::Int(1)))) => {
                self.mask_word(dest, from_ty, val)
            }
            InstKind::Cast { op, fast_math, from_ty, val, to_ty } if self.piece_lanes(from_ty).is_some() || self.piece_lanes(to_ty).is_some() => {
                let (Some((from, fe)), Some((to, te))) = (lanes_of(from_ty), lanes_of(to_ty)) else { return refuse("a cast") };
                let of = |cx: &Self, ty: &Type<'a>, count: u32| cx.piece_lanes(ty).unwrap_or(count);
                // A bit cast keeps the bytes in place, any other the lanes.
                let (fl, tl) = match op {
                    CastOp::BitCast => match (self.piece_lanes(from_ty), self.piece_lanes(to_ty)) {
                        (Some(fl), Some(tl)) if from / fl == to / tl => (fl, tl),
                        _ => return refuse("a bitcast"),
                    },
                    _ => {
                        let lanes = of(self, from_ty, from).min(of(self, to_ty, to));
                        (lanes, lanes)
                    }
                };
                let from_bits = if *fe == Type::Int(1) { Some(1) } else { bits_of(fe) };
                if let (CastOp::SExt | CastOp::ZExt, Some(bits), Some(to_bits)) = (op, from_bits, bits_of(te)) {
                    return self.extend(dest, *op, from_ty, val, bits, to_bits);
                }
                let mut parts = Vec::new();
                for k in 0..from / fl {
                    let val = self.part(from_ty, val, k * fl, fl)?;
                    parts.push(self.emit(InstKind::Cast { op: *op, fast_math: *fast_math, from_ty: vector(fl, fe), val, to_ty: vector(tl, te) }));
                }
                self.define(dest, te, parts, tl)
            }
            InstKind::Phi { ty, incoming } if self.piece_lanes(ty).is_some() => {
                let (lanes, count, elem) = self.wide(ty)?;
                let names = dest.and_then(|d| self.pieces.get(&d)).map(|(_, _, names)| names.clone()).unwrap_or_default();
                for (k, name) in (0..count / lanes).zip(names) {
                    let mut of_piece = Vec::with_capacity(incoming.len());
                    for (val, from) in incoming {
                        let before = self.out.len();
                        of_piece.push((self.part(ty, val, k * lanes, lanes)?, *from));
                        if self.out.len() != before {
                            return refuse("a phi");
                        }
                    }
                    self.emit_to(Some(name), InstKind::Phi { ty: vector(lanes, elem), incoming: of_piece });
                }
                Ok(())
            }
            InstKind::ExtractElement { vec_ty, vec, idx_ty, idx } if self.piece_lanes(vec_ty).is_some() => {
                let (lanes, count, elem) = self.wide(vec_ty)?;
                let Some(at) = constant_index(idx, count) else { return refuse("an element no constant names") };
                let vec = self.part(vec_ty, vec, at / lanes * lanes, lanes)?;
                self.emit_to(dest, InstKind::ExtractElement { vec_ty: vector(lanes, elem), vec, idx_ty: idx_ty.clone(), idx: index(at % lanes)? });
                Ok(())
            }
            InstKind::InsertElement { vec_ty, vec, elem_ty, elem: val, idx_ty, idx } if self.piece_lanes(vec_ty).is_some() => {
                let (lanes, count, elem) = self.wide(vec_ty)?;
                let Some(at) = constant_index(idx, count) else { return refuse("an element no constant names") };
                let mut parts = (0..count / lanes).map(|k| self.part(vec_ty, vec, k * lanes, lanes)).collect::<LResult<Vec<_>>>()?;
                let piece = &mut parts[(at / lanes) as usize];
                let (elem_ty, idx_ty, idx) = (elem_ty.clone(), idx_ty.clone(), index(at % lanes)?);
                *piece = self.emit(InstKind::InsertElement { vec_ty: vector(lanes, elem), vec: piece.clone(), elem_ty, elem: val.clone(), idx_ty, idx });
                self.define(dest, elem, parts, lanes)
            }
            InstKind::ShuffleVector { v1_ty, v1, v2, mask_ty, mask, .. }
                if self.value_lanes(v1_ty).is_some() || dest.is_some_and(|d| self.pieces.contains_key(&d)) =>
            {
                self.shuffle_vector(dest, v1_ty, [v1, v2], mask_ty, mask)
            }
            InstKind::Call { ret_ty, callee: Callee::Global(GlobalRef::Named(name)), args, .. }
                if name.starts_with("llvm.") && (self.piece_lanes(ret_ty).is_some() || args.iter().any(|a| self.piece_lanes(&a.ty).is_some())) =>
            {
                self.intrinsic(inst, name, ret_ty, args)
            }
            _ => self.keep(inst),
        }
    }

    /// A mask has at most 64 lanes in the lowering. Pack each half
    /// separately and preserve the bit index of every lane.
    fn mask_word(&mut self, dest: Option<LocalRef<'a>>, ty: &Type<'a>, val: &Operand<'a>) -> LResult<()> {
        let half = |cx: &mut Self, start| -> LResult<_> {
            let val = cx.part(ty, val, start, 64)?;
            let bits = cx.emit(InstKind::Cast {
                op: CastOp::BitCast,
                fast_math: FastMathFlags::default(),
                from_ty: vector(64, &Type::Int(1)),
                val,
                to_ty: Type::Int(64),
            });
            Ok(cx.emit(InstKind::Cast { op: CastOp::ZExt, fast_math: FastMathFlags::default(), from_ty: Type::Int(64), val: bits, to_ty: Type::Int(128) }))
        };
        let binary = |op, lhs, rhs| InstKind::Binary { op, flags: ArithFlags::default(), ty: Type::Int(128), lhs, rhs };
        let lo = half(self, 0)?;
        let hi = half(self, 64)?;
        let upper = self.emit(binary(BinaryOp::Shl, hi, index(64)?));
        self.emit_to(dest, binary(BinaryOp::Or, lo, upper));
        Ok(())
    }

    /// The lanes of `val`, of `bits` bits, extended to `to` bits: to twice the
    /// width at a time, which processors have instructions for. The lanes of a
    /// mask first become as wide as a register has room for: those of the
    /// comparison that made it, more often than not.
    fn extend(&mut self, dest: Option<LocalRef<'a>>, op: CastOp, ty: &Type<'a>, val: &Operand<'a>, mut bits: u32, to: u32) -> LResult<()> {
        let Some((count, _)) = lanes_of(ty) else { return Err(too_wide()) };
        let mut lanes = self.piece_lanes(ty).unwrap_or(count);
        if bits == 1 {
            let made = match val {
                Operand::Local(l) => self.pieces.get(l).map_or(count, |(lanes, ..)| *lanes),
                _ => count,
            };
            lanes = lanes.min(made).min(self.widest / 8);
        }
        let mut parts = (0..count / lanes).map(|k| self.part(ty, val, k * lanes, lanes)).collect::<LResult<Vec<_>>>()?;
        while bits < to {
            let from = Type::Int(bits);
            if bits == 1 {
                // (Doubled below.)
                bits = (self.widest / lanes).min(to) / 2;
            } else if lanes * 2 * bits > self.widest {
                let mut halves = Vec::with_capacity(2 * parts.len());
                for part in &parts {
                    halves.push(self.part(&vector(lanes, &from), part, 0, lanes / 2)?);
                    halves.push(self.part(&vector(lanes, &from), part, lanes / 2, lanes / 2)?);
                }
                (parts, lanes) = (halves, lanes / 2);
            }
            bits *= 2;
            let (from_ty, to_ty) = (vector(lanes, &from), vector(lanes, &Type::Int(bits)));
            for part in &mut parts {
                let (val, fast_math) = (part.clone(), FastMathFlags::default());
                *part = self.emit(InstKind::Cast { op, fast_math, from_ty: from_ty.clone(), val, to_ty: to_ty.clone() });
            }
        }
        self.define(dest, &Type::Int(to), parts, lanes)
    }

    /// The lanes of a piece of `ty`, its own, and its element.
    fn wide<'t>(&self, ty: &'t Type<'a>) -> LResult<(u32, u32, &'t Type<'a>)> {
        let ((count, elem), lanes) = lanes_of(ty).zip(self.value_lanes(ty)).ok_or_else(too_wide)?;
        Ok((lanes, count, elem))
    }

    /// The type of a comparison of two vectors of type `ty`.
    fn mask_of(&self, ty: &Type<'a>) -> Type<'a> {
        vector(lanes_of(ty).map_or(0, |(count, _)| count), &Type::Int(1))
    }

    /// One instruction for each piece of `ty`: `make` gives it, from the type
    /// of the piece, its first lane and how many it has. `result`: the type of
    /// the whole.
    fn lanewise(
        &mut self,
        dest: Option<LocalRef<'a>>,
        ty: &Type<'a>,
        result: &Type<'a>,
        make: impl Fn(&mut Self, Type<'a>, u32, u32) -> LResult<InstKind<'a>>,
    ) -> LResult<()> {
        let (lanes, count, elem) = self.wide(ty)?;
        let Some((_, out)) = lanes_of(result) else { return Err(too_wide()) };
        let mut parts = Vec::new();
        for k in 0..count / lanes {
            let kind = make(self, vector(lanes, elem), k * lanes, lanes)?;
            parts.push(self.emit(kind));
        }
        self.define(dest, out, parts, lanes)
    }

    fn shuffle_vector(&mut self, dest: Option<LocalRef<'a>>, ty: &Type<'a>, of: [&Operand<'a>; 2], mask_ty: &Type<'a>, mask: &Operand<'a>) -> LResult<()> {
        let (Some((count, elem)), Some((out, _)), Operand::Const(mask)) = (lanes_of(ty), lanes_of(mask_ty), mask) else { return refuse("a shuffle") };
        let pick = |c: &Constant<'a>| match c {
            Constant::Undef | Constant::Poison => Ok(None),
            Constant::ZeroInitializer => Ok(Some(0)),
            c => c.as_i64().and_then(|i| u32::try_from(i).ok()).filter(|i| *i < 2 * count).map(Some).ok_or_else(too_wide),
        };
        let mask: Vec<Option<u32>> = match mask {
            Constant::Vector(es) if es.len() == out as usize => es.iter().map(|(_, e)| pick(e)).collect::<LResult<_>>()?,
            Constant::Splat { elem, .. } => vec![pick(elem)?; out as usize],
            Constant::ZeroInitializer => vec![Some(0); out as usize],
            Constant::Undef | Constant::Poison => vec![None; out as usize],
            _ => return refuse("a shuffle"),
        };
        let from = self.value_lanes(ty).unwrap_or(count);
        let lanes = self.value_lanes(&vector(out, elem)).unwrap_or(out);
        let mut parts = Vec::new();
        for lanes in mask.chunks(lanes as usize) {
            parts.push(self.gather(ty, of, from, lanes)?);
        }
        self.define(dest, elem, parts, lanes)
    }

    /// The lanes `lanes` of two vectors of type `ty`, in pieces of `from`
    /// lanes, one after the other.
    fn gather(&mut self, ty: &Type<'a>, of: [&Operand<'a>; 2], from: u32, lanes: &[Option<u32>]) -> LResult<Operand<'a>> {
        let Some((count, elem)) = lanes_of(ty) else { return Err(too_wide()) };
        let mut pieces: Vec<u32> = Vec::new();
        for lane in lanes.iter().flatten() {
            if !pieces.contains(&(lane / from)) {
                pieces.push(lane / from);
            }
        }
        if pieces.len() > 2 {
            // Each half, then both.
            if lanes.len() % 2 == 1 {
                return refuse("a shuffle");
            }
            let (lo, hi) = lanes.split_at(lanes.len() / 2);
            let parts = vec![self.gather(ty, of, from, lo)?, self.gather(ty, of, from, hi)?];
            return self.join(elem, parts, lo.len() as u32);
        }
        let mut sources = [Operand::Const(Constant::Poison), Operand::Const(Constant::Poison)];
        for (source, &piece) in sources.iter_mut().zip(&pieces) {
            let at = piece * from;
            *source = self.part(ty, of[(at / count) as usize], at % count, from)?;
        }
        let place = |lane: u32| pieces.iter().position(|&p| p == lane / from).unwrap_or(0) as u32 * from + lane % from;
        let mask: Vec<_> = lanes.iter().map(|l| l.map(place)).collect();
        let [v1, v2] = sources;
        self.shuffle(from, elem, v1, v2, &mask)
    }

    fn call(&mut self, name: &'a str, ret_ty: Type<'a>, args: Vec<(Type<'a>, Operand<'a>)>, fast_math: FastMathFlags) -> InstKind<'a> {
        InstKind::Call {
            tail: TailCallKind::None,
            imprecise_release: false,
            no_arc_exceptions: false,
            fast_math,
            cconv: CallConv::C,
            ret_attrs: Vec::new(),
            ret_ty,
            fn_ty: None,
            callee: Callee::Global(GlobalRef::Named(name)),
            args: args.into_iter().map(|(ty, val)| CallArg { ty, attrs: Vec::new(), val }).collect(),
            forwards_varargs: false,
            fn_attrs: Vec::new(),
            attr_groups: Vec::new(),
            operand_bundles: Vec::new(),
            attached_call: None,
        }
    }

    fn intrinsic(&mut self, inst: &Inst<'a>, name: &'a str, ret_ty: &Type<'a>, args: &[CallArg<'a>]) -> LResult<()> {
        let (dest, op) = (inst.dest, operation(name));
        let InstKind::Call { fast_math, .. } = &inst.kind else { return Err(too_wide()) };
        if ELEMENTWISE.contains(&op) && self.piece_lanes(ret_ty).is_some() {
            return self.lanewise(dest, ret_ty, ret_ty, |cx, piece, start, lanes| {
                let mut of_piece = Vec::with_capacity(args.len());
                for a in args {
                    of_piece.push(match lanes_of(&a.ty) {
                        Some(_) if a.ty == *ret_ty => (piece.clone(), cx.part(ret_ty, &a.val, start, lanes)?),
                        Some(_) => return refuse(format!("a call of @{name}")),
                        None => (a.ty.clone(), a.val.clone()),
                    });
                }
                Ok(cx.call(name, piece, of_piece, *fast_math))
            });
        }
        if let Some(op) = op.strip_prefix("vector.reduce.") {
            let Some(vec) = args.last() else { return Err(too_wide()) };
            let (lanes, count, elem) = self.wide(&vec.ty)?;
            let piece = vector(lanes, elem);
            let mut parts = (0..count / lanes).map(|k| self.part(&vec.ty, &vec.val, k * lanes, lanes)).collect::<LResult<Vec<_>>>()?;
            if let ("fadd" | "fmul", [start, _]) = (op, args) {
                // In order: each piece starts from the one before.
                let last = parts.pop().ok_or_else(too_wide)?;
                let mut acc = start.val.clone();
                for part in parts {
                    let kind = self.call(name, ret_ty.clone(), vec![(start.ty.clone(), acc), (piece.clone(), part)], *fast_math);
                    acc = self.emit(kind);
                }
                let kind = self.call(name, ret_ty.clone(), vec![(start.ty.clone(), acc), (piece, last)], *fast_math);
                self.emit_to(dest, kind);
                return Ok(());
            }
            let (Some(join), [_]) = (join_of(op), args) else { return refuse(format!("a call of @{name}")) };
            while parts.len() > 1 {
                let mut joined = Vec::with_capacity(parts.len().div_ceil(2));
                for pair in parts.chunks(2) {
                    let [lhs, rhs] = pair else {
                        joined.extend_from_slice(pair);
                        continue;
                    };
                    let (lhs, rhs) = (lhs.clone(), rhs.clone());
                    let kind = match &join {
                        Join::Op(op) => InstKind::Binary { op: *op, flags: ArithFlags::default(), ty: piece.clone(), lhs, rhs },
                        Join::Call(name) => self.call(name, piece.clone(), vec![(piece.clone(), lhs), (piece.clone(), rhs)], *fast_math),
                    };
                    joined.push(self.emit(kind));
                }
                parts = joined;
            }
            let part = parts.pop().ok_or_else(too_wide)?;
            let kind = self.call(name, ret_ty.clone(), vec![(piece, part)], *fast_math);
            self.emit_to(dest, kind);
            return Ok(());
        }
        if let ("vector.partial.reduce.add" | "experimental.vector.partial.reduce.add", [acc, vec]) = (op, args) {
            // Which lanes of the vector go into which of the result is free:
            // here, each run of as many lanes as the result has.
            let (Some((to, elem)), Some((from, _))) = (lanes_of(ret_ty), lanes_of(&vec.ty)) else { return Err(too_wide()) };
            let lanes = self.piece_lanes(ret_ty).unwrap_or(to);
            let ty = vector(lanes, elem);
            let mut parts = Vec::new();
            for k in 0..to / lanes {
                let mut sum = self.part(ret_ty, &acc.val, k * lanes, lanes)?;
                for run in 0..from / to {
                    let rhs = self.part(&vec.ty, &vec.val, run * to + k * lanes, lanes)?;
                    sum = self.emit(InstKind::Binary { op: BinaryOp::Add, flags: ArithFlags::default(), ty: ty.clone(), lhs: sum, rhs });
                }
                parts.push(sum);
            }
            return self.define(dest, elem, parts, lanes);
        }
        refuse(format!("a call of @{name}"))
    }

    /// Puts together, after its pieces, each value in pieces that an
    /// instruction left as it was uses. Only a mask fits a register whole.
    fn join_whole(&mut self, block: &mut BasicBlock<'a>) -> LResult<()> {
        let wanted: FxHashMap<LocalRef<'a>, LocalRef<'a>> =
            self.whole.iter().filter_map(|l| self.pieces.get(l).and_then(|(_, _, names)| Some((*names.last()?, *l)))).collect();
        if wanted.is_empty() || !block.insts.iter().any(|i| i.dest.is_some_and(|d| wanted.contains_key(&d))) {
            return Ok(());
        }
        for inst in std::mem::take(&mut block.insts) {
            let whole = inst.dest.and_then(|d| wanted.get(&d)).copied();
            (self.offset, self.dbg) = (inst.offset, inst.dbg);
            self.out.push(inst);
            let Some(whole) = whole else { continue };
            let Some((lanes, elem, names)) = self.pieces.get(&whole).cloned() else { continue };
            if elem != Type::Int(1) {
                return Err(too_wide());
            }
            let count = lanes * names.len() as u32;
            let val = self.join(&elem, names.into_iter().map(Operand::Local).collect(), lanes)?;
            self.copy(whole, vector(count, &elem), val);
        }
        block.insts = std::mem::take(&mut self.out);
        Ok(())
    }
}

/// The index `idx` names, below `count`.
fn constant_index(idx: &Operand<'_>, count: u32) -> Option<u32> {
    let Operand::Const(c) = idx else { return None };
    let at = if matches!(c, Constant::ZeroInitializer) { 0 } else { u32::try_from(c.as_i64()?).ok()? };
    (at < count).then_some(at)
}
