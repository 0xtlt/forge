//! LLVM target intrinsics (`llvm.aarch64.*`, `llvm.x86.*`) as Forge IR.
//!
//! Front ends that meet these names (Rust's `core::arch`, Clang's
//! `arm_neon.h` and `immintrin.h`) describe the operands with [`OperandTy`]
//! and ask [`aarch64::lookup`] or [`x86::lookup`] what the intrinsic stands
//! for. The answer, a [`Lowering`], is either one backend pseudo-op (see
//! [`a64_intrinsic`](crate::a64_intrinsic) and
//! [`x86_intrinsic`](crate::x86_intrinsic)) or a short sequence of vector
//! operations. Nothing here depends on a front end's own types, and a
//! lookup emits nothing, so the caller can still take another path.
//!
//! A vector operand is passed whole in a `v128`, `v256` or `v512`; one of 64
//! bits is in the low half of a `v128`.

pub mod aarch64;
pub mod x86;

use smallvec::SmallVec;

use crate::builder::FunctionBuilder;
use crate::{BinaryOp, FloatCC, IntCC, Type, UnaryOp, Value, VecShape};

/// Type of an operand or a result of an intrinsic.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum OperandTy {
    /// An integer, a pointer (`i64`) or a float.
    Scalar(Type),
    /// `lanes` lanes of type `lane`.
    Vector { lane: Type, lanes: u32 },
}

impl OperandTy {
    /// Width of a vector in bits (`None` for a scalar).
    pub fn vector_bits(self) -> Option<u32> {
        match self {
            OperandTy::Vector { lane, lanes } => Some(lane.bits() * lanes),
            OperandTy::Scalar(_) => None,
        }
    }

    /// The Forge type that holds it (`None` for a vector no register holds).
    pub fn register(self) -> Option<Type> {
        match self {
            OperandTy::Scalar(ty) => Some(ty),
            v => match v.vector_bits()? {
                64 | 128 => Some(Type::V128),
                256 => Some(Type::V256),
                512 => Some(Type::V512),
                _ => None,
            },
        }
    }

    /// The shape of the register's lanes, and whether the vector fills it
    /// (a 64-bit one does not).
    fn shape(self) -> Option<(VecShape, bool)> {
        let OperandTy::Vector { lane, lanes } = self else { return None };
        let reg = self.register()?.bits();
        Some((VecShape::with_lane(lane, reg)?, lane.bits() * lanes == reg))
    }
}

/// A call to a backend pseudo-op.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Call {
    /// The imported function to call.
    pub symbol: String,
    pub params: SmallVec<[Type; 4]>,
    pub returns: SmallVec<[Type; 4]>,
    /// The intrinsic's operand each parameter takes. Immediate operands are
    /// part of the symbol and left out.
    pub operands: SmallVec<[u8; 4]>,
    /// A feature the function must enable for the pseudo-op, when the
    /// intrinsic alone does not say so.
    pub feature: Option<&'static str>,
}

impl Call {
    fn new(symbol: String, params: &[Type], returns: &[Type]) -> Self {
        Call {
            symbol,
            params: params.into(),
            returns: returns.into(),
            operands: (0..params.len() as u8).collect(),
            feature: None,
        }
    }

    fn order(mut self, operands: &[u8]) -> Self {
        debug_assert_eq!(operands.len(), self.params.len());
        self.operands = operands.into();
        self
    }

    fn needs(mut self, feature: &'static str) -> Self {
        self.feature = Some(feature);
        self
    }
}

/// A flag of `ptest`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TestFlag {
    /// `ZF`: `x & y` is zero.
    Zero,
    /// `CF`: `!x & y` is zero.
    Carry,
    /// Neither.
    Neither,
}

/// An intrinsic that is a few vector operations.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Ops {
    /// `op` on each lane, `shape` being that of the result.
    Convert { op: UnaryOp, shape: VecShape },
    /// Two `f64` lanes as `f32`, then two zeros.
    Demote,
    /// `op` on each pair of lanes.
    Lanes { op: BinaryOp, shape: VecShape },
    /// `op` on adjacent lanes of the first operand, then of the second:
    /// `[op(x0, x1), op(x2, x3), .., op(y0, y1), ..]`.
    Pairwise { op: BinaryOp, shape: VecShape },
    /// `op` across all lanes, extended to `to`. `full` is false for a
    /// 64-bit vector.
    Across { op: BinaryOp, shape: VecShape, full: bool, signed: bool, to: Type },
    /// The sum of all lanes in twice their width, extended to `to`.
    /// `shape` is that of the operand.
    AcrossLong { shape: VecShape, full: bool, signed: bool, to: Type },
    /// Floating-point sum of all lanes, adjacent pairs first.
    AcrossPairs { shape: VecShape, full: bool },
    /// Adjacent lanes added in twice their width, `shape` being that of the
    /// result, onto the first operand when `accumulate`.
    PairwiseLong { shape: VecShape, signed: bool, accumulate: bool },
    /// Byte lookup in `tables` consecutive 16-byte tables. An index past
    /// them gives zero, or with `extend` the byte of the first operand.
    Table { tables: u8, extend: bool },
    /// The sign bit of each lane, as an integer of type `to`.
    SignBits { shape: VecShape, to: Type },
    /// Shift of every lane by one `i32` amount, taken as unsigned: an amount
    /// past the lane width shifts everything out.
    ShiftBy { op: BinaryOp, shape: VecShape },
    /// The second operand's lanes where the third one's are negative, the
    /// first one's elsewhere.
    BlendNegative { shape: VecShape },
    /// `x - y` in even lanes and `x + y` in odd ones.
    AddSub { shape: VecShape },
    /// Comparison of the lowest lanes as an `i32` 0 or 1.
    CompareLowest { cc: FloatCC, shape: VecShape },
    /// `ptest` of two 128-bit vectors as an `i32` 0 or 1.
    Test(TestFlag),
}

/// What an intrinsic stands for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Lowering {
    Call(Call),
    Ops(Ops),
    /// A hint with no effect on any value.
    Nothing,
}

impl Lowering {
    /// The operands to pass, as `(index, type)` in the order the call or
    /// [`Ops::emit`] takes them.
    pub fn operands(&self) -> SmallVec<[(usize, Type); 5]> {
        const V: Type = Type::V128;
        let all = |tys: &[Type]| tys.iter().copied().enumerate().collect();
        match self {
            Lowering::Nothing => SmallVec::new(),
            Lowering::Call(c) => c.operands.iter().map(|&i| usize::from(i)).zip(c.params.iter().copied()).collect(),
            Lowering::Ops(o) => match *o {
                Ops::Lanes { shape, .. } | Ops::Pairwise { shape, .. } | Ops::AddSub { shape } | Ops::CompareLowest { shape, .. } => {
                    all(&[shape.vec_type(); 2])
                }
                Ops::Across { shape, .. } | Ops::AcrossLong { shape, .. } | Ops::AcrossPairs { shape, .. } | Ops::SignBits { shape, .. } => {
                    all(&[shape.vec_type()])
                }
                Ops::Convert { .. } | Ops::Demote => all(&[V]),
                Ops::PairwiseLong { shape, accumulate, .. } => all(&[shape.vec_type(); 2][..1 + usize::from(accumulate)]),
                Ops::Table { tables, extend } => all(&[V; 6][..usize::from(tables) + 1 + usize::from(extend)]),
                Ops::ShiftBy { shape, .. } => all(&[shape.vec_type(), Type::I32]),
                Ops::BlendNegative { shape } => all(&[shape.vec_type(); 3]),
                Ops::Test(_) => all(&[V; 2]),
            },
        }
    }
}

/// Bytes of `shape`'s even (`odd` 0) or odd (`odd` 1) lanes of two vectors.
fn every_other(shape: VecShape, odd: u8) -> [u8; 16] {
    let lane = (shape.lane_bits() / 8) as u8;
    std::array::from_fn(|i| {
        let i = i as u8;
        (2 * (i / lane) + odd) * lane + i % lane
    })
}

/// The low half of the first vector, then 64 bits from `high` on.
fn low_then(high: u8) -> [u8; 16] {
    std::array::from_fn(|i| if i < 8 { i as u8 } else { high + i as u8 - 8 })
}

/// A `v128` with `bits` in every lane of `shape`.
fn lanes_of(b: &mut FunctionBuilder<'_>, shape: VecShape, bits: u64) -> Value {
    let w = shape.lane_bits();
    b.vconst((0..128 / w).fold(0, |acc, i| acc | u128::from(bits) << (i * w)))
}

/// The sums of adjacent lanes of `x` in lanes twice as wide, of shape
/// `wide`: in those the even narrow lane is the low half and the odd one
/// the high half. The backends select this form as one instruction.
fn pairwise_long(b: &mut FunctionBuilder<'_>, wide: VecShape, signed: bool, x: Value) -> Value {
    let w = u64::from(wide.lane_bits() / 2);
    let by = lanes_of(b, wide, w);
    let (even, odd) = if signed {
        let up = b.vbinary(BinaryOp::Ishl, wide, x, by);
        (b.vbinary(BinaryOp::Sshr, wide, up, by), b.vbinary(BinaryOp::Sshr, wide, x, by))
    } else {
        let low = lanes_of(b, wide, (1 << w) - 1);
        (b.vbinary(BinaryOp::Band, wide, x, low), b.vbinary(BinaryOp::Ushr, wide, x, by))
    };
    b.vbinary(BinaryOp::Iadd, wide, even, odd)
}

/// The same 128-bit register with lanes twice as wide.
fn widened(shape: VecShape) -> VecShape {
    match shape {
        VecShape::I8x16 => VecShape::I16x8,
        VecShape::I16x8 => VecShape::I32x4,
        _ => VecShape::I64x2,
    }
}

impl Ops {
    /// Emits the operations on `args`, the operands [`Lowering::operands`]
    /// lists, and returns the result. `repeated` says that the high half of
    /// a 64-bit vector operand repeats its low half; it may hold anything
    /// otherwise.
    pub fn emit(self, b: &mut FunctionBuilder<'_>, args: &[Value], repeated: bool) -> Value {
        match self {
            Ops::Convert { op, shape } => b.vunary(op, shape, args[0]),
            Ops::Demote => (0..2).fold(b.vconst(0), |v, i| {
                let x = b.extract_lane(VecShape::F64x2, args[0], i);
                let x = b.unary(UnaryOp::FDemote, Type::F32, x);
                b.insert_lane(VecShape::F32x4, v, i, x)
            }),
            Ops::Lanes { op, shape } => b.vbinary(op, shape, args[0], args[1]),
            Ops::Pairwise { op, shape } => {
                let even = b.shuffle(args[0], args[1], every_other(shape, 0));
                let odd = b.shuffle(args[0], args[1], every_other(shape, 1));
                b.vbinary(op, shape, even, odd)
            }
            Ops::Across { op, shape, full, signed, to } => {
                let mut x = args[0];
                if !full && op == BinaryOp::Iadd {
                    let zero = b.vconst(0);
                    x = b.shuffle(x, zero, low_then(16));
                } else if !full && !repeated {
                    x = b.shuffle(x, x, low_then(0));
                }
                let r = b.vreduce(op, shape, x);
                if to == shape.lane_ty() { r } else { b.int_cast(r, to, signed) }
            }
            Ops::AcrossLong { shape, full, signed, to } => {
                let mut x = args[0];
                if !full {
                    let zero = b.vconst(0);
                    x = b.shuffle(x, zero, low_then(16));
                }
                let wide = widened(shape);
                let sums = pairwise_long(b, wide, signed, x);
                let r = b.vreduce(BinaryOp::Iadd, wide, sums);
                if to == wide.lane_ty() { r } else { b.int_cast(r, to, signed) }
            }
            Ops::AcrossPairs { shape, full } => {
                let mut x = args[0];
                let lanes = if full { shape.lanes() } else { shape.lanes() / 2 };
                for _ in 0..lanes.ilog2() {
                    let even = b.shuffle(x, x, every_other(shape, 0));
                    let odd = b.shuffle(x, x, every_other(shape, 1));
                    x = b.vbinary(BinaryOp::Fadd, shape, even, odd);
                }
                b.extract_lane(shape, x, 0)
            }
            Ops::PairwiseLong { shape, signed, accumulate } => {
                let sums = pairwise_long(b, shape, signed, args[usize::from(accumulate)]);
                if accumulate { b.vbinary(BinaryOp::Iadd, shape, args[0], sums) } else { sums }
            }
            Ops::Table { tables, extend } => table(b, usize::from(tables), extend, args),
            Ops::SignBits { shape, to } => {
                let m = b.vbitmask(shape, args[0]);
                if to == shape.bitmask_ty() { m } else { b.int_cast(m, to, false) }
            }
            Ops::ShiftBy { op, shape } => {
                let (x, n, lane) = (args[0], args[1], shape.lane_ty());
                let bits = i64::from(shape.lane_bits());
                if op == BinaryOp::Sshr {
                    let top = b.iconst(Type::I32, bits - 1);
                    let n = b.binary(BinaryOp::Umin, n, top);
                    let n = b.int_cast(n, lane, false);
                    let n = b.splat(shape, n);
                    return b.vbinary(op, shape, x, n);
                }
                let kept = b.icmp_imm(IntCC::Ult, n, bits);
                let kept = b.int_cast(kept, lane, false);
                let kept = b.unary(UnaryOp::Ineg, lane, kept);
                let n = b.int_cast(n, lane, false);
                let n = b.splat(shape, n);
                let r = b.vbinary(op, shape, x, n);
                let kept = b.splat(shape, kept);
                b.vbinary(BinaryOp::Band, shape, r, kept)
            }
            Ops::BlendNegative { shape } => {
                let zero = b.vconst(0);
                let m = b.vicmp(IntCC::Slt, shape.as_int(), args[2], zero);
                b.vselect(m, args[1], args[0])
            }
            Ops::AddSub { shape } => {
                let sub = b.vbinary(BinaryOp::Fsub, shape, args[0], args[1]);
                let add = b.vbinary(BinaryOp::Fadd, shape, args[0], args[1]);
                let lane = (shape.lane_bits() / 8) as u8;
                let idx = std::array::from_fn(|i| i as u8 + if i as u8 / lane % 2 == 1 { 16 } else { 0 });
                b.shuffle(sub, add, idx)
            }
            Ops::CompareLowest { cc, shape } => {
                let x = b.extract_lane(shape, args[0], 0);
                let y = b.extract_lane(shape, args[1], 0);
                let r = b.fcmp(cc, x, y);
                b.int_cast(r, Type::I32, false)
            }
            Ops::Test(flag) => {
                let zero = |b: &mut FunctionBuilder<'_>, v: Value| {
                    let lo = b.extract_lane(VecShape::I64x2, v, 0);
                    let hi = b.extract_lane(VecShape::I64x2, v, 1);
                    let any = b.bor(lo, hi);
                    b.icmp_imm(IntCC::Eq, any, 0)
                };
                let (x, y) = (args[0], args[1]);
                let zf = |b: &mut FunctionBuilder<'_>| {
                    let both = b.vbinary(BinaryOp::Band, VecShape::I64x2, x, y);
                    zero(b, both)
                };
                let cf = |b: &mut FunctionBuilder<'_>| {
                    let not = b.vunary(UnaryOp::Bnot, VecShape::I64x2, x);
                    let rest = b.vbinary(BinaryOp::Band, VecShape::I64x2, not, y);
                    zero(b, rest)
                };
                let r = match flag {
                    TestFlag::Zero => zf(b),
                    TestFlag::Carry => cf(b),
                    TestFlag::Neither => {
                        let (z, c) = (zf(b), cf(b));
                        let either = b.bor(z, c);
                        b.icmp_imm(IntCC::Eq, either, 0)
                    }
                };
                b.int_cast(r, Type::I32, false)
            }
        }
    }
}

/// [`Ops::Table`]. `Swizzle` gives zero for an index of 16 or more, and
/// `index - 16 * k` (mod 256) is below 16 for at most one of the (up to four)
/// tables, so the lookups in each of them can be joined with an or.
fn table(b: &mut FunctionBuilder<'_>, n: usize, extend: bool, args: &[Value]) -> Value {
    const S: VecShape = VecShape::I8x16;
    let (first, rest) = args.split_at(usize::from(extend));
    let (tables, idx) = (&rest[..n], rest[n]);
    let mut acc = b.vbinary(BinaryOp::Swizzle, S, tables[0], idx);
    for (k, &table) in tables.iter().enumerate().skip(1) {
        let off = lanes_of(b, S, 16 * k as u64);
        let at = b.vbinary(BinaryOp::Isub, S, idx, off);
        let part = b.vbinary(BinaryOp::Swizzle, S, table, at);
        acc = b.vbinary(BinaryOp::Bor, S, acc, part);
    }
    let &[default] = first else { return acc };
    let limit = lanes_of(b, S, 16 * n as u64);
    let inside = b.vicmp(IntCC::Ult, S, idx, limit);
    b.vselect(inside, acc, default)
}
