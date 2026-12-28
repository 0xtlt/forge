//! IEEE binary128 operations. Keep values in one 128-bit SIMD register.
//! In particular, never route arithmetic or constants through binary64.

use super::{Legalizer, LibCall, R};
use forge_ir::{BinaryOp, Block, FloatCC, InstData, IntCC, Signature, Type, UnaryOp, Value, VecShape};

// One table supplies the runtime symbols, original ABI signatures and
// reserved function IDs. The compiler runtime uses the TF mode suffix.
macro_rules! quad_calls {
    ($($op:ident => $symbol:literal ($($arg:ident),*) -> $ret:ident),* $(,)?) => {
        #[derive(serde::Serialize, serde::Deserialize, Copy, Clone, PartialEq, Eq, Hash, Debug)]
        pub enum QuadCall { $($op),* }

        impl QuadCall {
            pub(super) const ALL: &[Self] = &[$(Self::$op),*];

            pub(crate) fn name(self) -> &'static str {
                match self { $(Self::$op => $symbol),* }
            }

            pub(super) fn signature(self) -> Signature {
                match self { $(Self::$op => Signature::new(&[$(Type::$arg),*], &[Type::$ret])),* }
            }
        }
    };
}

quad_calls! {
    Add => "__addtf3" (F128, F128) -> F128,
    Sub => "__subtf3" (F128, F128) -> F128,
    Mul => "__multf3" (F128, F128) -> F128,
    Div => "__divtf3" (F128, F128) -> F128,
    Eq => "__eqtf2" (F128, F128) -> I32,
    Ne => "__netf2" (F128, F128) -> I32,
    Lt => "__lttf2" (F128, F128) -> I32,
    Le => "__letf2" (F128, F128) -> I32,
    Gt => "__gttf2" (F128, F128) -> I32,
    Ge => "__getf2" (F128, F128) -> I32,
    Unordered => "__unordtf2" (F128, F128) -> I32,
    ExtendHalf => "__extendhftf2" (F16) -> F128,
    ExtendSingle => "__extendsftf2" (F32) -> F128,
    ExtendDouble => "__extenddftf2" (F64) -> F128,
    ToHalf => "__trunctfhf2" (F128) -> F16,
    ToSingle => "__trunctfsf2" (F128) -> F32,
    ToDouble => "__trunctfdf2" (F128) -> F64,
    ToI32 => "__fixtfsi" (F128) -> I32,
    ToI64 => "__fixtfdi" (F128) -> I64,
    ToI128 => "__fixtfti" (F128) -> I128,
    ToU32 => "__fixunstfsi" (F128) -> I32,
    ToU64 => "__fixunstfdi" (F128) -> I64,
    ToU128 => "__fixunstfti" (F128) -> I128,
    FromI32 => "__floatsitf" (I32) -> F128,
    FromI64 => "__floatditf" (I64) -> F128,
    FromI128 => "__floattitf" (I128) -> F128,
    FromU32 => "__floatunsitf" (I32) -> F128,
    FromU64 => "__floatunditf" (I64) -> F128,
    FromU128 => "__floatuntitf" (I128) -> F128,
    Sqrt => "sqrtq" (F128) -> F128,
    Floor => "floorq" (F128) -> F128,
    Ceil => "ceilq" (F128) -> F128,
    Trunc => "truncq" (F128) -> F128,
    Round => "roundq" (F128) -> F128,
}

impl Legalizer<'_> {
    fn quad_call(&mut self, b: Block, op: QuadCall, args: &[Value]) -> Value {
        self.libcall(b, LibCall::Quad(op), args)[0]
    }

    fn quad_bits(&mut self, b: Block, bits: u128) -> Value {
        self.add1(b, InstData::Vconst { bits: [bits as u64, (bits >> 64) as u64] }, Type::V128)
    }

    fn quad_logic(&mut self, b: Block, op: BinaryOp, x: Value, y: Value) -> Value {
        self.add1(b, InstData::VBinary { op, shape: VecShape::I64x2, args: [x, y] }, Type::V128)
    }

    // The relational helpers disagree on the sign of the unordered result.
    // Always use the helper for this direction and test its signed result.
    fn quad_cmp(&mut self, b: Block, cc: FloatCC, x: Value, y: Value) -> Value {
        use QuadCall as Q;
        let (op, pred) = match cc {
            FloatCC::Eq => (Q::Eq, IntCC::Eq),
            FloatCC::Ne => (Q::Ne, IntCC::Ne),
            FloatCC::Lt => (Q::Lt, IntCC::Slt),
            FloatCC::Le => (Q::Le, IntCC::Sle),
            FloatCC::Gt => (Q::Gt, IntCC::Sgt),
            FloatCC::Ge => (Q::Ge, IntCC::Sge),
            FloatCC::Ord => (Q::Unordered, IntCC::Eq),
            FloatCC::Uno => (Q::Unordered, IntCC::Ne),
        };
        let cmp = self.quad_call(b, op, &[x, y]);
        let zero = self.iconst(b, Type::I32, 0);
        self.icmp(b, pred, cmp, zero)
    }

    fn quad_select(&mut self, b: Block, cond: Value, x: Value, y: Value) -> Value {
        let ones = self.iconst(b, Type::I64, -1);
        let zero = self.iconst(b, Type::I64, 0);
        let bits = self.select(b, cond, ones, zero);
        let mask = self.add1(b, InstData::Splat { shape: VecShape::I64x2, arg: bits }, Type::V128);
        self.add1(b, InstData::VSelect { args: [mask, x, y] }, Type::V128)
    }

    // compiler-rt rounds arithmetic to nearest, ties to even. For
    // |x| < 2^112, the spacing after adding 2^112 is exactly one.
    // Larger values are already integral. Restore the sign, even on zero.
    fn quad_nearest(&mut self, b: Block, x: Value) -> Value {
        let mask = self.quad_bits(b, 1 << 127);
        let sign = self.quad_logic(b, BinaryOp::Band, x, mask);
        let mag = self.quad_logic(b, BinaryOp::Bxor, x, sign);
        let bias = self.quad_bits(b, (0x3fff + 112) << 112);
        let integral = self.quad_cmp(b, FloatCC::Ge, mag, bias);
        let sum = self.quad_call(b, QuadCall::Add, &[mag, bias]);
        let rounded = self.quad_call(b, QuadCall::Sub, &[sum, bias]);
        let result = self.quad_select(b, integral, mag, rounded);
        self.quad_logic(b, BinaryOp::Bor, result, sign)
    }

    fn quad_minmax(&mut self, b: Block, x: Value, y: Value, max: bool) -> Value {
        // Equal finite operands differ only in the sign of zero. For two
        // NaNs return the quieted first payload, as float_minmax_bits does.
        let eq = self.quad_cmp(b, FloatCC::Eq, x, y);
        let pick_x = self.quad_cmp(b, if max { FloatCC::Gt } else { FloatCC::Lt }, x, y);
        let equal = self.quad_logic(b, if max { BinaryOp::Band } else { BinaryOp::Bor }, x, y);
        let ordered = self.quad_select(b, pick_x, x, y);
        let ordered = self.quad_select(b, eq, equal, ordered);
        let xn = self.quad_cmp(b, FloatCC::Uno, x, x);
        let yn = self.quad_cmp(b, FloatCC::Uno, y, y);
        let quiet = self.quad_bits(b, 1 << 111);
        let nan = self.quad_logic(b, BinaryOp::Bor, x, quiet);
        let right_nan = self.quad_select(b, xn, nan, x);
        self.quad_select(b, yn, right_nan, ordered)
    }

    // Compiler runtime conversions have no saturation contract. Use the
    // binary exponent to clamp infinities and out-of-range values. A NaN,
    // including one whose only payload bit is in the low word, gives zero.
    fn quad_to_int(&mut self, b: Block, x: Value, to: Type, signed: bool, result: Value) {
        use QuadCall as Q;
        let call = match (signed, to) {
            (true, Type::I128) => Q::ToI128,
            (false, Type::I128) => Q::ToU128,
            (true, Type::I64) => Q::ToI64,
            (false, Type::I64) => Q::ToU64,
            (true, _) => Q::ToI32,
            (false, _) => Q::ToU32,
        };
        let word = |lane| InstData::ExtractLane { shape: VecShape::I64x2, lane, arg: x };
        let hi = self.add1(b, word(1), Type::I64);
        let lo = self.add1(b, word(0), Type::I64);
        let zero = self.iconst(b, Type::I64, 0);
        let neg = self.icmp(b, IntCC::Slt, hi, zero);
        let mask = self.iconst(b, Type::I64, i64::MAX);
        let mag = self.bin(b, BinaryOp::Band, hi, mask);
        let infinity = self.iconst(b, Type::I64, 0x7fff << 48);
        let nan = self.cmp128(b, IntCC::Ugt, (lo, mag), (zero, infinity));
        let exp = to.bits() - u32::from(signed);
        let threshold = self.iconst(b, Type::I64, i64::from(0x3fff + exp) << 48);
        let overflow = self.icmp(b, IntCC::Uge, mag, threshold);
        let invalid = if signed { overflow } else { self.bin(b, BinaryOp::Bor, overflow, neg) };
        let z = self.quad_bits(b, 0);
        let safe = self.quad_select(b, invalid, z, x);
        let value = self.libcall(b, LibCall::Quad(call), &[safe]);
        let min = if signed { 1u128 << exp } else { 0 };
        let max = u128::MAX >> (128 - exp);
        let mut part = |i: usize| {
            let ty = self.new.value_type(value[i]);
            let lower = self.iconst(b, ty, (min >> (i * 64)) as i64);
            let upper = self.iconst(b, ty, (max >> (i * 64)) as i64);
            let end = self.select(b, neg, lower, upper);
            let zero = self.iconst(b, ty, 0);
            let end = self.select(b, nan, zero, end);
            self.select(b, invalid, end, value[i])
        };
        let lo = part(0);
        if to == Type::I128 {
            let hi = part(1);
            self.set2(result, lo, hi);
        } else {
            let v = if to.bits() < 32 { self.un(b, UnaryOp::Trunc, to, lo) } else { lo };
            self.set(result, v);
        }
    }

    pub(super) fn binary128(&mut self, b: Block, d: InstData, result: Value) -> R<bool> {
        use BinaryOp::*;
        use QuadCall as Q;
        use Type::*;
        use UnaryOp::*;
        let quad = |v| self.old.value_type(self.old.resolve(v)) == F128;
        let v = match d {
            InstData::Fconst { ty: F128, bits } => self.quad_bits(b, bits.into()),
            InstData::Load { ty: F128, addr, flags, offset } => self.add1(b, InstData::Load { ty: V128, addr: self.v(addr), flags, offset }, V128),
            InstData::Select { cond, args: [x, y] } if quad(x) => {
                let c = if self.is128(cond) {
                    let (lo, hi) = self.pair(cond);
                    self.bin(b, Bor, lo, hi)
                } else {
                    self.v(cond)
                };
                self.quad_select(b, c, self.v(x), self.v(y))
            }
            InstData::Fcmp { cc, args: [x, y] } if quad(x) => self.quad_cmp(b, cc, self.v(x), self.v(y)),
            InstData::Binary { op, args: [x, y] } if quad(x) => {
                let (x, y) = (self.v(x), self.v(y));
                match op {
                    Fadd | FaddFast => self.quad_call(b, Q::Add, &[x, y]),
                    Fsub | FsubFast => self.quad_call(b, Q::Sub, &[x, y]),
                    Fmul | FmulFast => self.quad_call(b, Q::Mul, &[x, y]),
                    Fdiv => self.quad_call(b, Q::Div, &[x, y]),
                    Fmin | Fmax => self.quad_minmax(b, x, y, op == Fmax),
                    Fcopysign => {
                        let sign = self.quad_bits(b, 1 << 127);
                        let diff = self.quad_logic(b, Bxor, x, y);
                        let flip = self.quad_logic(b, Band, diff, sign);
                        self.quad_logic(b, Bxor, x, flip)
                    }
                    _ => return Err(format!("{} on f128", op.name())),
                }
            }
            InstData::Unary { op, ty, arg } if ty == F128 || quad(arg) => {
                let from = self.old.value_type(self.old.resolve(arg));
                let x = self.v(arg);
                match op {
                    // The integer pair is split or joined by the i128 path.
                    Bitcast if from == I128 || ty == I128 => return Ok(false),
                    Bitcast => x,
                    Fneg | Fabs => {
                        let mask = self.quad_bits(b, if op == Fneg { 1 << 127 } else { u128::MAX >> 1 });
                        self.quad_logic(b, if op == Fneg { Bxor } else { Band }, x, mask)
                    }
                    Nearest => self.quad_nearest(b, x),
                    FToSSat | FToUSat => {
                        self.quad_to_int(b, x, ty, op == FToSSat, result);
                        return Ok(true);
                    }
                    SToF | UToF if from == I128 => {
                        let (lo, hi) = self.pair(arg);
                        self.quad_call(b, if op == SToF { Q::FromI128 } else { Q::FromU128 }, &[lo, hi])
                    }
                    SToF | UToF => {
                        let call = match (op, from) {
                            (SToF, I64) => Q::FromI64,
                            (UToF, I64) => Q::FromU64,
                            (SToF, _) => Q::FromI32,
                            _ => Q::FromU32,
                        };
                        let value = if from.bits() < 32 { self.un(b, if op == SToF { Sext } else { Uext }, I32, x) } else { x };
                        self.quad_call(b, call, &[value])
                    }
                    _ => {
                        let call = match (op, from, ty) {
                            (FPromote, F16, _) => Q::ExtendHalf,
                            (FPromote, F32, _) => Q::ExtendSingle,
                            (FPromote, F64, _) => Q::ExtendDouble,
                            (FDemote, _, F16) => Q::ToHalf,
                            (FDemote, _, F32) => Q::ToSingle,
                            (FDemote, _, F64) => Q::ToDouble,
                            (Sqrt, _, _) => Q::Sqrt,
                            (Round, _, _) => Q::Round,
                            (FTrunc, _, _) => Q::Trunc,
                            (Floor, _, _) => Q::Floor,
                            (Ceil, _, _) => Q::Ceil,
                            _ => return Err(format!("{} from {from} to {ty}", op.name())),
                        };
                        self.quad_call(b, call, &[x])
                    }
                }
            }
            _ => return Ok(false),
        };
        self.set(result, v);
        Ok(true)
    }
}
