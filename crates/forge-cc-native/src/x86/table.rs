//! The intrinsics of GNU C's <immintrin.h>, up to AVX2, FMA, BMI, AES and
//! SHA. A program gets one from the table when it names it: none of them is
//! declared, so that the header costs nothing. MMX, the string comparisons of
//! SSE4.2 and AVX-512 are missing.
//!
//! The integration test of the same name runs each row against GCC. It
//! includes this file, which therefore only depends on the IR.
use forge_ir::{
    BinaryOp as B, FloatCC as F, FuncId, InstData, IntCC, MemFlags, OverflowOp, Type, UnaryOp as U,
    Value, VecShape,
    builder::FunctionBuilder,
    llvm_intrinsic::{Ops, TestFlag},
};

/// How to compute an intrinsic. A letter stands for the type of the lanes:
/// 1, 2, 4 and 8 for integers of that many bytes, f and g for float and
/// double.
pub enum Code {
    /// The same operation on each lane.
    Bin(B, char),
    Un(U, char),
    Cmp(IntCC, char),
    /// The intrinsic with these names in LLVM, for 16 and for 32 bytes, and
    /// the lanes of its result and operands (- for a scalar).
    Llvm(&'static str, &'static str),
    /// An instruction in the registry of the IR. Its immediate operand is a
    /// part of the name.
    Raw(&'static str),
    /// An instruction without operands, in hexadecimal, as an assembly
    /// statement has it: also a barrier for the memory.
    Asm(&'static str),
    /// Other IR.
    Do(fn(&mut Emit, &[Value]) -> Value),
    /// The same with an instruction of the registry, which has these types.
    With(&'static str, &'static str, fn(&mut Emit, &[Value]) -> Value),
    /// For 16 and for 32 bytes.
    Two(&'static Code, &'static Code),
}
use Code::{Asm, Bin, Cmp, Do, Llvm, Raw, Two, Un, With};

/// The name of an intrinsic, its types, the extensions it needs and its code.
/// An @ stands for _mm_ and _mm256_, and at the end of a name for 128 and
/// 256. The extensions are then those of both.
///
/// The types are those of the result and of the parameters. v, s and d are
/// vectors of integers, float and double as wide as the name says, x, y and
/// z those of 16 bytes and X, Y and Z of 32 bytes. b, h, i and l are signed
/// integers and B, H, u and m unsigned ones, from char to long long, and f
/// and g float and double. # is a constant, 0 is void, * precedes the type of
/// a pointer and & that of a pointer to const. A dot repeats what follows for
/// each lane.
pub struct Row(
    pub &'static str,
    pub &'static str,
    pub &'static str,
    pub Code,
);

/// The IR of one intrinsic.
pub struct Emit<'a, 'b> {
    pub b: &'a mut FunctionBuilder<'b>,
    pub wide: bool,
    /// The constant operands, which the values leave out.
    pub imm: &'a [i64],
    pub callee: Option<FuncId>,
}

fn shape(lane: char, wide: bool) -> VecShape {
    let ty = match lane {
        '1' => Type::I8,
        '2' => Type::I16,
        '4' => Type::I32,
        '8' => Type::I64,
        'f' => Type::F32,
        _ => Type::F64,
    };
    VecShape::with_lane(ty, if wide { 256 } else { 128 }).unwrap()
}
pub fn lane_type(lane: char) -> Type {
    shape(lane, false).lane_ty()
}

fn constant(b: &FunctionBuilder<'_>, v: Value) -> Option<u64> {
    match *b.func.value_inst_data(b.func.resolve(v))? {
        InstData::Iconst { ty, imm } => Some(imm as u64 & ty.mask()),
        InstData::Fconst { bits, .. } => Some(bits),
        _ => None,
    }
}
/// A vector from the values of its lanes.
pub fn from_lanes(b: &mut FunctionBuilder<'_>, shape: VecShape, lanes: &[Value]) -> Value {
    if shape.bits() == 256 {
        let (lo, hi) = lanes.split_at(lanes.len() / 2);
        let (lo, hi) = (
            from_lanes(b, shape.half(), lo),
            from_lanes(b, shape.half(), hi),
        );
        return b.vconcat(lo, hi);
    }
    // The constant lanes first, all at once.
    let width = shape.lane_bits();
    let mut bits = 0;
    for (i, &v) in (0..).zip(lanes) {
        bits |= u128::from(constant(b, v).unwrap_or(0)) << (width * i);
    }
    let mut v = b.vconst(bits);
    for (i, &x) in (0..).zip(lanes) {
        if constant(b, x).is_none() {
            v = b.insert_lane(shape, v, i, x);
        }
    }
    v
}

impl Emit<'_, '_> {
    /// The value of the operations that need no call.
    pub fn code(&mut self, code: &Code, a: &[Value]) -> Value {
        match *code {
            Bin(op, lane) => self.b.vbinary(op, shape(lane, self.wide), a[0], a[1]),
            Un(op, lane) => self.b.vunary(op, shape(lane, self.wide), a[0]),
            Cmp(cc, lane) => self.b.vicmp(cc, shape(lane, self.wide), a[0], a[1]),
            Do(f) | With(.., f) => f(self, a),
            Llvm(..) | Raw(_) | Asm(_) | Two(..) => unreachable!(),
        }
    }
    fn zero(&mut self) -> Value {
        let half = self.b.vconst(0);
        if self.wide {
            self.b.vconcat(half, half)
        } else {
            half
        }
    }
    fn all(&mut self, lane: char, x: Value) -> Value {
        self.b.splat(shape(lane, self.wide), x)
    }
    fn each(&mut self, lane: char, n: i64) -> Value {
        let n = self.b.iconst(lane_type(lane), n);
        self.all(lane, n)
    }
    fn lanes(&mut self, lane: char, values: &[Value]) -> Value {
        from_lanes(self.b, shape(lane, self.wide), values)
    }
    fn reversed(&mut self, lane: char, values: &[Value]) -> Value {
        let mut values = values.to_vec();
        values.reverse();
        self.lanes(lane, &values)
    }
    // A lane of a vector of 16 or 32 bytes.
    fn get(&mut self, lane: char, v: Value, i: i64) -> Value {
        let shape = shape(lane, false);
        let n = i64::from(shape.lanes());
        let v = if self.b.func.value_type(v) == Type::V256 {
            self.b.vhalf(i / n % 2 != 0, v)
        } else {
            v
        };
        self.b.extract_lane(shape, v, (i % n) as u8)
    }
    fn set(&mut self, lane: char, v: Value, i: i64, x: Value) -> Value {
        let shape = shape(lane, false);
        let n = i64::from(shape.lanes());
        if self.b.func.value_type(v) != Type::V256 {
            return self.b.insert_lane(shape, v, (i % n) as u8, x);
        }
        let (mut lo, mut hi) = (self.b.vhalf(false, v), self.b.vhalf(true, v));
        let half = if i / n % 2 != 0 { &mut hi } else { &mut lo };
        *half = self.b.insert_lane(shape, *half, (i % n) as u8, x);
        self.b.vconcat(lo, hi)
    }
    // The lanes of the two vectors of 16 bytes that idx names.
    fn pick<const N: usize>(&mut self, a: Value, b: Value, idx: [i64; N]) -> Value {
        let size = 16 / N;
        let bytes = std::array::from_fn(|i| (idx[i / size] as usize * size + i % size) as u8);
        self.b.shuffle(a, b, bytes)
    }
    // Two bits of the constant operand for each lane.
    fn field(&self, i: u32) -> i64 {
        self.imm[0] >> (2 * i) & 3
    }
    // The lanes of b where the constant operand has a bit.
    fn blend<const N: usize>(&mut self, a: &[Value]) -> Value {
        let mask = self.imm[0];
        let idx = std::array::from_fn(|i| i as i64 + (mask >> i & 1) * N as i64);
        self.pick::<N>(a[0], a[1], idx)
    }
    fn load(&mut self, p: Value, aligned: bool) -> Value {
        let (ty, flags) = self.access(aligned);
        self.b.load(ty, flags, p, 0)
    }
    fn store(&mut self, p: Value, v: Value, aligned: bool) -> Value {
        let (_, flags) = self.access(aligned);
        self.b.store(flags, v, p, 0);
        Value::INVALID
    }
    fn access(&self, aligned: bool) -> (Type, MemFlags) {
        match (self.wide, aligned) {
            (true, _) => (Type::V256, MemFlags(0)),
            (false, true) => (Type::V128, MemFlags::ALIGN16),
            (false, false) => (Type::V128, MemFlags(0)),
        }
    }
    fn load_scalar(&mut self, lane: char, p: Value) -> Value {
        self.b.load(lane_type(lane), MemFlags(0), p, 0)
    }
    fn store_scalar(&mut self, p: Value, x: Value) -> Value {
        self.b.store(MemFlags(0), x, p, 0);
        Value::INVALID
    }
    // One lane in a vector of zeros.
    fn alone(&mut self, lane: char, x: Value) -> Value {
        let zero = self.b.vconst(0);
        self.set(lane, zero, 0, x)
    }
    // An unsigned count of lanes or more leaves nothing, or the sign.
    fn shift(&mut self, op: B, lane: char, a: &[Value]) -> Value {
        let shape = shape(lane, self.wide);
        let bits = i64::from(shape.lane_bits());
        let Some(n) = constant(self.b, a[1]) else {
            return Ops::ShiftBy { op, shape }.emit(self.b, a, false);
        };
        let n = match n as i64 {
            n if n < bits => n,
            _ if op == B::Sshr => bits - 1,
            _ => return self.zero(),
        };
        let n = self.each(lane, n);
        self.b.vbinary(op, shape, a[0], n)
    }
    // All bytes to the left (n > 0) or to the right, in 16 bytes.
    fn bytes(&mut self, v: Value, n: i64) -> Value {
        let zero = self.b.vconst(0);
        self.pick(
            v,
            zero,
            std::array::from_fn::<i64, 16, _>(|i| {
                let from = i as i64 - n;
                if (0..16).contains(&from) { from } else { 16 }
            }),
        )
    }
    fn saturating(&mut self, op: OverflowOp, lane: char, x: Value, y: Value) -> Value {
        let s = shape(lane, self.wide);
        let bin = |c: &mut Self, op, a, b| c.b.vbinary(op, s, a, b);
        match op {
            OverflowOp::Uadd => {
                let r = bin(self, B::Iadd, x, y);
                let over = self.b.vicmp(IntCC::Ult, s, r, x);
                bin(self, B::Bor, r, over)
            }
            OverflowOp::Usub => {
                let m = bin(self, B::Umax, x, y);
                bin(self, B::Isub, m, y)
            }
            _ => {
                let add = op == OverflowOp::Sadd;
                let r = bin(self, if add { B::Iadd } else { B::Isub }, x, y);
                let changed = bin(self, B::Bxor, x, r);
                let other = bin(self, B::Bxor, y, if add { r } else { x });
                let over = bin(self, B::Band, changed, other);
                // The limit on the side of x.
                let bits = i64::from(s.lane_bits());
                let (top, max) = (
                    self.each(lane, bits - 1),
                    self.each(lane, (1 << (bits - 1)) - 1),
                );
                let sign = bin(self, B::Sshr, x, top);
                let limit = bin(self, B::Bxor, sign, max);
                let over = bin(self, B::Sshr, over, top);
                self.b.vselect(over, limit, r)
            }
        }
    }
    fn abs(&mut self, lane: char, x: Value) -> Value {
        let s = shape(lane, self.wide);
        let minus = self.b.vunary(U::Ineg, s, x);
        self.b.vbinary(B::Smax, s, x, minus)
    }
    fn negate(&mut self, v: Value) -> Value {
        self.b.vunary(U::Bnot, shape('8', self.wide), v)
    }
    fn compare(&mut self, cc: F, lane: char, not: bool, x: Value, y: Value) -> Value {
        let r = self.b.vfcmp(cc, shape(lane, self.wide), x, y);
        if not { self.negate(r) } else { r }
    }
    // The products of the lower halves of the lanes of 64 bits.
    fn multiply(&mut self, signed: bool, a: &[Value]) -> Value {
        let s = shape('8', false);
        let mut half = |x| {
            if !signed {
                let low = self.each('8', 0xffff_ffff);
                return self.b.vbinary(B::Band, s, x, low);
            }
            let n = self.each('8', 32);
            let up = self.b.vbinary(B::Ishl, s, x, n);
            self.b.vbinary(B::Sshr, s, up, n)
        };
        let (x, y) = (half(a[0]), half(a[1]));
        self.b.vbinary(B::Imul, s, x, y)
    }
    // The first lanes of 16 bytes in lanes of `to` bytes.
    fn extend(&mut self, from: usize, to: usize, signed: bool, v: Value) -> Value {
        let zero = self.b.vconst(0);
        let bytes: [i64; 16] = std::array::from_fn(|i| {
            let (lane, i) = (i / to, i % to);
            // At the top, for the shift to bring the sign down.
            let i = i.checked_sub(if signed { to - from } else { 0 });
            i.filter(|&i| i < from)
                .map_or(16, |i| (lane * from + i) as i64)
        });
        let wide = self.pick(v, zero, bytes);
        if !signed {
            return wide;
        }
        let lane = ['2', '4', '8'][to.ilog2() as usize - 1];
        let n = self.each(lane, 8 * (to - from) as i64);
        self.b.vbinary(B::Sshr, shape(lane, false), wide, n)
    }
    fn halves(&mut self, v: Value) -> (Value, Value) {
        (self.b.vhalf(false, v), self.b.vhalf(true, v))
    }
    fn insert_half(&mut self, a: &[Value]) -> Value {
        let (lo, hi) = self.halves(a[0]);
        if self.imm[0] & 1 == 0 {
            self.b.vconcat(a[1], hi)
        } else {
            self.b.vconcat(lo, a[1])
        }
    }
    fn unary(&mut self, op: U, ty: Type, x: Value) -> Value {
        self.b.unary(op, ty, x)
    }
    fn int(&mut self, v: Value) -> Value {
        self.b.int_cast(v, Type::I32, false)
    }
    fn bxor_imm(&mut self, x: Value, n: i64) -> Value {
        let n = self.b.iconst(Type::I32, n);
        self.b.bxor(x, n)
    }
    fn less_one(&mut self, x: Value) -> Value {
        self.b.iadd_imm(x, -1)
    }
    fn call(&mut self, args: &[Value], ret: Type) -> Value {
        let call = self.b.call(self.callee.unwrap(), args, &[ret]);
        self.b.func.first_result(call)
    }
    // The first lanes of three vectors, the others from the first one.
    fn first(&mut self, lane: char, a: &[Value]) -> Value {
        let args = [0, 1, 2].map(|i| self.get(lane, a[i], 0));
        let r = self.call(&args, lane_type(lane));
        self.set(lane, a[0], 0, r)
    }
    // Runs code on a condition, for a value that is otherwise old.
    fn when(&mut self, yes: Value, old: Value, code: impl FnOnce(&mut Self) -> Value) -> Value {
        let (run, done) = (self.b.create_block(), self.b.create_block());
        let ty = self.b.func.value_type(old);
        let result = self.b.append_block_param(done, ty);
        self.b.brif(yes, run, &[], done, &[old]);
        self.b.seal_block(run);
        self.b.switch_to_block(run);
        let new = code(self);
        self.b.jump(done, &[new]);
        self.b.seal_block(done);
        self.b.switch_to_block(done);
        result
    }
    fn negative(&mut self, x: Value) -> Value {
        self.b.icmp_imm(IntCC::Slt, x, 0)
    }
    // One load for each lane. The mask, if there is one, has the sign of
    // those to load, the others come from the first operand.
    fn gather(&mut self, elem: char, index: char, n: i64, a: &[Value]) -> Value {
        let (base, at, old) = match *a {
            [base, at] => (base, at, None),
            [src, base, at, mask] => (base, at, Some((src, mask))),
            _ => unreachable!(),
        };
        let mask_lane = if matches!(elem, '4' | 'f') { '4' } else { '8' };
        let mut lanes = vec![];
        for i in 0..n {
            let index = self.get(index, at, i);
            let index = self.b.int_cast(index, Type::I64, true);
            let offset = self.b.imul_imm(index, self.imm[0]);
            let p = self.b.iadd(base, offset);
            lanes.push(match old {
                None => self.load_scalar(elem, p),
                Some((src, mask)) => {
                    let yes = self.get(mask_lane, mask, i);
                    let (yes, old) = (self.negative(yes), self.get(elem, src, i));
                    self.when(yes, old, |c| c.load_scalar(elem, p))
                }
            });
        }
        // Two addresses fill half of a vector with lanes of 32 bits.
        while lanes.len() * shape(elem, false).lane_bits() as usize / 8 % 16 != 0 {
            let zero = self.b.iconst(Type::I32, 0);
            let zero = match elem {
                'f' => self.unary(U::Bitcast, Type::F32, zero),
                _ => zero,
            };
            lanes.push(zero);
        }
        let wide = lanes.len() as u32 * shape(elem, false).lane_bits() == 256;
        from_lanes(self.b, shape(elem, wide), &lanes)
    }
    fn carry(&mut self, op: OverflowOp, a: &[Value]) -> Value {
        let ty = self.b.func.value_type(a[1]);
        let one = self.b.icmp_imm(IntCC::Ne, a[0], 0);
        let one = self.b.int_cast(one, ty, false);
        let (r, x) = self.b.overflow(op, a[1], a[2]);
        let (r, y) = self.b.overflow(op, r, one);
        self.store_scalar(a[3], r);
        self.b.bor(x, y)
    }
    fn rotate(&mut self, op: B, a: &[Value]) -> Value {
        let ty = self.b.func.value_type(a[0]);
        let n = self.b.int_cast(a[1], ty, false);
        self.b.binary(op, a[0], n)
    }
}

// The comparisons of floating lanes under one name.
macro_rules! compare {
    ($name:literal, $cc:ident, $not:literal, $x:literal, $y:literal) => {
        &[
            Row(
                concat!("_mm_cmp", $name, "_ps"),
                "yyy",
                "sse",
                Do(|c, a| c.compare(F::$cc, 'f', $not, a[$x], a[$y])),
            ),
            Row(
                concat!("_mm_cmp", $name, "_pd"),
                "zzz",
                "sse2",
                Do(|c, a| c.compare(F::$cc, 'g', $not, a[$x], a[$y])),
            ),
            Row(
                concat!("_mm_cmp", $name, "_ss"),
                "yyy",
                "sse",
                Do(|c, a| {
                    let r = c.compare(F::$cc, 'f', $not, a[$x], a[$y]);
                    c.pick(r, a[0], [0, 5, 6, 7])
                }),
            ),
            Row(
                concat!("_mm_cmp", $name, "_sd"),
                "zzz",
                "sse2",
                Do(|c, a| {
                    let r = c.compare(F::$cc, 'g', $not, a[$x], a[$y]);
                    c.pick(r, a[0], [0, 3])
                }),
            ),
        ]
    };
}
macro_rules! compare_first {
    ($name:literal) => {
        &[
            Row(
                concat!("_mm_comi", $name, "_ss"),
                "iyy",
                "sse",
                Llvm(concat!("sse.comi", $name, ".ss"), "-ff"),
            ),
            Row(
                concat!("_mm_ucomi", $name, "_ss"),
                "iyy",
                "sse",
                Llvm(concat!("sse.ucomi", $name, ".ss"), "-ff"),
            ),
            Row(
                concat!("_mm_comi", $name, "_sd"),
                "izz",
                "sse2",
                Llvm(concat!("sse2.comi", $name, ".sd"), "-gg"),
            ),
            Row(
                concat!("_mm_ucomi", $name, "_sd"),
                "izz",
                "sse2",
                Llvm(concat!("sse2.ucomi", $name, ".sd"), "-gg"),
            ),
        ]
    };
}
macro_rules! arithmetic {
    ($name:literal, $op:ident) => {
        &[
            Row(
                concat!("@", $name, "_ps"),
                "sss",
                "sse/avx",
                Bin(B::$op, 'f'),
            ),
            Row(
                concat!("@", $name, "_pd"),
                "ddd",
                "sse2/avx",
                Bin(B::$op, 'g'),
            ),
            Row(
                concat!("_mm_", $name, "_ss"),
                "yyy",
                "sse",
                Do(|c, a| {
                    let (x, y) = (c.get('f', a[0], 0), c.get('f', a[1], 0));
                    let r = c.b.binary(B::$op, x, y);
                    c.set('f', a[0], 0, r)
                }),
            ),
            Row(
                concat!("_mm_", $name, "_sd"),
                "zzz",
                "sse2",
                Do(|c, a| {
                    let (x, y) = (c.get('g', a[0], 0), c.get('g', a[1], 0));
                    let r = c.b.binary(B::$op, x, y);
                    c.set('g', a[0], 0, r)
                }),
            ),
        ]
    };
}
macro_rules! fused {
    ($name:literal) => {
        &[
            Row(
                concat!("@f", $name, "_ps"),
                "ssss",
                "fma/fma",
                Llvm(
                    concat!("fma.vf", $name, ".ps/fma.vf", $name, ".ps.256"),
                    "ffff",
                ),
            ),
            Row(
                concat!("@f", $name, "_pd"),
                "dddd",
                "fma/fma",
                Llvm(
                    concat!("fma.vf", $name, ".pd/fma.vf", $name, ".pd.256"),
                    "gggg",
                ),
            ),
            Row(
                concat!("_mm_f", $name, "_ss"),
                "yyyy",
                "fma",
                With(concat!("vf", $name, "_ss"), "ffff", |c, a| c.first('f', a)),
            ),
            Row(
                concat!("_mm_f", $name, "_sd"),
                "zzzz",
                "fma",
                With(concat!("vf", $name, "_sd"), "gggg", |c, a| c.first('g', a)),
            ),
        ]
    };
}
macro_rules! extend {
    ($from:literal, $to:literal, $m:literal, $n:literal, $code:literal) => {
        &[
            Row(
                concat!("@cvtepi", $from, "_epi", $to),
                "vx",
                "sse4.1/avx2",
                Two(
                    &Do(|c, a| c.extend($m, $n, true, a[0])),
                    &Raw(concat!("vpmovsx", $code, "_256")),
                ),
            ),
            Row(
                concat!("@cvtepu", $from, "_epi", $to),
                "vx",
                "sse4.1/avx2",
                Two(
                    &Do(|c, a| c.extend($m, $n, false, a[0])),
                    &Raw(concat!("vpmovzx", $code, "_256")),
                ),
            ),
        ]
    };
}
// $v is the type of the lanes in memory, $s that of the vector.
macro_rules! gather {
    ($index:literal, $suffix:literal, $lane:literal, $at:literal, $v:literal, $s16:literal, $s32:literal, $x32:literal, $n16:literal, $n32:literal) => {
        &[
            Row(
                concat!("_mm_", $index, "gather_", $suffix),
                concat!($s16, "&", $v, "x#"),
                "avx2",
                Do(|c, a| c.gather($lane, $at, $n16, a)),
            ),
            Row(
                concat!("_mm256_", $index, "gather_", $suffix),
                concat!($s32, "&", $v, $x32, "#"),
                "avx2",
                Do(|c, a| c.gather($lane, $at, $n32, a)),
            ),
            Row(
                concat!("_mm_mask_", $index, "gather_", $suffix),
                concat!($s16, $s16, "&", $v, "x", $s16, "#"),
                "avx2",
                Do(|c, a| c.gather($lane, $at, $n16, a)),
            ),
            Row(
                concat!("_mm256_mask_", $index, "gather_", $suffix),
                concat!($s32, $s32, "&", $v, $x32, $s32, "#"),
                "avx2",
                Do(|c, a| c.gather($lane, $at, $n32, a)),
            ),
        ]
    };
}

pub const TABLES: &[&[Row]] = &[
    INTEGERS,
    LANES,
    WIDE,
    FLOATS,
    CONVERSIONS,
    MEMORY,
    OTHERS,
    SCALARS,
    compare!("eq", Eq, false, 0, 1),
    compare!("lt", Lt, false, 0, 1),
    compare!("le", Le, false, 0, 1),
    compare!("gt", Lt, false, 1, 0),
    compare!("ge", Le, false, 1, 0),
    compare!("neq", Ne, false, 0, 1),
    compare!("nlt", Lt, true, 0, 1),
    compare!("nle", Le, true, 0, 1),
    compare!("ngt", Lt, true, 1, 0),
    compare!("nge", Le, true, 1, 0),
    compare!("ord", Ord, false, 0, 1),
    compare!("unord", Uno, false, 0, 1),
    compare_first!("eq"),
    compare_first!("lt"),
    compare_first!("le"),
    compare_first!("gt"),
    compare_first!("ge"),
    compare_first!("neq"),
    arithmetic!("add", Fadd),
    arithmetic!("sub", Fsub),
    arithmetic!("mul", Fmul),
    arithmetic!("div", Fdiv),
    &[
        Row(
            "@fmaddsub_ps",
            "ssss",
            "fma/fma",
            Llvm("fma.vfmaddsub.ps/fma.vfmaddsub.ps.256", "ffff"),
        ),
        Row(
            "@fmaddsub_pd",
            "dddd",
            "fma/fma",
            Llvm("fma.vfmaddsub.pd/fma.vfmaddsub.pd.256", "gggg"),
        ),
        Row(
            "@fmsubadd_ps",
            "ssss",
            "fma/fma",
            Llvm("fma.vfmsubadd.ps/fma.vfmsubadd.ps.256", "ffff"),
        ),
        Row(
            "@fmsubadd_pd",
            "dddd",
            "fma/fma",
            Llvm("fma.vfmsubadd.pd/fma.vfmsubadd.pd.256", "gggg"),
        ),
    ],
    fused!("madd"),
    fused!("msub"),
    fused!("nmadd"),
    fused!("nmsub"),
    extend!("8", "16", 1, 2, "bw"),
    extend!("8", "32", 1, 4, "bd"),
    extend!("8", "64", 1, 8, "bq"),
    extend!("16", "32", 2, 4, "wd"),
    extend!("16", "64", 2, 8, "wq"),
    extend!("32", "64", 4, 8, "dq"),
    gather!("i32", "epi32", '4', '4', "i", "x", "X", "X", 4, 8),
    gather!("i32", "epi64", '8', '4', "l", "x", "X", "x", 2, 4),
    gather!("i64", "epi32", '4', '8', "i", "x", "x", "X", 2, 4),
    gather!("i64", "epi64", '8', '8', "l", "x", "X", "X", 2, 4),
    gather!("i32", "ps", 'f', '4', "f", "y", "Y", "X", 4, 8),
    gather!("i32", "pd", 'g', '4', "g", "z", "Z", "x", 2, 4),
    gather!("i64", "ps", 'f', '8', "f", "y", "y", "X", 2, 4),
    gather!("i64", "pd", 'g', '8', "g", "z", "Z", "X", 2, 4),
];

#[rustfmt::skip]
const INTEGERS: &[Row] = &[
    Row("@add_epi8", "vvv", "sse2/avx2", Bin(B::Iadd, '1')),
    Row("@add_epi16", "vvv", "sse2/avx2", Bin(B::Iadd, '2')),
    Row("@add_epi32", "vvv", "sse2/avx2", Bin(B::Iadd, '4')),
    Row("@add_epi64", "vvv", "sse2/avx2", Bin(B::Iadd, '8')),
    Row("@sub_epi8", "vvv", "sse2/avx2", Bin(B::Isub, '1')),
    Row("@sub_epi16", "vvv", "sse2/avx2", Bin(B::Isub, '2')),
    Row("@sub_epi32", "vvv", "sse2/avx2", Bin(B::Isub, '4')),
    Row("@sub_epi64", "vvv", "sse2/avx2", Bin(B::Isub, '8')),
    Row("@adds_epi8", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Sadd, '1', a[0], a[1])), &Raw("vpaddsb_256"))),
    Row("@adds_epi16", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Sadd, '2', a[0], a[1])), &Raw("vpaddsw_256"))),
    Row("@adds_epu8", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Uadd, '1', a[0], a[1])), &Raw("vpaddusb_256"))),
    Row("@adds_epu16", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Uadd, '2', a[0], a[1])), &Raw("vpaddusw_256"))),
    Row("@subs_epi8", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Ssub, '1', a[0], a[1])), &Raw("vpsubsb_256"))),
    Row("@subs_epi16", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Ssub, '2', a[0], a[1])), &Raw("vpsubsw_256"))),
    Row("@subs_epu8", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Usub, '1', a[0], a[1])), &Raw("vpsubusb_256"))),
    Row("@subs_epu16", "vvv", "sse2/avx2", Two(&Do(|c, a| c.saturating(OverflowOp::Usub, '2', a[0], a[1])), &Raw("vpsubusw_256"))),
    Row("@mullo_epi16", "vvv", "sse2/avx2", Bin(B::Imul, '2')),
    Row("@mullo_epi32", "vvv", "sse4.1/avx2", Bin(B::Imul, '4')),
    Row("@mulhi_epi16", "vvv", "sse2/avx2", Llvm("sse2.pmulh.w/avx2.pmulh.w", "222")),
    Row("@mulhi_epu16", "vvv", "sse2/avx2", Llvm("sse2.pmulhu.w/avx2.pmulhu.w", "222")),
    Row("@mulhrs_epi16", "vvv", "ssse3/avx2", Llvm("ssse3.pmul.hr.sw.128/avx2.pmul.hr.sw", "222")),
    Row("@mul_epu32", "vvv", "sse2/avx2", Two(&Do(|c, a| c.multiply(false, a)), &Raw("vpmuludq_256"))),
    Row("@mul_epi32", "vvv", "sse4.1/avx2", Two(&Do(|c, a| c.multiply(true, a)), &Raw("vpmuldq_256"))),
    Row("@madd_epi16", "vvv", "sse2/avx2", Llvm("sse2.pmadd.wd/avx2.pmadd.wd", "422")),
    Row("@maddubs_epi16", "vvv", "ssse3/avx2", Llvm("ssse3.pmadd.ub.sw.128/avx2.pmadd.ub.sw", "211")),
    Row("@sad_epu8", "vvv", "sse2/avx2", Llvm("sse2.psad.bw/avx2.psad.bw", "811")),
    Row("@mpsadbw_epu8", "vvv#", "sse4.1/avx2", Llvm("sse41.mpsadbw/avx2.mpsadbw", "211-")),
    Row("@avg_epu8", "vvv", "sse2/avx2", Llvm("sse2.pavg.b/avx2.pavg.b", "111")),
    Row("@avg_epu16", "vvv", "sse2/avx2", Llvm("sse2.pavg.w/avx2.pavg.w", "222")),
    Row("@abs_epi8", "vv", "ssse3/avx2", Two(&Do(|c, a| c.abs('1', a[0])), &Raw("vpabsb_256"))),
    Row("@abs_epi16", "vv", "ssse3/avx2", Two(&Do(|c, a| c.abs('2', a[0])), &Raw("vpabsw_256"))),
    Row("@abs_epi32", "vv", "ssse3/avx2", Two(&Do(|c, a| c.abs('4', a[0])), &Raw("vpabsd_256"))),
    Row("@sign_epi8", "vvv", "ssse3/avx2", Llvm("ssse3.psign.b.128/avx2.psign.b", "111")),
    Row("@sign_epi16", "vvv", "ssse3/avx2", Llvm("ssse3.psign.w.128/avx2.psign.w", "222")),
    Row("@sign_epi32", "vvv", "ssse3/avx2", Llvm("ssse3.psign.d.128/avx2.psign.d", "444")),
    Row("@hadd_epi16", "vvv", "ssse3/avx2", Llvm("ssse3.phadd.w.128/avx2.phadd.w", "222")),
    Row("@hadd_epi32", "vvv", "ssse3/avx2", Llvm("ssse3.phadd.d.128/avx2.phadd.d", "444")),
    Row("@hsub_epi16", "vvv", "ssse3/avx2", Llvm("ssse3.phsub.w.128/avx2.phsub.w", "222")),
    Row("@hsub_epi32", "vvv", "ssse3/avx2", Llvm("ssse3.phsub.d.128/avx2.phsub.d", "444")),
    Row("@hadds_epi16", "vvv", "ssse3/avx2", Two(&Do(|c, a| {
        let even = c.pick(a[0], a[1], [0, 2, 4, 6, 8, 10, 12, 14]);
        let odd = c.pick(a[0], a[1], [1, 3, 5, 7, 9, 11, 13, 15]);
        c.saturating(OverflowOp::Sadd, '2', even, odd)
    }), &Raw("vphaddsw_256"))),
    Row("@hsubs_epi16", "vvv", "ssse3/avx2", Two(&Do(|c, a| {
        let even = c.pick(a[0], a[1], [0, 2, 4, 6, 8, 10, 12, 14]);
        let odd = c.pick(a[0], a[1], [1, 3, 5, 7, 9, 11, 13, 15]);
        c.saturating(OverflowOp::Ssub, '2', even, odd)
    }), &Raw("vphsubsw_256"))),
    Row("@min_epi8", "vvv", "sse4.1/avx2", Bin(B::Smin, '1')),
    Row("@min_epi16", "vvv", "sse2/avx2", Bin(B::Smin, '2')),
    Row("@min_epi32", "vvv", "sse4.1/avx2", Bin(B::Smin, '4')),
    Row("@min_epu8", "vvv", "sse2/avx2", Bin(B::Umin, '1')),
    Row("@min_epu16", "vvv", "sse4.1/avx2", Bin(B::Umin, '2')),
    Row("@min_epu32", "vvv", "sse4.1/avx2", Bin(B::Umin, '4')),
    Row("@max_epi8", "vvv", "sse4.1/avx2", Bin(B::Smax, '1')),
    Row("@max_epi16", "vvv", "sse2/avx2", Bin(B::Smax, '2')),
    Row("@max_epi32", "vvv", "sse4.1/avx2", Bin(B::Smax, '4')),
    Row("@max_epu8", "vvv", "sse2/avx2", Bin(B::Umax, '1')),
    Row("@max_epu16", "vvv", "sse4.1/avx2", Bin(B::Umax, '2')),
    Row("@max_epu32", "vvv", "sse4.1/avx2", Bin(B::Umax, '4')),
    Row("_mm_minpos_epu16", "xx", "sse4.1", Llvm("sse41.phminposuw", "22")),
    Row("@and_si@", "vvv", "sse2/avx2", Bin(B::Band, '8')),
    Row("@or_si@", "vvv", "sse2/avx2", Bin(B::Bor, '8')),
    Row("@xor_si@", "vvv", "sse2/avx2", Bin(B::Bxor, '8')),
    Row("@andnot_si@", "vvv", "sse2/avx2", Do(|c, a| { let n = c.negate(a[0]); c.b.vbinary(B::Band, shape('8', c.wide), n, a[1]) })),
    Row("@cmpeq_epi8", "vvv", "sse2/avx2", Cmp(IntCC::Eq, '1')),
    Row("@cmpeq_epi16", "vvv", "sse2/avx2", Cmp(IntCC::Eq, '2')),
    Row("@cmpeq_epi32", "vvv", "sse2/avx2", Cmp(IntCC::Eq, '4')),
    Row("@cmpeq_epi64", "vvv", "sse4.1/avx2", Cmp(IntCC::Eq, '8')),
    Row("@cmpgt_epi8", "vvv", "sse2/avx2", Cmp(IntCC::Sgt, '1')),
    Row("@cmpgt_epi16", "vvv", "sse2/avx2", Cmp(IntCC::Sgt, '2')),
    Row("@cmpgt_epi32", "vvv", "sse2/avx2", Cmp(IntCC::Sgt, '4')),
    Row("@cmpgt_epi64", "vvv", "sse4.2/avx2", Cmp(IntCC::Sgt, '8')),
    Row("_mm_cmplt_epi8", "xxx", "sse2", Cmp(IntCC::Slt, '1')),
    Row("_mm_cmplt_epi16", "xxx", "sse2", Cmp(IntCC::Slt, '2')),
    Row("_mm_cmplt_epi32", "xxx", "sse2", Cmp(IntCC::Slt, '4')),
    Row("@slli_epi16", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Ishl, '2', a))),
    Row("@slli_epi32", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Ishl, '4', a))),
    Row("@slli_epi64", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Ishl, '8', a))),
    Row("@srli_epi16", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Ushr, '2', a))),
    Row("@srli_epi32", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Ushr, '4', a))),
    Row("@srli_epi64", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Ushr, '8', a))),
    Row("@srai_epi16", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Sshr, '2', a))),
    Row("@srai_epi32", "vvi", "sse2/avx2", Do(|c, a| c.shift(B::Sshr, '4', a))),
    Row("@sll_epi16", "vvx", "sse2/avx2", Llvm("sse2.psll.w/avx2.psll.w", "222")),
    Row("@sll_epi32", "vvx", "sse2/avx2", Llvm("sse2.psll.d/avx2.psll.d", "444")),
    Row("@sll_epi64", "vvx", "sse2/avx2", Llvm("sse2.psll.q/avx2.psll.q", "888")),
    Row("@srl_epi16", "vvx", "sse2/avx2", Llvm("sse2.psrl.w/avx2.psrl.w", "222")),
    Row("@srl_epi32", "vvx", "sse2/avx2", Llvm("sse2.psrl.d/avx2.psrl.d", "444")),
    Row("@srl_epi64", "vvx", "sse2/avx2", Llvm("sse2.psrl.q/avx2.psrl.q", "888")),
    Row("@sra_epi16", "vvx", "sse2/avx2", Llvm("sse2.psra.w/avx2.psra.w", "222")),
    Row("@sra_epi32", "vvx", "sse2/avx2", Llvm("sse2.psra.d/avx2.psra.d", "444")),
    Row("@sllv_epi32", "vvv", "avx2/avx2", Llvm("avx2.psllv.d/avx2.psllv.d.256", "444")),
    Row("@sllv_epi64", "vvv", "avx2/avx2", Llvm("avx2.psllv.q/avx2.psllv.q.256", "888")),
    Row("@srlv_epi32", "vvv", "avx2/avx2", Llvm("avx2.psrlv.d/avx2.psrlv.d.256", "444")),
    Row("@srlv_epi64", "vvv", "avx2/avx2", Llvm("avx2.psrlv.q/avx2.psrlv.q.256", "888")),
    Row("@srav_epi32", "vvv", "avx2/avx2", Llvm("avx2.psrav.d/avx2.psrav.d.256", "444")),
    Row("@slli_si@", "vv#", "sse2/avx2", Two(&Do(|c, a| c.bytes(a[0], c.imm[0] & 0xff)), &Raw("vpslldq_256"))),
    Row("@srli_si@", "vv#", "sse2/avx2", Two(&Do(|c, a| c.bytes(a[0], -(c.imm[0] & 0xff))), &Raw("vpsrldq_256"))),
    Row("_mm_bslli_si128", "xx#", "sse2", Do(|c, a| c.bytes(a[0], c.imm[0] & 0xff))),
    Row("_mm_bsrli_si128", "xx#", "sse2", Do(|c, a| c.bytes(a[0], -(c.imm[0] & 0xff)))),
    Row("_mm256_bslli_epi128", "XX#", "avx2", Raw("vpslldq_256")),
    Row("_mm256_bsrli_epi128", "XX#", "avx2", Raw("vpsrldq_256")),
];

#[rustfmt::skip]
const LANES: &[Row] = &[
    Row("@unpacklo_epi8", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23])), &Raw("vpunpcklbw_256"))),
    Row("@unpackhi_epi8", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31])), &Raw("vpunpckhbw_256"))),
    Row("@unpacklo_epi16", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [0, 8, 1, 9, 2, 10, 3, 11])), &Raw("vpunpcklwd_256"))),
    Row("@unpackhi_epi16", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [4, 12, 5, 13, 6, 14, 7, 15])), &Raw("vpunpckhwd_256"))),
    Row("@unpacklo_epi32", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [0, 4, 1, 5])), &Raw("vpunpckldq_256"))),
    Row("@unpackhi_epi32", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [2, 6, 3, 7])), &Raw("vpunpckhdq_256"))),
    Row("@unpacklo_epi64", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [0, 2])), &Raw("vpunpcklqdq_256"))),
    Row("@unpackhi_epi64", "vvv", "sse2/avx2", Two(&Do(|c, a| c.pick(a[0], a[1], [1, 3])), &Raw("vpunpckhqdq_256"))),
    Row("@packs_epi16", "vvv", "sse2/avx2", Llvm("sse2.packsswb.128/avx2.packsswb", "122")),
    Row("@packs_epi32", "vvv", "sse2/avx2", Llvm("sse2.packssdw.128/avx2.packssdw", "244")),
    Row("@packus_epi16", "vvv", "sse2/avx2", Llvm("sse2.packuswb.128/avx2.packuswb", "122")),
    Row("@packus_epi32", "vvv", "sse4.1/avx2", Llvm("sse41.packusdw/avx2.packusdw", "244")),
    Row("@shuffle_epi8", "vvv", "ssse3/avx2", Llvm("ssse3.pshuf.b.128/avx2.pshuf.b", "111")),
    Row("@shuffle_epi32", "vv#", "sse2/avx2", Two(&Do(|c, a| { let i = [0, 1, 2, 3].map(|i| c.field(i)); c.pick(a[0], a[0], i) }), &Raw("vpshufd_256"))),
    Row("@shufflelo_epi16", "vv#", "sse2/avx2", Two(&Do(|c, a| {
        let [i, j, k, l] = [0, 1, 2, 3].map(|i| c.field(i));
        c.pick(a[0], a[0], [i, j, k, l, 4, 5, 6, 7])
    }), &Raw("vpshuflw_256"))),
    Row("@shufflehi_epi16", "vv#", "sse2/avx2", Two(&Do(|c, a| {
        let [i, j, k, l] = [0, 1, 2, 3].map(|i| 4 + c.field(i));
        c.pick(a[0], a[0], [0, 1, 2, 3, i, j, k, l])
    }), &Raw("vpshufhw_256"))),
    Row("@alignr_epi8", "vvv#", "ssse3/avx2", Two(&Do(|c, a| {
        let n = c.imm[0] & 0xff;
        if n >= 16 {
            return c.bytes(a[0], 16 - n);
        }
        c.pick(a[1], a[0], std::array::from_fn::<i64, 16, _>(|i| i as i64 + n))
    }), &Raw("vpalignr_256"))),
    Row("@blend_epi16", "vvv#", "sse4.1/avx2", Two(&Do(|c, a| c.blend::<8>(a)), &Raw("vpblendw_256"))),
    Row("@blend_epi32", "vvv#", "avx2/avx2", Two(&Do(|c, a| c.blend::<4>(a)), &Raw("vpblendd_256"))),
    Row("@blendv_epi8", "vvvv", "sse4.1/avx2", Llvm("sse41.pblendvb/avx2.pblendvb", "1111")),
    Row("@movemask_epi8", "iv", "sse2/avx2", Llvm("sse2.pmovmskb.128/avx2.pmovmskb", "-1")),
    Row("_mm_move_epi64", "xx", "sse2", Do(|c, a| { let zero = c.zero(); c.pick(a[0], zero, [0, 2]) })),
    Row("@testz_si@", "ivv", "sse4.1/avx", Llvm("sse41.ptestz/avx.ptestz.256", "-88")),
    Row("@testc_si@", "ivv", "sse4.1/avx", Llvm("sse41.ptestc/avx.ptestc.256", "-88")),
    Row("@testnzc_si@", "ivv", "sse4.1/avx", Llvm("sse41.ptestnzc/avx.ptestnzc.256", "-88")),
    Row("_mm_test_all_zeros", "ixx", "sse4.1", Llvm("sse41.ptestz", "-88")),
    Row("_mm_test_mix_ones_zeros", "ixx", "sse4.1", Llvm("sse41.ptestnzc", "-88")),
    Row("_mm_test_all_ones", "ix", "sse4.1", Do(|c, a| { let ones = c.each('8', -1); Ops::Test(TestFlag::Carry).emit(c.b, &[a[0], ones], false) })),
    Row("@setzero_si@", "v", "sse2/avx", Do(|c, _| c.zero())),
    Row("@undefined_si@", "v", "sse2/avx", Do(|c, _| c.zero())),
    Row("@set1_epi8", "vb", "sse2/avx", Do(|c, a| c.all('1', a[0]))),
    Row("@set1_epi16", "vh", "sse2/avx", Do(|c, a| c.all('2', a[0]))),
    Row("@set1_epi32", "vi", "sse2/avx", Do(|c, a| c.all('4', a[0]))),
    Row("@set1_epi64x", "vl", "sse2/avx", Do(|c, a| c.all('8', a[0]))),
    Row("@set_epi8", "v.b", "sse2/avx", Do(|c, a| c.reversed('1', a))),
    Row("@set_epi16", "v.h", "sse2/avx", Do(|c, a| c.reversed('2', a))),
    Row("@set_epi32", "v.i", "sse2/avx", Do(|c, a| c.reversed('4', a))),
    Row("@set_epi64x", "v.l", "sse2/avx", Do(|c, a| c.reversed('8', a))),
    Row("@setr_epi8", "v.b", "sse2/avx", Do(|c, a| c.lanes('1', a))),
    Row("@setr_epi16", "v.h", "sse2/avx", Do(|c, a| c.lanes('2', a))),
    Row("@setr_epi32", "v.i", "sse2/avx", Do(|c, a| c.lanes('4', a))),
    Row("_mm256_setr_epi64x", "X.l", "avx", Do(|c, a| c.lanes('8', a))),
    Row("@extract_epi8", "iv#", "sse4.1/avx", Do(|c, a| { let x = c.get('1', a[0], c.imm[0]); c.int(x) })),
    Row("@extract_epi16", "iv#", "sse2/avx", Do(|c, a| { let x = c.get('2', a[0], c.imm[0]); c.int(x) })),
    Row("@extract_epi32", "iv#", "sse4.1/avx", Do(|c, a| c.get('4', a[0], c.imm[0]))),
    Row("@extract_epi64", "lv#", "sse4.1/avx", Do(|c, a| c.get('8', a[0], c.imm[0]))),
    Row("@insert_epi8", "vvi#", "sse4.1/avx", Do(|c, a| { let x = c.unary(U::Trunc, Type::I8, a[1]); c.set('1', a[0], c.imm[0], x) })),
    Row("@insert_epi16", "vvi#", "sse2/avx", Do(|c, a| { let x = c.unary(U::Trunc, Type::I16, a[1]); c.set('2', a[0], c.imm[0], x) })),
    Row("@insert_epi32", "vvi#", "sse4.1/avx", Do(|c, a| c.set('4', a[0], c.imm[0], a[1]))),
    Row("@insert_epi64", "vvl#", "sse4.1/avx", Do(|c, a| c.set('8', a[0], c.imm[0], a[1]))),
    Row("@broadcastb_epi8", "vx", "avx2/avx2", Two(&Do(|c, a| { let x = c.get('1', a[0], 0); c.all('1', x) }), &Raw("vpbroadcastb_256"))),
    Row("@broadcastw_epi16", "vx", "avx2/avx2", Two(&Do(|c, a| { let x = c.get('2', a[0], 0); c.all('2', x) }), &Raw("vpbroadcastw_256"))),
    Row("@broadcastd_epi32", "vx", "avx2/avx2", Two(&Do(|c, a| { let x = c.get('4', a[0], 0); c.all('4', x) }), &Raw("vpbroadcastd_256"))),
    Row("@broadcastq_epi64", "vx", "avx2/avx2", Two(&Do(|c, a| { let x = c.get('8', a[0], 0); c.all('8', x) }), &Raw("vpbroadcastq_256"))),
    Row("@broadcastss_ps", "sy", "avx2/avx2", Do(|c, a| { let x = c.get('f', a[0], 0); c.all('f', x) })),
    Row("_mm_broadcastsd_pd", "zz", "avx2", Do(|c, a| { let x = c.get('g', a[0], 0); c.all('g', x) })),
    Row("_mm256_broadcastsd_pd", "Zz", "avx2", Do(|c, a| { let x = c.get('g', a[0], 0); c.all('g', x) })),
];

// Between the halves of 32 bytes.
#[rustfmt::skip]
const WIDE: &[Row] = &[
    Row("_mm_broadcastsi128_si256", "Xx", "avx2", Do(|c, a| c.b.vconcat(a[0], a[0]))),
    Row("_mm256_broadcastsi128_si256", "Xx", "avx2", Do(|c, a| c.b.vconcat(a[0], a[0]))),
    Row("_mm256_permute4x64_epi64", "XX#", "avx2", Raw("vpermq_256")),
    Row("_mm256_permute4x64_pd", "ZZ#", "avx2", Raw("vpermq_256")),
    Row("_mm256_permutevar8x32_epi32", "XXX", "avx2", Llvm("avx2.permd", "444")),
    Row("_mm256_permutevar8x32_ps", "YYX", "avx2", Llvm("avx2.permps", "ff4")),
    Row("_mm256_permute2x128_si256", "XXX#", "avx2", Raw("vperm2i128_256")),
    Row("_mm256_permute2f128_si256", "XXX#", "avx", Raw("perm2f128_256")),
    Row("_mm256_permute2f128_ps", "YYY#", "avx", Raw("perm2f128_256")),
    Row("_mm256_permute2f128_pd", "ZZZ#", "avx", Raw("perm2f128_256")),
    Row("_mm256_inserti128_si256", "XXx#", "avx2", Do(|c, a| c.insert_half(a))),
    Row("_mm256_insertf128_si256", "XXx#", "avx", Do(|c, a| c.insert_half(a))),
    Row("_mm256_insertf128_ps", "YYy#", "avx", Do(|c, a| c.insert_half(a))),
    Row("_mm256_insertf128_pd", "ZZz#", "avx", Do(|c, a| c.insert_half(a))),
    Row("_mm256_extracti128_si256", "xX#", "avx2", Do(|c, a| c.b.vhalf(c.imm[0] & 1 != 0, a[0]))),
    Row("_mm256_extractf128_si256", "xX#", "avx", Do(|c, a| c.b.vhalf(c.imm[0] & 1 != 0, a[0]))),
    Row("_mm256_extractf128_ps", "yY#", "avx", Do(|c, a| c.b.vhalf(c.imm[0] & 1 != 0, a[0]))),
    Row("_mm256_extractf128_pd", "zZ#", "avx", Do(|c, a| c.b.vhalf(c.imm[0] & 1 != 0, a[0]))),
    Row("_mm256_castsi128_si256", "Xx", "avx", Do(|c, a| { let zero = c.b.vconst(0); c.b.vconcat(a[0], zero) })),
    Row("_mm256_castps128_ps256", "Yy", "avx", Do(|c, a| { let zero = c.b.vconst(0); c.b.vconcat(a[0], zero) })),
    Row("_mm256_castpd128_pd256", "Zz", "avx", Do(|c, a| { let zero = c.b.vconst(0); c.b.vconcat(a[0], zero) })),
    Row("_mm256_zextsi128_si256", "Xx", "avx", Do(|c, a| { let zero = c.b.vconst(0); c.b.vconcat(a[0], zero) })),
    Row("_mm256_zextps128_ps256", "Yy", "avx", Do(|c, a| { let zero = c.b.vconst(0); c.b.vconcat(a[0], zero) })),
    Row("_mm256_zextpd128_pd256", "Zz", "avx", Do(|c, a| { let zero = c.b.vconst(0); c.b.vconcat(a[0], zero) })),
    Row("_mm256_castsi256_si128", "xX", "avx", Do(|c, a| c.b.vhalf(false, a[0]))),
    Row("_mm256_castps256_ps128", "yY", "avx", Do(|c, a| c.b.vhalf(false, a[0]))),
    Row("_mm256_castpd256_pd128", "zZ", "avx", Do(|c, a| c.b.vhalf(false, a[0]))),
    Row("_mm256_set_m128i", "Xxx", "avx", Do(|c, a| c.b.vconcat(a[1], a[0]))),
    Row("_mm256_set_m128", "Yyy", "avx", Do(|c, a| c.b.vconcat(a[1], a[0]))),
    Row("_mm256_set_m128d", "Zzz", "avx", Do(|c, a| c.b.vconcat(a[1], a[0]))),
    Row("_mm256_setr_m128i", "Xxx", "avx", Do(|c, a| c.b.vconcat(a[0], a[1]))),
    Row("_mm256_setr_m128", "Yyy", "avx", Do(|c, a| c.b.vconcat(a[0], a[1]))),
    Row("_mm256_setr_m128d", "Zzz", "avx", Do(|c, a| c.b.vconcat(a[0], a[1]))),
    Row("_mm256_zeroupper", "0", "avx", Do(|_, _| Value::INVALID)),
    Row("_mm256_zeroall", "0", "avx", Do(|_, _| Value::INVALID)),
];

#[rustfmt::skip]
const FLOATS: &[Row] = &[
    Row("@min_ps", "sss", "sse/avx", Llvm("sse.min.ps/avx.min.ps.256", "fff")),
    Row("@max_ps", "sss", "sse/avx", Llvm("sse.max.ps/avx.max.ps.256", "fff")),
    Row("@min_pd", "ddd", "sse2/avx", Llvm("sse2.min.pd/avx.min.pd.256", "ggg")),
    Row("@max_pd", "ddd", "sse2/avx", Llvm("sse2.max.pd/avx.max.pd.256", "ggg")),
    Row("_mm_min_ss", "yyy", "sse", Llvm("sse.min.ss", "fff")),
    Row("_mm_max_ss", "yyy", "sse", Llvm("sse.max.ss", "fff")),
    Row("_mm_min_sd", "zzz", "sse2", Llvm("sse2.min.sd", "ggg")),
    Row("_mm_max_sd", "zzz", "sse2", Llvm("sse2.max.sd", "ggg")),
    Row("@sqrt_ps", "ss", "sse/avx", Un(U::Sqrt, 'f')),
    Row("@sqrt_pd", "dd", "sse2/avx", Un(U::Sqrt, 'g')),
    Row("_mm_sqrt_ss", "yy", "sse", Do(|c, a| { let x = c.get('f', a[0], 0); let x = c.unary(U::Sqrt, Type::F32, x); c.set('f', a[0], 0, x) })),
    Row("_mm_sqrt_sd", "zzz", "sse2", Do(|c, a| { let x = c.get('g', a[1], 0); let x = c.unary(U::Sqrt, Type::F64, x); c.set('g', a[0], 0, x) })),
    Row("@rcp_ps", "ss", "sse/avx", Llvm("sse.rcp.ps/avx.rcp.ps.256", "ff")),
    Row("@rsqrt_ps", "ss", "sse/avx", Llvm("sse.rsqrt.ps/avx.rsqrt.ps.256", "ff")),
    Row("_mm_rcp_ss", "yy", "sse", Llvm("sse.rcp.ss", "ff")),
    Row("_mm_rsqrt_ss", "yy", "sse", Llvm("sse.rsqrt.ss", "ff")),
    Row("@and_ps", "sss", "sse/avx", Bin(B::Band, '4')),
    Row("@and_pd", "ddd", "sse2/avx", Bin(B::Band, '8')),
    Row("@or_ps", "sss", "sse/avx", Bin(B::Bor, '4')),
    Row("@or_pd", "ddd", "sse2/avx", Bin(B::Bor, '8')),
    Row("@xor_ps", "sss", "sse/avx", Bin(B::Bxor, '4')),
    Row("@xor_pd", "ddd", "sse2/avx", Bin(B::Bxor, '8')),
    Row("@andnot_ps", "sss", "sse/avx", Do(|c, a| { let n = c.negate(a[0]); c.b.vbinary(B::Band, shape('8', c.wide), n, a[1]) })),
    Row("@andnot_pd", "ddd", "sse2/avx", Do(|c, a| { let n = c.negate(a[0]); c.b.vbinary(B::Band, shape('8', c.wide), n, a[1]) })),
    Row("@cmp_ps", "sss#", "avx/avx", Llvm("sse.cmp.ps/avx.cmp.ps.256", "fff-")),
    Row("@cmp_pd", "ddd#", "avx/avx", Llvm("sse2.cmp.pd/avx.cmp.pd.256", "ggg-")),
    Row("_mm_cmp_ss", "yyy#", "avx", Llvm("sse.cmp.ss", "fff-")),
    Row("_mm_cmp_sd", "zzz#", "avx", Llvm("sse2.cmp.sd", "ggg-")),
    Row("@shuffle_ps", "sss#", "sse/avx", Two(&Do(|c, a| { let [i, j, k, l] = [0, 1, 2, 3].map(|i| c.field(i)); c.pick(a[0], a[1], [i, j, 4 + k, 4 + l]) }), &Raw("shufps_256"))),
    Row("@shuffle_pd", "ddd#", "sse2/avx", Two(&Do(|c, a| c.pick(a[0], a[1], [c.imm[0] & 1, 2 + (c.imm[0] >> 1 & 1)])), &Raw("shufpd_256"))),
    Row("@unpacklo_ps", "sss", "sse/avx", Two(&Do(|c, a| c.pick(a[0], a[1], [0, 4, 1, 5])), &Raw("unpcklps_256"))),
    Row("@unpackhi_ps", "sss", "sse/avx", Two(&Do(|c, a| c.pick(a[0], a[1], [2, 6, 3, 7])), &Raw("unpckhps_256"))),
    Row("@unpacklo_pd", "ddd", "sse2/avx", Two(&Do(|c, a| c.pick(a[0], a[1], [0, 2])), &Raw("unpcklpd_256"))),
    Row("@unpackhi_pd", "ddd", "sse2/avx", Two(&Do(|c, a| c.pick(a[0], a[1], [1, 3])), &Raw("unpckhpd_256"))),
    Row("_mm_movehl_ps", "yyy", "sse", Do(|c, a| c.pick(a[0], a[1], [6, 7, 2, 3]))),
    Row("_mm_movelh_ps", "yyy", "sse", Do(|c, a| c.pick(a[0], a[1], [0, 1, 4, 5]))),
    Row("_mm_move_ss", "yyy", "sse", Do(|c, a| c.pick(a[0], a[1], [4, 1, 2, 3]))),
    Row("_mm_move_sd", "zzz", "sse2", Do(|c, a| c.pick(a[0], a[1], [2, 1]))),
    Row("@movehdup_ps", "ss", "sse3/avx", Two(&Do(|c, a| c.pick(a[0], a[0], [1, 1, 3, 3])), &Raw("movshdup_256"))),
    Row("@moveldup_ps", "ss", "sse3/avx", Two(&Do(|c, a| c.pick(a[0], a[0], [0, 0, 2, 2])), &Raw("movsldup_256"))),
    Row("@movedup_pd", "dd", "sse3/avx", Two(&Do(|c, a| c.pick(a[0], a[0], [0, 0])), &Raw("movddup_256"))),
    Row("@hadd_ps", "sss", "sse3/avx", Llvm("sse3.hadd.ps/avx.hadd.ps.256", "fff")),
    Row("@hadd_pd", "ddd", "sse3/avx", Llvm("sse3.hadd.pd/avx.hadd.pd.256", "ggg")),
    Row("@hsub_ps", "sss", "sse3/avx", Llvm("sse3.hsub.ps/avx.hsub.ps.256", "fff")),
    Row("@hsub_pd", "ddd", "sse3/avx", Llvm("sse3.hsub.pd/avx.hsub.pd.256", "ggg")),
    Row("@addsub_ps", "sss", "sse3/avx", Llvm("sse3.addsub.ps/avx.addsub.ps.256", "fff")),
    Row("@addsub_pd", "ddd", "sse3/avx", Llvm("sse3.addsub.pd/avx.addsub.pd.256", "ggg")),
    Row("@round_ps", "ss#", "sse4.1/avx", Llvm("sse41.round.ps/avx.round.ps.256", "ff-")),
    Row("@round_pd", "dd#", "sse4.1/avx", Llvm("sse41.round.pd/avx.round.pd.256", "gg-")),
    Row("_mm_round_ss", "yyy#", "sse4.1", Llvm("sse41.round.ss", "fff-")),
    Row("_mm_round_sd", "zzz#", "sse4.1", Llvm("sse41.round.sd", "ggg-")),
    Row("@floor_ps", "ss", "sse4.1/avx", Un(U::Floor, 'f')),
    Row("@floor_pd", "dd", "sse4.1/avx", Un(U::Floor, 'g')),
    Row("@ceil_ps", "ss", "sse4.1/avx", Un(U::Ceil, 'f')),
    Row("@ceil_pd", "dd", "sse4.1/avx", Un(U::Ceil, 'g')),
    Row("_mm_floor_ss", "yyy", "sse4.1", Do(|c, a| { let x = c.get('f', a[1], 0); let x = c.unary(U::Floor, Type::F32, x); c.set('f', a[0], 0, x) })),
    Row("_mm_floor_sd", "zzz", "sse4.1", Do(|c, a| { let x = c.get('g', a[1], 0); let x = c.unary(U::Floor, Type::F64, x); c.set('g', a[0], 0, x) })),
    Row("_mm_ceil_ss", "yyy", "sse4.1", Do(|c, a| { let x = c.get('f', a[1], 0); let x = c.unary(U::Ceil, Type::F32, x); c.set('f', a[0], 0, x) })),
    Row("_mm_ceil_sd", "zzz", "sse4.1", Do(|c, a| { let x = c.get('g', a[1], 0); let x = c.unary(U::Ceil, Type::F64, x); c.set('g', a[0], 0, x) })),
    Row("@blend_ps", "sss#", "sse4.1/avx", Two(&Do(|c, a| c.blend::<4>(a)), &Raw("blendps_256"))),
    Row("@blend_pd", "ddd#", "sse4.1/avx", Two(&Do(|c, a| c.blend::<2>(a)), &Raw("blendpd_256"))),
    Row("@blendv_ps", "ssss", "sse4.1/avx", Llvm("sse41.blendvps/avx.blendv.ps.256", "ffff")),
    Row("@blendv_pd", "dddd", "sse4.1/avx", Llvm("sse41.blendvpd/avx.blendv.pd.256", "gggg")),
    Row("@dp_ps", "sss#", "sse4.1/avx", Llvm("sse41.dpps/avx.dp.ps.256", "fff-")),
    Row("_mm_dp_pd", "zzz#", "sse4.1", Llvm("sse41.dppd", "ggg-")),
    Row("_mm_insert_ps", "yyy#", "sse4.1", Llvm("sse41.insertps", "fff-")),
    Row("_mm_extract_ps", "iy#", "sse4.1", Do(|c, a| c.get('4', a[0], c.imm[0]))),
    Row("@movemask_ps", "is", "sse/avx", Llvm("sse.movmsk.ps/avx.movmsk.ps.256", "-f")),
    Row("@movemask_pd", "id", "sse2/avx", Llvm("sse2.movmsk.pd/avx.movmsk.pd.256", "-g")),
    Row("@testz_ps", "iss", "avx/avx", Llvm("avx.vtestz.ps/avx.vtestz.ps.256", "-ff")),
    Row("@testc_ps", "iss", "avx/avx", Llvm("avx.vtestc.ps/avx.vtestc.ps.256", "-ff")),
    Row("@testnzc_ps", "iss", "avx/avx", Llvm("avx.vtestnzc.ps/avx.vtestnzc.ps.256", "-ff")),
    Row("@testz_pd", "idd", "avx/avx", Llvm("avx.vtestz.pd/avx.vtestz.pd.256", "-gg")),
    Row("@testc_pd", "idd", "avx/avx", Llvm("avx.vtestc.pd/avx.vtestc.pd.256", "-gg")),
    Row("@testnzc_pd", "idd", "avx/avx", Llvm("avx.vtestnzc.pd/avx.vtestnzc.pd.256", "-gg")),
    Row("@permute_ps", "ss#", "avx/avx", Two(&Raw("permilps_128"), &Raw("permilps_256"))),
    Row("@permute_pd", "dd#", "avx/avx", Two(&Raw("permilpd_128"), &Raw("permilpd_256"))),
    Row("@permutevar_ps", "ssv", "avx/avx", Llvm("avx.vpermilvar.ps/avx.vpermilvar.ps.256", "ff4")),
    Row("@permutevar_pd", "ddv", "avx/avx", Llvm("avx.vpermilvar.pd/avx.vpermilvar.pd.256", "gg8")),
    Row("@setzero_ps", "s", "sse/avx", Do(|c, _| c.zero())),
    Row("@setzero_pd", "d", "sse2/avx", Do(|c, _| c.zero())),
    Row("@undefined_ps", "s", "sse/avx", Do(|c, _| c.zero())),
    Row("@undefined_pd", "d", "sse2/avx", Do(|c, _| c.zero())),
    Row("@set1_ps", "sf", "sse/avx", Do(|c, a| c.all('f', a[0]))),
    Row("@set1_pd", "dg", "sse2/avx", Do(|c, a| c.all('g', a[0]))),
    Row("_mm_set_ps1", "yf", "sse", Do(|c, a| c.all('f', a[0]))),
    Row("_mm_set_pd1", "zg", "sse2", Do(|c, a| c.all('g', a[0]))),
    Row("@set_ps", "s.f", "sse/avx", Do(|c, a| c.reversed('f', a))),
    Row("@set_pd", "d.g", "sse2/avx", Do(|c, a| c.reversed('g', a))),
    Row("@setr_ps", "s.f", "sse/avx", Do(|c, a| c.lanes('f', a))),
    Row("@setr_pd", "d.g", "sse2/avx", Do(|c, a| c.lanes('g', a))),
    Row("_mm_set_ss", "yf", "sse", Do(|c, a| c.alone('f', a[0]))),
    Row("_mm_set_sd", "zg", "sse2", Do(|c, a| c.alone('g', a[0]))),
];

#[rustfmt::skip]
const CONVERSIONS: &[Row] = &[
    Row("_mm_castps_pd", "zy", "sse2", Do(|_, a| a[0])),
    Row("_mm_castps_si128", "xy", "sse2", Do(|_, a| a[0])),
    Row("_mm_castpd_ps", "yz", "sse2", Do(|_, a| a[0])),
    Row("_mm_castpd_si128", "xz", "sse2", Do(|_, a| a[0])),
    Row("_mm_castsi128_ps", "yx", "sse2", Do(|_, a| a[0])),
    Row("_mm_castsi128_pd", "zx", "sse2", Do(|_, a| a[0])),
    Row("_mm256_castps_pd", "ZY", "avx", Do(|_, a| a[0])),
    Row("_mm256_castps_si256", "XY", "avx", Do(|_, a| a[0])),
    Row("_mm256_castpd_ps", "YZ", "avx", Do(|_, a| a[0])),
    Row("_mm256_castpd_si256", "XZ", "avx", Do(|_, a| a[0])),
    Row("_mm256_castsi256_ps", "YX", "avx", Do(|_, a| a[0])),
    Row("_mm256_castsi256_pd", "ZX", "avx", Do(|_, a| a[0])),
    Row("_mm_cvtsi32_si128", "xi", "sse2", Do(|c, a| c.alone('4', a[0]))),
    Row("_mm_cvtsi64_si128", "xl", "sse2", Do(|c, a| c.alone('8', a[0]))),
    Row("_mm_cvtsi64x_si128", "xl", "sse2", Do(|c, a| c.alone('8', a[0]))),
    Row("_mm_cvtsi128_si32", "ix", "sse2", Do(|c, a| c.get('4', a[0], 0))),
    Row("_mm_cvtsi128_si64", "lx", "sse2", Do(|c, a| c.get('8', a[0], 0))),
    Row("_mm_cvtsi128_si64x", "lx", "sse2", Do(|c, a| c.get('8', a[0], 0))),
    Row("_mm256_cvtsi256_si32", "iX", "avx", Do(|c, a| c.get('4', a[0], 0))),
    Row("@cvtss_f32", "fs", "sse/avx", Do(|c, a| c.get('f', a[0], 0))),
    Row("@cvtsd_f64", "gd", "sse2/avx", Do(|c, a| c.get('g', a[0], 0))),
    Row("@cvtepi32_ps", "sv", "sse2/avx", Two(&Un(U::SToF, 'f'), &Raw("cvtdq2ps_256"))),
    Row("@cvtepi32_pd", "dx", "sse2/avx", Two(&Do(|c, a| {
        let lanes = [0, 1].map(|i| { let x = c.get('4', a[0], i); c.unary(U::SToF, Type::F64, x) });
        c.lanes('g', &lanes)
    }), &Raw("cvtdq2pd_256"))),
    Row("@cvtps_pd", "dy", "sse2/avx", Two(&Do(|c, a| {
        let lanes = [0, 1].map(|i| { let x = c.get('f', a[0], i); c.unary(U::FPromote, Type::F64, x) });
        c.lanes('g', &lanes)
    }), &Raw("cvtps2pd_256"))),
    Row("@cvtps_epi32", "vs", "sse2/avx", Llvm("sse2.cvtps2dq/avx.cvt.ps2dq.256", "4f")),
    Row("@cvttps_epi32", "vs", "sse2/avx", Llvm("sse2.cvttps2dq/avx.cvtt.ps2dq.256", "4f")),
    Row("@cvtpd_epi32", "xd", "sse2/avx", Llvm("sse2.cvtpd2dq/avx.cvt.pd2dq.256", "4g")),
    Row("@cvttpd_epi32", "xd", "sse2/avx", Llvm("sse2.cvttpd2dq/avx.cvtt.pd2dq.256", "4g")),
    Row("@cvtpd_ps", "yd", "sse2/avx", Llvm("sse2.cvtpd2ps/avx.cvt.pd2.ps.256", "fg")),
    Row("_mm_cvtsi32_ss", "yyi", "sse", Do(|c, a| { let x = c.unary(U::SToF, Type::F32, a[1]); c.set('f', a[0], 0, x) })),
    Row("_mm_cvt_si2ss", "yyi", "sse", Do(|c, a| { let x = c.unary(U::SToF, Type::F32, a[1]); c.set('f', a[0], 0, x) })),
    Row("_mm_cvtsi64_ss", "yyl", "sse", Do(|c, a| { let x = c.unary(U::SToF, Type::F32, a[1]); c.set('f', a[0], 0, x) })),
    Row("_mm_cvtsi64x_ss", "yyl", "sse", Do(|c, a| { let x = c.unary(U::SToF, Type::F32, a[1]); c.set('f', a[0], 0, x) })),
    Row("_mm_cvtsi32_sd", "zzi", "sse2", Do(|c, a| { let x = c.unary(U::SToF, Type::F64, a[1]); c.set('g', a[0], 0, x) })),
    Row("_mm_cvtsi64_sd", "zzl", "sse2", Do(|c, a| { let x = c.unary(U::SToF, Type::F64, a[1]); c.set('g', a[0], 0, x) })),
    Row("_mm_cvtsi64x_sd", "zzl", "sse2", Do(|c, a| { let x = c.unary(U::SToF, Type::F64, a[1]); c.set('g', a[0], 0, x) })),
    Row("_mm_cvtss_sd", "zzy", "sse2", Do(|c, a| { let x = c.get('f', a[1], 0); let x = c.unary(U::FPromote, Type::F64, x); c.set('g', a[0], 0, x) })),
    Row("_mm_cvtsd_ss", "yyz", "sse2", Do(|c, a| { let x = c.get('g', a[1], 0); let x = c.unary(U::FDemote, Type::F32, x); c.set('f', a[0], 0, x) })),
    Row("_mm_cvtss_si32", "iy", "sse", Llvm("sse.cvtss2si", "-f")),
    Row("_mm_cvt_ss2si", "iy", "sse", Llvm("sse.cvtss2si", "-f")),
    Row("_mm_cvttss_si32", "iy", "sse", Llvm("sse.cvttss2si", "-f")),
    Row("_mm_cvtt_ss2si", "iy", "sse", Llvm("sse.cvttss2si", "-f")),
    Row("_mm_cvtss_si64", "ly", "sse", Llvm("sse.cvtss2si64", "-f")),
    Row("_mm_cvtss_si64x", "ly", "sse", Llvm("sse.cvtss2si64", "-f")),
    Row("_mm_cvttss_si64", "ly", "sse", Llvm("sse.cvttss2si64", "-f")),
    Row("_mm_cvttss_si64x", "ly", "sse", Llvm("sse.cvttss2si64", "-f")),
    Row("_mm_cvtsd_si32", "iz", "sse2", Llvm("sse2.cvtsd2si", "-g")),
    Row("_mm_cvttsd_si32", "iz", "sse2", Llvm("sse2.cvttsd2si", "-g")),
    Row("_mm_cvtsd_si64", "lz", "sse2", Llvm("sse2.cvtsd2si64", "-g")),
    Row("_mm_cvtsd_si64x", "lz", "sse2", Llvm("sse2.cvtsd2si64", "-g")),
    Row("_mm_cvttsd_si64", "lz", "sse2", Llvm("sse2.cvttsd2si64", "-g")),
    Row("_mm_cvttsd_si64x", "lz", "sse2", Llvm("sse2.cvttsd2si64", "-g")),
    Row("@cvtph_ps", "sx", "f16c/f16c", Two(&Raw("vcvtph2ps_128"), &Raw("vcvtph2ps_256"))),
    Row("@cvtps_ph", "xs#", "f16c/f16c", Two(&Raw("vcvtps2ph_128"), &Raw("vcvtps2ph_256"))),
    Row("_cvtsh_ss", "fH", "f16c", With("vcvtph2ps_128", "yx", |c, a| { let v = c.alone('2', a[0]); let v = c.call(&[v], Type::V128); c.get('f', v, 0) })),
    Row("_cvtss_sh", "Hf#", "f16c", With("vcvtps2ph_128", "xy#", |c, a| { let v = c.alone('f', a[0]); let v = c.call(&[v], Type::V128); c.get('2', v, 0) })),
];

#[rustfmt::skip]
const MEMORY: &[Row] = &[
    Row("@load_si@", "v&v", "sse2/avx", Do(|c, a| c.load(a[0], true))),
    Row("@loadu_si@", "v&v", "sse2/avx", Do(|c, a| c.load(a[0], false))),
    Row("@lddqu_si@", "v&v", "sse3/avx", Do(|c, a| c.load(a[0], false))),
    Row("@stream_load_si@", "v&v", "sse4.1/avx2", Do(|c, a| c.load(a[0], true))),
    Row("@load_ps", "s&f", "sse/avx", Do(|c, a| c.load(a[0], true))),
    Row("@loadu_ps", "s&f", "sse/avx", Do(|c, a| c.load(a[0], false))),
    Row("@load_pd", "d&g", "sse2/avx", Do(|c, a| c.load(a[0], true))),
    Row("@loadu_pd", "d&g", "sse2/avx", Do(|c, a| c.load(a[0], false))),
    Row("@store_si@", "0*vv", "sse2/avx", Do(|c, a| c.store(a[0], a[1], true))),
    Row("@storeu_si@", "0*vv", "sse2/avx", Do(|c, a| c.store(a[0], a[1], false))),
    Row("@store_ps", "0*fs", "sse/avx", Do(|c, a| c.store(a[0], a[1], true))),
    Row("@storeu_ps", "0*fs", "sse/avx", Do(|c, a| c.store(a[0], a[1], false))),
    Row("@store_pd", "0*gd", "sse2/avx", Do(|c, a| c.store(a[0], a[1], true))),
    Row("@storeu_pd", "0*gd", "sse2/avx", Do(|c, a| c.store(a[0], a[1], false))),
    // That these pass by the caches is a hint.
    Row("@stream_si@", "0*vv", "sse2/avx", Do(|c, a| c.store(a[0], a[1], true))),
    Row("@stream_ps", "0*fs", "sse/avx", Do(|c, a| c.store(a[0], a[1], true))),
    Row("@stream_pd", "0*gd", "sse2/avx", Do(|c, a| c.store(a[0], a[1], true))),
    Row("_mm_stream_si32", "0*ii", "sse2", Do(|c, a| c.store_scalar(a[0], a[1]))),
    Row("_mm_stream_si64", "0*ll", "sse2", Do(|c, a| c.store_scalar(a[0], a[1]))),
    Row("_mm_loadl_epi64", "x&x", "sse2", Do(|c, a| { let x = c.load_scalar('8', a[0]); c.alone('8', x) })),
    Row("_mm_storel_epi64", "0*xx", "sse2", Do(|c, a| { let x = c.get('8', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_loadu_si16", "x&0", "sse2", Do(|c, a| { let x = c.load_scalar('2', a[0]); c.alone('2', x) })),
    Row("_mm_loadu_si32", "x&0", "sse2", Do(|c, a| { let x = c.load_scalar('4', a[0]); c.alone('4', x) })),
    Row("_mm_loadu_si64", "x&0", "sse2", Do(|c, a| { let x = c.load_scalar('8', a[0]); c.alone('8', x) })),
    Row("_mm_storeu_si16", "0*0x", "sse2", Do(|c, a| { let x = c.get('2', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_storeu_si32", "0*0x", "sse2", Do(|c, a| { let x = c.get('4', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_storeu_si64", "0*0x", "sse2", Do(|c, a| { let x = c.get('8', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_load_ss", "y&f", "sse", Do(|c, a| { let x = c.load_scalar('f', a[0]); c.alone('f', x) })),
    Row("_mm_load_sd", "z&g", "sse2", Do(|c, a| { let x = c.load_scalar('g', a[0]); c.alone('g', x) })),
    Row("_mm_load1_ps", "y&f", "sse", Do(|c, a| { let x = c.load_scalar('f', a[0]); c.all('f', x) })),
    Row("_mm_load_ps1", "y&f", "sse", Do(|c, a| { let x = c.load_scalar('f', a[0]); c.all('f', x) })),
    Row("_mm_load1_pd", "z&g", "sse2", Do(|c, a| { let x = c.load_scalar('g', a[0]); c.all('g', x) })),
    Row("_mm_load_pd1", "z&g", "sse2", Do(|c, a| { let x = c.load_scalar('g', a[0]); c.all('g', x) })),
    Row("_mm_loaddup_pd", "z&g", "sse3", Do(|c, a| { let x = c.load_scalar('g', a[0]); c.all('g', x) })),
    Row("_mm_loadr_ps", "y&f", "sse", Do(|c, a| { let v = c.load(a[0], true); c.pick(v, v, [3, 2, 1, 0]) })),
    Row("_mm_loadr_pd", "z&g", "sse2", Do(|c, a| { let v = c.load(a[0], true); c.pick(v, v, [1, 0]) })),
    Row("_mm_loadl_pd", "zz&g", "sse2", Do(|c, a| { let x = c.load_scalar('g', a[1]); c.set('g', a[0], 0, x) })),
    Row("_mm_loadh_pd", "zz&g", "sse2", Do(|c, a| { let x = c.load_scalar('g', a[1]); c.set('g', a[0], 1, x) })),
    Row("_mm_store_ss", "0*fy", "sse", Do(|c, a| { let x = c.get('f', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_store_sd", "0*gz", "sse2", Do(|c, a| { let x = c.get('g', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_storel_pd", "0*gz", "sse2", Do(|c, a| { let x = c.get('g', a[1], 0); c.store_scalar(a[0], x) })),
    Row("_mm_storeh_pd", "0*gz", "sse2", Do(|c, a| { let x = c.get('g', a[1], 1); c.store_scalar(a[0], x) })),
    Row("_mm_store1_ps", "0*fy", "sse", Do(|c, a| { let v = c.pick(a[1], a[1], [0, 0, 0, 0]); c.store(a[0], v, true) })),
    Row("_mm_store_ps1", "0*fy", "sse", Do(|c, a| { let v = c.pick(a[1], a[1], [0, 0, 0, 0]); c.store(a[0], v, true) })),
    Row("_mm_store1_pd", "0*gz", "sse2", Do(|c, a| { let v = c.pick(a[1], a[1], [0, 0]); c.store(a[0], v, true) })),
    Row("_mm_store_pd1", "0*gz", "sse2", Do(|c, a| { let v = c.pick(a[1], a[1], [0, 0]); c.store(a[0], v, true) })),
    Row("_mm_storer_ps", "0*fy", "sse", Do(|c, a| { let v = c.pick(a[1], a[1], [3, 2, 1, 0]); c.store(a[0], v, true) })),
    Row("_mm_storer_pd", "0*gz", "sse2", Do(|c, a| { let v = c.pick(a[1], a[1], [1, 0]); c.store(a[0], v, true) })),
    Row("@broadcast_ss", "s&f", "avx/avx", Do(|c, a| { let x = c.load_scalar('f', a[0]); c.all('f', x) })),
    Row("_mm256_broadcast_sd", "Z&g", "avx", Do(|c, a| { let x = c.load_scalar('g', a[0]); c.all('g', x) })),
    Row("_mm256_broadcast_ps", "Y&y", "avx", Do(|c, a| { let v = c.b.load(Type::V128, MemFlags(0), a[0], 0); c.b.vconcat(v, v) })),
    Row("_mm256_broadcast_pd", "Z&z", "avx", Do(|c, a| { let v = c.b.load(Type::V128, MemFlags(0), a[0], 0); c.b.vconcat(v, v) })),
    Row("_mm256_loadu2_m128i", "X&x&x", "avx", Do(|c, a| { let [hi, lo] = [0, 1].map(|i| c.b.load(Type::V128, MemFlags(0), a[i], 0)); c.b.vconcat(lo, hi) })),
    Row("_mm256_loadu2_m128", "Y&f&f", "avx", Do(|c, a| { let [hi, lo] = [0, 1].map(|i| c.b.load(Type::V128, MemFlags(0), a[i], 0)); c.b.vconcat(lo, hi) })),
    Row("_mm256_loadu2_m128d", "Z&g&g", "avx", Do(|c, a| { let [hi, lo] = [0, 1].map(|i| c.b.load(Type::V128, MemFlags(0), a[i], 0)); c.b.vconcat(lo, hi) })),
    Row("_mm256_storeu2_m128i", "0*x*xX", "avx", Do(|c, a| { let (lo, hi) = c.halves(a[2]); c.store_scalar(a[1], lo); c.store_scalar(a[0], hi) })),
    Row("_mm256_storeu2_m128", "0*f*fY", "avx", Do(|c, a| { let (lo, hi) = c.halves(a[2]); c.store_scalar(a[1], lo); c.store_scalar(a[0], hi) })),
    Row("_mm256_storeu2_m128d", "0*g*gZ", "avx", Do(|c, a| { let (lo, hi) = c.halves(a[2]); c.store_scalar(a[1], lo); c.store_scalar(a[0], hi) })),
    Row("@maskload_ps", "s&fv", "avx/avx", Llvm("avx.maskload.ps/avx.maskload.ps.256", "f-4")),
    Row("@maskload_pd", "d&gv", "avx/avx", Llvm("avx.maskload.pd/avx.maskload.pd.256", "g-8")),
    Row("@maskload_epi32", "v&iv", "avx2/avx2", Llvm("avx2.maskload.d/avx2.maskload.d.256", "4-4")),
    Row("@maskload_epi64", "v&lv", "avx2/avx2", Llvm("avx2.maskload.q/avx2.maskload.q.256", "8-8")),
    Row("@maskstore_ps", "0*fvs", "avx/avx", Llvm("avx.maskstore.ps/avx.maskstore.ps.256", "--4f")),
    Row("@maskstore_pd", "0*gvd", "avx/avx", Llvm("avx.maskstore.pd/avx.maskstore.pd.256", "--8g")),
    Row("@maskstore_epi32", "0*ivv", "avx2/avx2", Llvm("avx2.maskstore.d/avx2.maskstore.d.256", "--44")),
    Row("@maskstore_epi64", "0*lvv", "avx2/avx2", Llvm("avx2.maskstore.q/avx2.maskstore.q.256", "--88")),
    Row("_mm_maskmoveu_si128", "0xx*b", "sse2", Do(|c, a| {
        for i in 0..16 {
            let (yes, x) = (c.get('1', a[1], i), c.get('1', a[0], i));
            let yes = c.negative(yes);
            c.when(yes, x, |c| { c.b.store(MemFlags(0), x, a[2], i as i32); x });
        }
        Value::INVALID
    })),
];

#[rustfmt::skip]
const OTHERS: &[Row] = &[
    Row("_mm_aesenc_si128", "xxx", "aes", Llvm("aesni.aesenc", "888")),
    Row("_mm_aesenclast_si128", "xxx", "aes", Llvm("aesni.aesenclast", "888")),
    Row("_mm_aesdec_si128", "xxx", "aes", Llvm("aesni.aesdec", "888")),
    Row("_mm_aesdeclast_si128", "xxx", "aes", Llvm("aesni.aesdeclast", "888")),
    Row("_mm_aesimc_si128", "xx", "aes", Llvm("aesni.aesimc", "88")),
    Row("_mm_aeskeygenassist_si128", "xx#", "aes", Llvm("aesni.aeskeygenassist", "88-")),
    Row("_mm_clmulepi64_si128", "xxx#", "pclmul", Llvm("pclmulqdq", "888-")),
    Row("_mm256_clmulepi64_epi128", "XXX#", "vpclmulqdq", Llvm("/pclmulqdq.256", "888-")),
    Row("_mm_sha1msg1_epu32", "xxx", "sha", Llvm("sha1msg1", "444")),
    Row("_mm_sha1msg2_epu32", "xxx", "sha", Llvm("sha1msg2", "444")),
    Row("_mm_sha1nexte_epu32", "xxx", "sha", Llvm("sha1nexte", "444")),
    Row("_mm_sha1rnds4_epu32", "xxx#", "sha", Llvm("sha1rnds4", "444-")),
    Row("_mm_sha256msg1_epu32", "xxx", "sha", Llvm("sha256msg1", "444")),
    Row("_mm_sha256msg2_epu32", "xxx", "sha", Llvm("sha256msg2", "444")),
    Row("_mm_sha256rnds2_epu32", "xxxx", "sha", Llvm("sha256rnds2", "4444")),
    // `sse2.pause` stands for nothing in the registry of the IR.
    Row("_mm_pause", "0", "sse", Asm("f390")),
    Row("__pause", "0", "sse", Asm("f390")),
    Row("__builtin_ia32_pause", "0", "sse", Asm("f390")),
    Row("_mm_sfence", "0", "sse", Llvm("sse.sfence", "")),
    Row("_mm_lfence", "0", "sse2", Llvm("sse2.lfence", "")),
    Row("_mm_mfence", "0", "sse2", Llvm("sse2.mfence", "")),
];

#[rustfmt::skip]
const SCALARS: &[Row] = &[
    Row("_mm_crc32_u8", "uuB", "sse4.2", Llvm("sse42.crc32.32.8", "---")),
    Row("_mm_crc32_u16", "uuH", "sse4.2", Llvm("sse42.crc32.32.16", "---")),
    Row("_mm_crc32_u32", "uuu", "sse4.2", Llvm("sse42.crc32.32.32", "---")),
    Row("_mm_crc32_u64", "mmm", "sse4.2", Llvm("sse42.crc32.64.64", "---")),
    Row("__crc32b", "uuB", "sse4.2", Llvm("sse42.crc32.32.8", "---")),
    Row("__crc32w", "uuH", "sse4.2", Llvm("sse42.crc32.32.16", "---")),
    Row("__crc32d", "uuu", "sse4.2", Llvm("sse42.crc32.32.32", "---")),
    Row("__crc32q", "mmm", "sse4.2", Llvm("sse42.crc32.64.64", "---")),
    Row("_mm_popcnt_u32", "iu", "popcnt", Do(|c, a| c.unary(U::Popcnt, Type::I32, a[0]))),
    Row("_mm_popcnt_u64", "lm", "popcnt", Do(|c, a| c.unary(U::Popcnt, Type::I64, a[0]))),
    Row("_popcnt32", "iu", "popcnt", Do(|c, a| c.unary(U::Popcnt, Type::I32, a[0]))),
    Row("__popcntd", "iu", "popcnt", Do(|c, a| c.unary(U::Popcnt, Type::I32, a[0]))),
    Row("_popcnt64", "lm", "popcnt", Do(|c, a| c.unary(U::Popcnt, Type::I64, a[0]))),
    Row("__popcntq", "lm", "popcnt", Do(|c, a| c.unary(U::Popcnt, Type::I64, a[0]))),
    Row("_lzcnt_u32", "uu", "lzcnt", Do(|c, a| c.unary(U::Clz, Type::I32, a[0]))),
    Row("_lzcnt_u64", "mm", "lzcnt", Do(|c, a| c.unary(U::Clz, Type::I64, a[0]))),
    Row("__lzcnt16", "HH", "lzcnt", Do(|c, a| c.unary(U::Clz, Type::I16, a[0]))),
    Row("__lzcnt32", "uu", "lzcnt", Do(|c, a| c.unary(U::Clz, Type::I32, a[0]))),
    Row("__lzcnt64", "mm", "lzcnt", Do(|c, a| c.unary(U::Clz, Type::I64, a[0]))),
    Row("_tzcnt_u32", "uu", "bmi", Do(|c, a| c.unary(U::Ctz, Type::I32, a[0]))),
    Row("_tzcnt_u64", "mm", "bmi", Do(|c, a| c.unary(U::Ctz, Type::I64, a[0]))),
    Row("_tzcnt_u16", "HH", "bmi", Do(|c, a| c.unary(U::Ctz, Type::I16, a[0]))),
    Row("__tzcnt_u16", "HH", "bmi", Do(|c, a| c.unary(U::Ctz, Type::I16, a[0]))),
    Row("__tzcnt_u32", "uu", "bmi", Do(|c, a| c.unary(U::Ctz, Type::I32, a[0]))),
    Row("__tzcnt_u64", "mm", "bmi", Do(|c, a| c.unary(U::Ctz, Type::I64, a[0]))),
    Row("_andn_u32", "uuu", "bmi", Do(|c, a| { let n = c.unary(U::Bnot, Type::I32, a[0]); c.b.band(n, a[1]) })),
    Row("_andn_u64", "mmm", "bmi", Do(|c, a| { let n = c.unary(U::Bnot, Type::I64, a[0]); c.b.band(n, a[1]) })),
    Row("__andn_u32", "uuu", "bmi", Do(|c, a| { let n = c.unary(U::Bnot, Type::I32, a[0]); c.b.band(n, a[1]) })),
    Row("__andn_u64", "mmm", "bmi", Do(|c, a| { let n = c.unary(U::Bnot, Type::I64, a[0]); c.b.band(n, a[1]) })),
    Row("_blsi_u32", "uu", "bmi", Do(|c, a| { let n = c.unary(U::Ineg, Type::I32, a[0]); c.b.band(a[0], n) })),
    Row("_blsi_u64", "mm", "bmi", Do(|c, a| { let n = c.unary(U::Ineg, Type::I64, a[0]); c.b.band(a[0], n) })),
    Row("__blsi_u32", "uu", "bmi", Do(|c, a| { let n = c.unary(U::Ineg, Type::I32, a[0]); c.b.band(a[0], n) })),
    Row("__blsi_u64", "mm", "bmi", Do(|c, a| { let n = c.unary(U::Ineg, Type::I64, a[0]); c.b.band(a[0], n) })),
    Row("_blsr_u32", "uu", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.band(a[0], n) })),
    Row("_blsr_u64", "mm", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.band(a[0], n) })),
    Row("__blsr_u32", "uu", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.band(a[0], n) })),
    Row("__blsr_u64", "mm", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.band(a[0], n) })),
    Row("_blsmsk_u32", "uu", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.bxor(a[0], n) })),
    Row("_blsmsk_u64", "mm", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.bxor(a[0], n) })),
    Row("__blsmsk_u32", "uu", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.bxor(a[0], n) })),
    Row("__blsmsk_u64", "mm", "bmi", Do(|c, a| { let n = c.less_one(a[0]); c.b.bxor(a[0], n) })),
    Row("__bextr_u32", "uuu", "bmi", Llvm("bmi.bextr.32", "---")),
    Row("__bextr_u64", "mmm", "bmi", Llvm("bmi.bextr.64", "---")),
    // The start and the length, a byte each.
    Row("_bextr_u32", "uuuu", "bmi", With("bextr_32", "uuu", |c, a| {
        let (start, n) = (c.b.band_imm(a[1], 0xff), c.b.band_imm(a[2], 0xff));
        let n = c.b.imul_imm(n, 256);
        let control = c.b.bor(start, n);
        c.call(&[a[0], control], Type::I32)
    })),
    Row("_bextr_u64", "mmuu", "bmi", With("bextr_64", "mmm", |c, a| {
        let (start, n) = (c.b.band_imm(a[1], 0xff), c.b.band_imm(a[2], 0xff));
        let n = c.b.imul_imm(n, 256);
        let control = c.b.bor(start, n);
        let control = c.b.int_cast(control, Type::I64, false);
        c.call(&[a[0], control], Type::I64)
    })),
    Row("_bzhi_u32", "uuu", "bmi2", Llvm("bmi.bzhi.32", "---")),
    Row("_bzhi_u64", "mmm", "bmi2", Llvm("bmi.bzhi.64", "---")),
    Row("_pdep_u32", "uuu", "bmi2", Llvm("bmi.pdep.32", "---")),
    Row("_pdep_u64", "mmm", "bmi2", Llvm("bmi.pdep.64", "---")),
    Row("_pext_u32", "uuu", "bmi2", Llvm("bmi.pext.32", "---")),
    Row("_pext_u64", "mmm", "bmi2", Llvm("bmi.pext.64", "---")),
    Row("_mulx_u64", "mmm*m", "bmi2", Do(|c, a| {
        let hi = c.b.binary(B::Umulhi, a[0], a[1]);
        c.store_scalar(a[2], hi);
        c.b.binary(B::Imul, a[0], a[1])
    })),
    Row("_addcarry_u32", "BBuu*u", "sse", Do(|c, a| c.carry(OverflowOp::Uadd, a))),
    Row("_addcarry_u64", "BBmm*m", "sse", Do(|c, a| c.carry(OverflowOp::Uadd, a))),
    Row("_subborrow_u32", "BBuu*u", "sse", Do(|c, a| c.carry(OverflowOp::Usub, a))),
    Row("_subborrow_u64", "BBmm*m", "sse", Do(|c, a| c.carry(OverflowOp::Usub, a))),
    Row("__rolb", "BBi", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("__rorb", "BBi", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    Row("__rolw", "HHi", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("__rorw", "HHi", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    Row("__rold", "uui", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("__rord", "uui", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    Row("__rolq", "mmi", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("__rorq", "mmi", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    Row("_rotl", "uui", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("_rotr", "uui", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    Row("_lrotl", "mmi", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("_lrotr", "mmi", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    Row("_rotwl", "HHi", "sse", Do(|c, a| c.rotate(B::Rotl, a))),
    Row("_rotwr", "HHi", "sse", Do(|c, a| c.rotate(B::Rotr, a))),
    // The first and the last bit, for an argument that has one.
    Row("__bsfd", "ii", "sse", Do(|c, a| c.unary(U::Ctz, Type::I32, a[0]))),
    Row("_bit_scan_forward", "ii", "sse", Do(|c, a| c.unary(U::Ctz, Type::I32, a[0]))),
    Row("__bsfq", "il", "sse", Do(|c, a| { let n = c.unary(U::Ctz, Type::I64, a[0]); c.unary(U::Trunc, Type::I32, n) })),
    Row("__bsrd", "ii", "sse", Do(|c, a| { let n = c.unary(U::Clz, Type::I32, a[0]); c.bxor_imm(n, 31) })),
    Row("_bit_scan_reverse", "ii", "sse", Do(|c, a| { let n = c.unary(U::Clz, Type::I32, a[0]); c.bxor_imm(n, 31) })),
    Row("__bsrq", "il", "sse", Do(|c, a| { let n = c.unary(U::Clz, Type::I64, a[0]); let n = c.unary(U::Trunc, Type::I32, n); c.bxor_imm(n, 63) })),
    Row("__bswapd", "ii", "sse", Do(|c, a| c.unary(U::Bswap, Type::I32, a[0]))),
    Row("_bswap", "ii", "sse", Do(|c, a| c.unary(U::Bswap, Type::I32, a[0]))),
    Row("__bswapq", "ll", "sse", Do(|c, a| c.unary(U::Bswap, Type::I64, a[0]))),
    Row("_bswap64", "ll", "sse", Do(|c, a| c.unary(U::Bswap, Type::I64, a[0]))),
];

/// The two names that a row gives, if it is for both widths, and how to read
/// it for the wide one.
pub fn names(row: &Row) -> Vec<(String, bool)> {
    let Some(rest) = row.0.strip_prefix('@') else {
        return vec![(row.0.to_owned(), row.0.starts_with("_mm256_"))];
    };
    [("_mm_", "128", false), ("_mm256_", "256", true)]
        .map(|(prefix, bits, wide)| (format!("{prefix}{}", rest.replace('@', bits)), wide))
        .into()
}
/// The extension that a row needs.
pub fn needs(row: &Row, wide: bool) -> &'static str {
    match row.2.split_once('/') {
        Some((x, y)) => {
            if wide {
                y
            } else {
                x
            }
        }
        None => row.2,
    }
}
#[derive(Clone, Copy, PartialEq)]
pub enum Pointer {
    No,
    Mutable,
    Const,
}
/// The types of the result and of the parameters.
pub fn types(row: &Row, wide: bool) -> Vec<(char, Pointer)> {
    let mut types = vec![];
    let mut pointer = Pointer::No;
    let mut repeat = false;
    for c in row.1.chars() {
        let ty = match c {
            '*' => {
                pointer = Pointer::Mutable;
                continue;
            }
            '&' => {
                pointer = Pointer::Const;
                continue;
            }
            '.' => {
                repeat = true;
                continue;
            }
            'v' => {
                if wide {
                    'X'
                } else {
                    'x'
                }
            }
            's' => {
                if wide {
                    'Y'
                } else {
                    'y'
                }
            }
            'd' => {
                if wide {
                    'Z'
                } else {
                    'z'
                }
            }
            _ => c,
        };
        let size = match c {
            'b' => 1,
            'h' => 2,
            'i' | 'f' => 4,
            _ => 8,
        };
        let n = if repeat {
            (if wide { 32 } else { 16 }) / size
        } else {
            1
        };
        types.extend(std::iter::repeat_n((ty, pointer), n));
        pointer = Pointer::No;
    }
    types
}
