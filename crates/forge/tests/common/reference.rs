//! Reference semantics of scalar Forge IR operations, written directly from
//! the documented IR semantics (independent of the code generator).
//! Values are bit patterns in `u64`, masked to the type width.

#![allow(dead_code)]

use forge::ir::*;

pub fn mask(ty: Type, v: u64) -> u64 {
    v & ty.mask()
}

pub fn sext(ty: Type, v: u64) -> i64 {
    let b = ty.bits();
    if b >= 64 { v as i64 } else { ((v << (64 - b)) as i64) >> (64 - b) }
}

fn f32_of(v: u64) -> f32 {
    f32::from_bits(v as u32)
}
fn f64_of(v: u64) -> f64 {
    f64::from_bits(v)
}
fn fbits(ty: Type, x: f64) -> u64 {
    if ty == Type::F32 { (x as f32).to_bits() as u64 } else { x.to_bits() }
}
fn fval(ty: Type, v: u64) -> f64 {
    if ty == Type::F32 { f32_of(v) as f64 } else { f64_of(v) }
}

/// Signed saturating float->int with NaN -> 0 (Rust `as`).
fn f2s(x: f64, bits: u32) -> u64 {
    if x.is_nan() {
        return 0;
    }
    let (lo, hi) = (-(2f64.powi(bits as i32 - 1)), 2f64.powi(bits as i32 - 1));
    let t = x.trunc();
    let v: i64 = if t < lo {
        if bits == 64 { i64::MIN } else { -(1i64 << (bits - 1)) }
    } else if t >= hi {
        if bits == 64 { i64::MAX } else { (1i64 << (bits - 1)) - 1 }
    } else {
        t as i64
    };
    v as u64 & if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 }
}
fn f2u(x: f64, bits: u32) -> u64 {
    if x.is_nan() || x <= -1.0 {
        return 0;
    }
    let hi = 2f64.powi(bits as i32);
    let t = x.trunc();
    if t >= hi { if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 } } else { t as u64 }
}

pub fn unary(op: UnaryOp, from: Type, to: Type, a: u64) -> u64 {
    use UnaryOp::*;
    let a = mask(from, a);
    let bits = from.bits();
    let r = match op {
        Ineg => a.wrapping_neg(),
        Bnot => !a,
        Clz => (a.leading_zeros() - (64 - bits)) as u64,
        Ctz => if a == 0 { bits as u64 } else { a.trailing_zeros() as u64 },
        Popcnt => a.count_ones() as u64,
        Bswap => a.swap_bytes() >> (64 - bits),
        Bitrev => a.reverse_bits() >> (64 - bits),
        Sext => sext(from, a) as u64,
        Uext => a,
        Trunc => a,
        NonNull => a,
        Fneg | Fabs | Sqrt | Floor | Ceil | FTrunc | Nearest | Round => {
            let x = fval(from, a);
            if from == Type::F32 {
                let x = x as f32;
                let y = match op {
                    Fneg => -x,
                    Fabs => x.abs(),
                    Sqrt => x.sqrt(),
                    Floor => x.floor(),
                    Ceil => x.ceil(),
                    FTrunc => x.trunc(),
                    Nearest => x.round_ties_even(),
                    _ => x.round(),
                };
                y.to_bits() as u64
            } else {
                let y = match op {
                    Fneg => -x,
                    Fabs => x.abs(),
                    Sqrt => x.sqrt(),
                    Floor => x.floor(),
                    Ceil => x.ceil(),
                    FTrunc => x.trunc(),
                    Nearest => x.round_ties_even(),
                    _ => x.round(),
                };
                y.to_bits()
            }
        }
        SToF => {
            let s = sext(from, a);
            if to == Type::F32 { (s as f32).to_bits() as u64 } else { (s as f64).to_bits() }
        }
        UToF => {
            if to == Type::F32 { (a as f32).to_bits() as u64 } else { (a as f64).to_bits() }
        }
        FToSSat => {
            if from == Type::F32 { f2s(f32_of(a) as f64, to.bits()) } else { f2s(f64_of(a), to.bits()) }
        }
        FToUSat => {
            if from == Type::F32 { f2u(f32_of(a) as f64, to.bits()) } else { f2u(f64_of(a), to.bits()) }
        }
        FPromote => (f32_of(a) as f64).to_bits(),
        FDemote => (f64_of(a) as f32).to_bits() as u64,
        Bitcast => a,
    };
    mask(to, r)
}

/// `None` when the operation is undefined behaviour.
pub fn binary(op: BinaryOp, ty: Type, a: u64, b: u64) -> Option<u64> {
    use BinaryOp::*;
    let (a, b) = (mask(ty, a), mask(ty, b));
    let bits = ty.bits();
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    let sh = (b % bits as u64) as u32;
    let min_s = if bits == 64 { i64::MIN } else { -(1i64 << (bits - 1)) };
    let r = match op {
        Iadd => a.wrapping_add(b),
        Isub => a.wrapping_sub(b),
        Imul => a.wrapping_mul(b),
        Smulhi => ((sa as i128 * sb as i128) >> bits) as u64,
        Umulhi => ((a as u128 * b as u128) >> bits) as u64,
        Sdiv | Srem => {
            if b == 0 || (sa == min_s && sb == -1) {
                return None;
            }
            if op == Sdiv { (sa / sb) as u64 } else { (sa % sb) as u64 }
        }
        Udiv => a.checked_div(b)?,
        Urem => a.checked_rem(b)?,
        Band => a & b,
        Bor => a | b,
        Bxor => a ^ b,
        Ishl => a << sh,
        Ushr => a >> sh,
        Sshr => (sa >> sh) as u64,
        Rotl => {
            if sh == 0 { a } else { (a << sh) | (a >> (bits - sh)) }
        }
        Rotr => {
            if sh == 0 { a } else { (a >> sh) | (a << (bits - sh)) }
        }
        Smin => sa.min(sb) as u64,
        Smax => sa.max(sb) as u64,
        Umin => a.min(b),
        Umax => a.max(b),
        Fadd | FaddFast | Fsub | FsubFast | Fmul | FmulFast | Fdiv | Fmin | Fmax | Fcopysign => {
            if ty == Type::F32 {
                let (x, y) = (f32_of(a), f32_of(b));
                let z = match op {
                    Fadd | FaddFast => x + y,
                    Fsub | FsubFast => x - y,
                    Fmul | FmulFast => x * y,
                    Fdiv => x / y,
                    Fmin => fminnm32(x, y),
                    Fmax => fmaxnm32(x, y),
                    _ => x.copysign(y),
                };
                z.to_bits() as u64
            } else {
                let (x, y) = (f64_of(a), f64_of(b));
                let z = match op {
                    Fadd | FaddFast => x + y,
                    Fsub | FsubFast => x - y,
                    Fmul | FmulFast => x * y,
                    Fdiv => x / y,
                    Fmin => fminnm64(x, y),
                    Fmax => fmaxnm64(x, y),
                    _ => x.copysign(y),
                };
                z.to_bits()
            }
        }
        Sqdmulh | Sqrdmulh | Swizzle => unreachable!("vector-only op"),
    };
    Some(mask(ty, r))
}

fn fminnm64(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x == 0.0 && y == 0.0 {
        return if x.is_sign_negative() { x } else { y };
    }
    x.min(y)
}
fn fmaxnm64(x: f64, y: f64) -> f64 {
    if x.is_nan() {
        return y;
    }
    if y.is_nan() {
        return x;
    }
    if x == 0.0 && y == 0.0 {
        return if x.is_sign_negative() { y } else { x };
    }
    x.max(y)
}
fn fminnm32(x: f32, y: f32) -> f32 {
    fminnm64(x as f64, y as f64) as f32
}
fn fmaxnm32(x: f32, y: f32) -> f32 {
    fmaxnm64(x as f64, y as f64) as f32
}

pub fn icmp(cc: IntCC, ty: Type, a: u64, b: u64) -> u64 {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a), sext(ty, b));
    (match cc {
        IntCC::Eq => a == b,
        IntCC::Ne => a != b,
        IntCC::Slt => sa < sb,
        IntCC::Sle => sa <= sb,
        IntCC::Sgt => sa > sb,
        IntCC::Sge => sa >= sb,
        IntCC::Ult => a < b,
        IntCC::Ule => a <= b,
        IntCC::Ugt => a > b,
        IntCC::Uge => a >= b,
    }) as u64
}

pub fn fcmp(cc: FloatCC, ty: Type, a: u64, b: u64) -> u64 {
    let (x, y) = (fval(ty, a), fval(ty, b));
    (match cc {
        FloatCC::Eq => x == y,
        FloatCC::Ne => x != y,
        FloatCC::Lt => x < y,
        FloatCC::Le => x <= y,
        FloatCC::Gt => x > y,
        FloatCC::Ge => x >= y,
        FloatCC::Ord => !x.is_nan() && !y.is_nan(),
        FloatCC::Uno => x.is_nan() || y.is_nan(),
    }) as u64
}

pub fn overflow(op: OverflowOp, ty: Type, a: u64, b: u64) -> (u64, u64) {
    let (a, b) = (mask(ty, a), mask(ty, b));
    let (sa, sb) = (sext(ty, a) as i128, sext(ty, b) as i128);
    let (ua, ub) = (a as i128, b as i128);
    let bits = ty.bits();
    let (smin, smax) = (-(1i128 << (bits - 1)), (1i128 << (bits - 1)) - 1);
    let umax = (1i128 << bits) - 1;
    let (exact, signed) = match op {
        OverflowOp::Uadd => (ua + ub, false),
        OverflowOp::Sadd => (sa + sb, true),
        OverflowOp::Usub => (ua - ub, false),
        OverflowOp::Ssub => (sa - sb, true),
        OverflowOp::Umul => (ua.checked_mul(ub).unwrap_or(i128::MAX), false),
        OverflowOp::Smul => (sa * sb, true),
    };
    let val = match op {
        OverflowOp::Umul => a.wrapping_mul(b),
        _ => exact as u64,
    };
    let of = if signed { exact < smin || exact > smax } else { exact < 0 || exact > umax };
    (mask(ty, val), of as u64)
}

/// True if `a` and `b` are equal results of type `ty` (any NaN equals any NaN).
pub fn same(ty: Type, a: u64, b: u64) -> bool {
    let (a, b) = (mask(ty, a), mask(ty, b));
    if ty.is_float() {
        let (x, y) = (fval(ty, a), fval(ty, b));
        if x.is_nan() && y.is_nan() {
            return true;
        }
    }
    a == b
}

pub fn fbits_of(ty: Type, x: f64) -> u64 {
    fbits(ty, x)
}
