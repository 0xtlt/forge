#![allow(internal_features)]
#![feature(f128, f16, core_intrinsics)]

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Quad1(pub f128);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Quad2(pub f128, pub f128);

#[repr(C)]
#[derive(Copy, Clone)]
pub struct Quad4(pub f128, pub f128, pub f128, pub f128);

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct NarrowInts {
    pub i8v: i8,
    pub u8v: u8,
    pub i32v: i32,
    pub u32v: u32,
    pub i64v: i64,
    pub u64v: u64,
    pub i128v: i128,
    pub u128v: u128,
}

#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct IntrinsicBits {
    pub fabs: u128,
    pub copysign: u128,
    pub powi: u128,
    pub fmuladd: u128,
    pub minimum: u128,
    pub minnum: u128,
}

#[inline(never)]
pub extern "C" fn c_add(a: f128, b: f128) -> f128 {
    a + b
}

#[inline(never)]
pub extern "C" fn c_sub_mul_div(a: f128, b: f128, c: f128) -> f128 {
    (a - b) * c / (b + 1.0f128)
}

#[inline(never)]
pub extern "C" fn c_many_args(
    tag: u8,
    a0: f128,
    a1: f128,
    a2: f128,
    a3: f128,
    a4: f128,
    a5: f128,
    a6: f128,
    a7: f128,
    mid: u64,
    a8: f128,
    a9: f128,
) -> f128 {
    let s = a0
        + a1 * 2.0
        + a2 * 3.0
        + a3 * 4.0
        + a4 * 5.0
        + a5 * 6.0
        + a6 * 7.0
        + a7 * 8.0
        + a8 * 9.0
        + a9 * 10.0;
    s + (tag as f128) + (mid as f128)
}

#[inline(never)]
pub extern "C" fn c_quad1(q: Quad1) -> Quad1 {
    Quad1(-q.0)
}

#[inline(never)]
pub extern "C" fn c_quad2(q: Quad2, k: f128) -> Quad2 {
    Quad2(q.0 + k, q.1 * k)
}

#[inline(never)]
pub extern "C" fn c_quad4(q: Quad4) -> Quad4 {
    Quad4(q.3, q.2 + 1.0, q.1 * 2.0, -q.0)
}

#[inline(never)]
pub extern "C" fn c_cmps(a: f128, b: f128) -> u8 {
    ((a == b) as u8)
        | (((a != b) as u8) << 1)
        | (((a < b) as u8) << 2)
        | (((a <= b) as u8) << 3)
        | (((a > b) as u8) << 4)
        | (((a >= b) as u8) << 5)
}

#[inline(never)]
pub extern "C" fn c_widen(
    a: f16,
    b: f32,
    c: f64,
    i: i128,
    u: u128,
    s: i32,
    su: u32,
    s64: i64,
    u64v: u64,
) -> f128 {
    (a as f128)
        + (b as f128)
        + (c as f128)
        + (i as f128)
        + (u as f128)
        + (s as f128)
        + (su as f128)
        + (s64 as f128)
        + (u64v as f128)
}

#[inline(never)]
pub extern "C" fn c_narrow_f16(x: f128) -> f16 {
    x as f16
}

#[inline(never)]
pub extern "C" fn c_narrow_f32(x: f128) -> f32 {
    x as f32
}

#[inline(never)]
pub extern "C" fn c_narrow_f64(x: f128) -> f64 {
    x as f64
}

#[inline(never)]
pub extern "C" fn c_narrow_ints(x: f128) -> NarrowInts {
    NarrowInts {
        i8v: x as i8,
        u8v: x as u8,
        i32v: x as i32,
        u32v: x as u32,
        i64v: x as i64,
        u64v: x as u64,
        i128v: x as i128,
        u128v: x as u128,
    }
}

#[inline(never)]
pub extern "C" fn c_bits_roundtrip(bits: u128) -> u128 {
    let f = f128::from_bits(bits);
    (-f).to_bits()
}

#[inline(never)]
pub extern "C" fn c_intrinsics(a: f128, b: f128, c: f128, p: i32) -> IntrinsicBits {
    IntrinsicBits {
        fabs: core::intrinsics::fabs(a).to_bits(),
        copysign: core::intrinsics::copysignf128(a, b).to_bits(),
        powi: core::intrinsics::powi(a, p).to_bits(),
        fmuladd: core::intrinsics::fmuladd(a, b, c).to_bits(),
        minimum: core::intrinsics::minimumf128(a, b).to_bits(),
        minnum: core::intrinsics::minimum_number_nsz_f128(a, b).to_bits(),
    }
}

#[inline(never)]
pub fn rust_pair(a: f128, b: f128) -> (f128, f128) {
    (a + b, a - b)
}

#[inline(never)]
pub fn rust_opt(x: Option<f128>) -> f128 {
    match x {
        Some(v) => v * 2.0,
        None => -1.0,
    }
}
