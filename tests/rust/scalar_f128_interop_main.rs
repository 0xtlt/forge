#![feature(f128, f16)]
extern crate scalar_f128_interop_lib;

use core::hint::black_box;
use scalar_f128_interop_lib::*;

fn main() {
    let a = black_box(1.25f128);
    let b = black_box(2.5f128);
    let c = black_box(-3.5f128);
    assert_eq!(c_add(a, b).to_bits(), 3.75f128.to_bits());
    let smd = c_sub_mul_div(a, b, c);
    assert_eq!(smd.to_bits(), (((a - b) * c) / (b + 1.0f128)).to_bits());

    let many = c_many_args(
        black_box(7),
        black_box(1.0),
        black_box(2.0),
        black_box(3.0),
        black_box(4.0),
        black_box(5.0),
        black_box(6.0),
        black_box(7.0),
        black_box(8.0),
        black_box(100),
        black_box(9.0),
        black_box(10.0),
    );
    assert_eq!(many.to_bits(), 492.0f128.to_bits());

    let q1 = c_quad1(black_box(Quad1(1.5f128)));
    assert_eq!(q1.0.to_bits(), (-1.5f128).to_bits());

    let q2 = c_quad2(black_box(Quad2(1.5f128, 2.0f128)), black_box(3.0f128));
    assert_eq!(q2.0.to_bits(), 4.5f128.to_bits());
    assert_eq!(q2.1.to_bits(), 6.0f128.to_bits());

    let q4 = c_quad4(black_box(Quad4(1.0, 2.0, 3.0, 4.0)));
    assert_eq!(
        (q4.0.to_bits(), q4.1.to_bits(), q4.2.to_bits(), q4.3.to_bits()),
        (4.0f128.to_bits(), 4.0f128.to_bits(), 4.0f128.to_bits(), (-1.0f128).to_bits())
    );

    assert_eq!(c_cmps(black_box(1.0), black_box(2.0)), 0b001110);
    assert_eq!(c_cmps(black_box(2.0), black_box(1.0)), 0b110010);
    assert_eq!(c_cmps(black_box(-0.0), black_box(0.0)), 0b101001);
    assert_eq!(c_cmps(black_box(f128::NAN), black_box(1.0)), 0b000010);
    assert_eq!(c_cmps(black_box(f128::NAN), black_box(f128::NAN)), 0b000010);
    assert_eq!(c_cmps(black_box(f128::NEG_INFINITY), black_box(f128::INFINITY)), 0b001110);

    let w = c_widen(
        black_box(1.5f16),
        black_box(2.25f32),
        black_box(3.125f64),
        black_box(-100i128),
        black_box(200u128),
        black_box(-5i32),
        black_box(15u32),
        black_box(-20i64),
        black_box(30u64),
    );
    assert_eq!(w.to_bits(), 126.875f128.to_bits());

    // Single-rounding check for f128 -> f16: 1.0 + 2^-11 + 2^-100 must round UP to 0x3c01.
    let above_half = f128::from_bits(0x3fff_0000_0000_0000_0000_0000_0000_0000u128)
        + f128::from_bits(0x3ff4_0000_0000_0000_0000_0000_0000_0000u128)
        + f128::from_bits(0x3f9b_0000_0000_0000_0000_0000_0000_0000u128);
    assert_eq!(c_narrow_f16(black_box(above_half)).to_bits(), 0x3c01u16);
    assert_eq!(c_narrow_f32(black_box(-1.5f128)).to_bits(), (-1.5f32).to_bits());
    assert_eq!(c_narrow_f64(black_box(3.25f128)).to_bits(), 3.25f64.to_bits());

    assert_eq!(
        c_narrow_ints(black_box(-1.5)),
        NarrowInts { i8v: -1, u8v: 0, i32v: -1, u32v: 0, i64v: -1, u64v: 0, i128v: -1, u128v: 0 }
    );
    assert_eq!(
        c_narrow_ints(black_box(-128.0)),
        NarrowInts { i8v: -128, u8v: 0, i32v: -128, u32v: 0, i64v: -128, u64v: 0, i128v: -128, u128v: 0 }
    );
    assert_eq!(
        c_narrow_ints(black_box(128.0)),
        NarrowInts { i8v: 127, u8v: 128, i32v: 128, u32v: 128, i64v: 128, u64v: 128, i128v: 128, u128v: 128 }
    );
    assert_eq!(
        c_narrow_ints(black_box(f128::NAN)),
        NarrowInts { i8v: 0, u8v: 0, i32v: 0, u32v: 0, i64v: 0, u64v: 0, i128v: 0, u128v: 0 }
    );
    assert_eq!(
        c_narrow_ints(black_box(f128::INFINITY)),
        NarrowInts {
            i8v: i8::MAX,
            u8v: u8::MAX,
            i32v: i32::MAX,
            u32v: u32::MAX,
            i64v: i64::MAX,
            u64v: u64::MAX,
            i128v: i128::MAX,
            u128v: u128::MAX,
        }
    );
    assert_eq!(
        c_narrow_ints(black_box(f128::NEG_INFINITY)),
        NarrowInts {
            i8v: i8::MIN,
            u8v: 0,
            i32v: i32::MIN,
            u32v: 0,
            i64v: i64::MIN,
            u64v: 0,
            i128v: i128::MIN,
            u128v: 0,
        }
    );

    let bits = black_box(0x3fff_921f_b544_42d1_8469_898c_c517_01b8u128);
    assert_eq!(c_bits_roundtrip(bits), bits ^ (1u128 << 127));

    let iv = c_intrinsics(black_box(-2.5f128), black_box(1.5f128), black_box(0.25f128), black_box(3));
    assert_eq!(iv.fabs, 2.5f128.to_bits());
    assert_eq!(iv.copysign, 2.5f128.to_bits());
    assert_eq!(iv.powi, (-15.625f128).to_bits());
    assert_eq!(iv.fmuladd, (-3.5f128).to_bits());
    assert_eq!(iv.minimum, (-2.5f128).to_bits());
    assert_eq!(iv.minnum, (-2.5f128).to_bits());
    let iv_nan = c_intrinsics(black_box(f128::NAN), black_box(1.5f128), black_box(0.0f128), black_box(1));
    assert!(f128::from_bits(iv_nan.minimum).is_nan());
    assert_eq!(iv_nan.minnum, 1.5f128.to_bits());

    let (p0, p1) = rust_pair(a, b);
    assert_eq!((p0.to_bits(), p1.to_bits()), (3.75f128.to_bits(), (-1.25f128).to_bits()));
    assert_eq!(rust_opt(black_box(Some(2.25f128))).to_bits(), 4.5f128.to_bits());
    assert_eq!(rust_opt(black_box(None)).to_bits(), (-1.0f128).to_bits());

    println!("{:032x} {:032x} {:032x} {:032x}", smd.to_bits(), many.to_bits(), w.to_bits(), iv.powi);
}
