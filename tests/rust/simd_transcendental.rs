// Portable SIMD transcendental functions (`StdFloat::{sin, cos, exp, exp2,
// ln, log2, log10}`, lowered from `simd_fsin` .. `simd_flog10`) on f32 and f64
// lanes, including zeros, infinities, NaN, negatives and subnormals. Both
// backends call the platform libm per lane, so the bits must match LLVM.
#![feature(portable_simd)]
use std::hint::black_box as bb;
use std::simd::prelude::*;
use std::simd::StdFloat;

fn bits32(v: f32x4) -> [u32; 4] {
    v.to_array().map(|x| if x.is_nan() { 1 } else { x.to_bits() })
}

fn bits64(v: f64x4) -> [u64; 4] {
    v.to_array().map(|x| if x.is_nan() { 1 } else { x.to_bits() })
}

#[inline(never)]
fn f32s(v: f32x4) -> [[u32; 4]; 7] {
    [bits32(v.sin()), bits32(v.cos()), bits32(v.exp()), bits32(v.exp2()), bits32(v.ln()), bits32(v.log2()), bits32(v.log10())]
}

#[inline(never)]
fn f64s(v: f64x4) -> [[u64; 4]; 7] {
    [bits64(v.sin()), bits64(v.cos()), bits64(v.exp()), bits64(v.exp2()), bits64(v.ln()), bits64(v.log2()), bits64(v.log10())]
}

#[inline(never)]
fn wide(v: f32x16) -> u32 {
    (v.sin() + v.exp2() + v.abs().ln()).to_array().iter().fold(0, |h, x| h.rotate_left(5) ^ if x.is_nan() { 1 } else { x.to_bits() })
}

fn main() {
    let a32 = [
        [0.0f32, -0.0, 1.0, -1.0],
        [0.5, 2.0, 100.0, -100.0],
        [f32::INFINITY, f32::NEG_INFINITY, f32::NAN, f32::MIN_POSITIVE / 4.0],
        [3.14159265, 1e-7, 88.7, 1e30],
    ];
    for a in a32 {
        println!("f32 {:?} {:x?}", a, f32s(bb(f32x4::from_array(a))));
    }
    let a64 = [
        [0.0f64, -0.0, 1.0, -1.0],
        [0.5, 2.0, 700.0, -745.5],
        [f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::MIN_POSITIVE / 8.0],
        [std::f64::consts::PI, 1e-300, 1e15, 1e300],
    ];
    for a in a64 {
        println!("f64 {:?} {:x?}", a, f64s(bb(f64x4::from_array(a))));
    }
    let w: [f32; 16] = std::array::from_fn(|i| bb(i as f32 * 0.75 - 4.0));
    println!("wide {:x}", wide(bb(f32x16::from_array(w))));
}
