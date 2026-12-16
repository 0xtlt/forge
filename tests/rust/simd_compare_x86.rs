#[cfg(target_arch = "x86_64")]
mod x86 {
use std::{arch::x86_64::*, hint::black_box, mem::transmute};
#[inline(never)]
unsafe fn ops32(a: [u32; 4], b: [u32; 4]) -> [[u32; 4]; 16] {
let (a,b) = (transmute(a),transmute(b));
[_mm_cmpeq_ps(a,b),_mm_cmplt_ps(a,b),_mm_cmple_ps(a,b),_mm_cmpunord_ps(a,b),_mm_cmpneq_ps(a,b),_mm_cmpnlt_ps(a,b),_mm_cmpnle_ps(a,b),_mm_cmpord_ps(a,b),_mm_cmpeq_ss(a,b),_mm_cmplt_ss(a,b),_mm_cmple_ss(a,b),_mm_cmpunord_ss(a,b),_mm_cmpneq_ss(a,b),_mm_cmpnlt_ss(a,b),_mm_cmpnle_ss(a,b),_mm_cmpord_ss(a,b)].map(|x| transmute(x))
}
#[inline(never)]
unsafe fn ops64(a: [u64; 2], b: [u64; 2]) -> [[u64; 2]; 16] {
let (a,b) = (transmute(a),transmute(b));
[_mm_cmpeq_pd(a,b),_mm_cmplt_pd(a,b),_mm_cmple_pd(a,b),_mm_cmpunord_pd(a,b),_mm_cmpneq_pd(a,b),_mm_cmpnlt_pd(a,b),_mm_cmpnle_pd(a,b),_mm_cmpord_pd(a,b),_mm_cmpeq_sd(a,b),_mm_cmplt_sd(a,b),_mm_cmple_sd(a,b),_mm_cmpunord_sd(a,b),_mm_cmpneq_sd(a,b),_mm_cmpnlt_sd(a,b),_mm_cmpnle_sd(a,b),_mm_cmpord_sd(a,b)].map(|x| transmute(x))
}
fn compare(a: f64, b: f64, p: usize) -> bool {
    match p { 0 => a == b, 1 => a < b, 2 => a <= b, 3 => a.is_nan() || b.is_nan(),
        4 => a != b, 5 => !(a < b), 6 => !(a <= b), _ => !a.is_nan() && !b.is_nan() }
}
pub fn run() {
let values = [0., -0., 1., -1., 42., f64::INFINITY, f64::NEG_INFINITY,
    f64::NAN, f64::from_bits(0xfff0000000000001)];
let mut hash = 0u64;
for &a in &values { for &b in &values {
let aa = black_box([a as f32, -0., f32::from_bits(0xff812345), 42.]); let bb = black_box([b as f32, 0., 42., f32::NAN]);
let r = unsafe { ops32(aa.map(f32::to_bits), bb.map(f32::to_bits)) };
for (op,v) in r.into_iter().enumerate() { for i in 0..4 {
    let expected = if op >= 8 && i != 0 { aa[i].to_bits() }
        else if compare(aa[i] as f64, bb[i] as f64, op % 8) { u32::MAX } else { 0 };
    assert_eq!(v[i], expected, "f32 op={op} lane={i}");
    hash = hash.rotate_left(7) ^ v[i] as u64;
}}
let aa = black_box([a, f64::from_bits(0xfff0000000000001)]); let bb = black_box([b, 42.]);
let r = unsafe { ops64(aa.map(f64::to_bits), bb.map(f64::to_bits)) };
for (op,v) in r.into_iter().enumerate() { for i in 0..2 {
    let expected = if op >= 8 && i != 0 { aa[i].to_bits() }
        else if compare(aa[i] as f64, bb[i] as f64, op % 8) { u64::MAX } else { 0 };
    assert_eq!(v[i], expected, "f64 op={op} lane={i}");
    hash = hash.rotate_left(7) ^ v[i] as u64;
}}
}}
println!("SSE compare: {hash:016x}");
}
}
fn main() { #[cfg(target_arch = "x86_64")] x86::run(); }
