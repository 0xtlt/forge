// Portable SIMD gathers, scatters and pointer vectors (`simd_gather`,
// `simd_scatter`, `simd_arith_offset`, `simd_cast_ptr`,
// `simd_expose_provenance`, `simd_with_exposed_provenance`). Masked-off lanes
// must never touch memory, out-of-bounds indices fall back to the default (or
// are skipped on stores), and a scatter with repeated indices keeps the
// highest lane. Output must match LLVM byte-for-byte.
#![feature(portable_simd)]
use std::hint::black_box as bb;
use std::simd::prelude::*;
use std::simd::Simd;

#[inline(never)]
fn gathers(data: &[u16], idx: usizex4) -> (u16x4, u16x4, u16x4) {
    let mask = bb(mask16x4::from_array([true, false, true, true]));
    (Simd::gather_or_default(data, idx), Simd::gather_or(data, idx, u16x4::splat(99)), Simd::gather_select(data, mask.cast(), idx, u16x4::splat(7)))
}

#[inline(never)]
fn gathers_wide(data: &[f64], idx: usizex8) -> [u64; 8] {
    Simd::<f64, 8>::gather_or(data, idx, Simd::splat(-0.5)).to_array().map(f64::to_bits)
}

#[inline(never)]
fn scatters(out: &mut [i32], idx: usizex8, vals: i32x8, mask: mask32x8) {
    vals.scatter_select(out, mask.cast(), idx);
}

#[inline(never)]
fn pointers(base: *const u8, offs: usizex4) -> (usizex4, [u8; 4], [i8; 4]) {
    let p = Simd::<*const u8, 4>::splat(base).wrapping_add(offs);
    let addrs = p.expose_provenance();
    let q: Simd<*const u8, 4> = std::simd::ptr::with_exposed_provenance(addrs);
    let r: Simd<*const i8, 4> = q.cast();
    let back = unsafe { q.to_array().map(|x| *x) };
    let signed = unsafe { r.to_array().map(|x| *x) };
    (addrs - usizex4::splat(base as usize), back, signed)
}

#[inline(never)]
fn wide_pointers(base: *const u64, offs: usizex4) -> [u64; 4] {
    let p = Simd::<*const u64, 4>::splat(base).wrapping_add(offs);
    let m = bb(mask64x4::from_array([true, true, false, true]));
    unsafe { Simd::gather_select_ptr(p, m.cast(), u64x4::splat(5)) }.to_array()
}

fn main() {
    let data: Vec<u16> = (0..10).map(|i| bb(i * 1000 + 7)).collect();
    for idx in [[0usize, 9, 3, 100], [9, 9, 0, 1], [usize::MAX, 4, 10, 2]] {
        println!("gather {:?} {:?}", idx, gathers(&data, bb(usizex4::from_array(idx))));
    }
    let fs: Vec<f64> = (0..12).map(|i| bb(i as f64 * 1.25 - 3.0)).collect();
    println!("gather f64 {:x?}", gathers_wide(&fs, bb(usizex8::from_array([11, 0, 12, 5, 5, 100, 3, 7]))));

    let mut out = [0i32; 10];
    scatters(&mut out, bb(usizex8::from_array([0, 9, 3, 100, 3, 3, 5, 1])), bb(i32x8::from_array([1, 2, 3, 4, 5, 6, 7, 8])), bb(mask32x8::from_array([true; 8])));
    println!("scatter {:?}", out);
    scatters(&mut out, bb(usizex8::from_array([0, 1, 2, 3, 4, 5, 6, 7])), bb(i32x8::splat(-1)), bb(mask32x8::from_array([false, true, false, true, false, false, true, false])));
    println!("scatter masked {:?}", out);

    let bytes = [10u8, 20, 30, 250, 128, 7];
    println!("pointers {:?}", pointers(bytes.as_ptr(), bb(usizex4::from_array([0, 3, 4, 5]))));
    let words = [1u64, u64::MAX, 1 << 63, 42, 0xdead_beef];
    println!("wide pointers {:?}", wide_pointers(words.as_ptr(), bb(usizex4::from_array([4, 1, 1000, 2]))));
}
