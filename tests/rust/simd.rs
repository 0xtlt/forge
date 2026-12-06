// SIMD semantics: portable SIMD (simd_* intrinsics) and core::arch NEON
// intrinsics as used by hashbrown/memchr. Output must match LLVM byte-for-byte.
#![feature(portable_simd, repr_simd, core_intrinsics)]
#![allow(internal_features)]
use std::hint::black_box as bb;
use std::simd::cmp::{SimdOrd, SimdPartialEq, SimdPartialOrd};
use std::simd::num::{SimdFloat, SimdInt, SimdUint};
use std::simd::{Select, StdFloat, f32x4, f64x2, i16x8, i32x2, i32x4, i64x2, i8x16, mask32x4, simd_swizzle, u16x8, u32x4, u64x2, u8x16, u8x8, Simd};

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn group_match(ctrl: &[u8; 8], h2: u8) -> u64 {
    // hashbrown's NEON Group::match_byte / match_empty_or_deleted.
    use std::arch::aarch64::*;
    unsafe {
        let g = vld1_u8(ctrl.as_ptr());
        let cmp = vceq_u8(g, vdup_n_u8(h2));
        let m = vget_lane_u64(vreinterpret_u64_u8(cmp), 0) & 0x8080_8080_8080_8080;
        let e = vget_lane_u64(vreinterpret_u64_u8(vcltz_s8(vreinterpret_s8_u8(g))), 0);
        m ^ e.rotate_left(3)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn neon_misc(a: &[u8; 16], b: &[u8; 16]) -> (u64, u32, u8) {
    use std::arch::aarch64::*;
    unsafe {
        let x = vld1q_u8(a.as_ptr());
        let y = vld1q_u8(b.as_ptr());
        let s = vaddq_u8(x, y);
        let mx = vmaxq_u8(x, y);
        let eq = vceqq_u8(x, y);
        let q = vreinterpretq_u64_u8(vorrq_u8(s, eq));
        let w = vaddq_u32(vreinterpretq_u32_u8(mx), vdupq_n_u32(7));
        (vgetq_lane_u64(q, 0) ^ vgetq_lane_u64(q, 1), vgetq_lane_u32(w, 3), vmaxvq_u8(x))
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
fn memchr_like(hay: &[u8; 32], needle: u8) -> (u64, u8, u32, i16, u64) {
    // memchr's NEON helpers: movemask via vshrn, any-set via vpmaxq.
    use std::arch::aarch64::*;
    unsafe {
        let n = vdupq_n_u8(needle);
        let c0 = vceqq_u8(vld1q_u8(hay.as_ptr()), n);
        let c1 = vceqq_u8(vld1q_u8(hay.as_ptr().add(16)), n);
        let asu16 = vreinterpretq_u16_u8(vandq_u8(c0, vdupq_n_u8(0xf0)));
        let mask = vget_lane_u64(vreinterpret_u64_u8(vshrn_n_u16(asu16, 4)), 0);
        let any = vgetq_lane_u64(vreinterpretq_u64_u8(vpmaxq_u8(c0, c1)), 0);
        let r16 = vgetq_lane_u64(vreinterpretq_u64_u8(vrev16q_u8(c1)), 1);
        let w = vld1q_u32(hay.as_ptr() as *const u32);
        let s = vld1q_s16(hay.as_ptr().add(8) as *const i16);
        (mask ^ any.rotate_left(7) ^ r16, vaddvq_u8(c0), vminvq_u32(w), vmaxvq_s16(s), vgetq_lane_u64(vreinterpretq_u64_u32(vpminq_u32(w, vdupq_n_u32(9))), 1))
    }
}

#[inline(never)]
fn saxpy(a: f32, x: &[f32x4], y: &mut [f32x4]) {
    let av = f32x4::splat(a);
    for (yi, xi) in y.iter_mut().zip(x) {
        *yi = av * *xi + *yi;
    }
}

fn show<T: std::fmt::Debug>(name: &str, v: T) {
    println!("{name}: {v:?}");
}

fn main() {
    let a = bb(i32x4::from_array([1, -2, i32::MIN, i32::MAX]));
    let b = bb(i32x4::from_array([7, 3, -1, 1]));
    show("add", a + b);
    show("sub", a - b);
    show("mul", a * b);
    show("and/or/xor", (a & b, a | b, a ^ b));
    show("shl/shr", (a << bb(i32x4::splat(3)), a >> bb(i32x4::from_array([0, 1, 31, 2]))));
    show("u shr", a.cast::<u32>() >> bb(u32x4::splat(4)));
    show("min/max", (a.simd_min(b), a.simd_max(b), a.cast::<u32>().simd_min(b.cast::<u32>())));
    show("cmp", (a.simd_lt(b).to_simd(), a.simd_eq(b).to_simd(), a.cast::<u32>().simd_ge(b.cast::<u32>()).to_simd()));
    show("neg/abs", (-a, a.abs()));
    show("reduce", (a.reduce_sum(), a.reduce_max(), a.reduce_min(), a.cast::<u32>().reduce_max(), a.reduce_and(), a.reduce_or(), a.reduce_xor()));
    let m: mask32x4 = a.simd_gt(b);
    show("select", (m.select(a, b), m.any(), m.all(), m.to_bitmask()));
    show("swizzle", simd_swizzle!(a, b, [7, 0, 2, 5]));
    show("rev", a.reverse());
    show("rot", a.rotate_elements_left::<1>());
    show("lanes", (a[0], a[3], { let mut c = a; c[2] = 99; c }));

    let f = bb(f64x2::from_array([1.5, -0.0]));
    let g = bb(f64x2::from_array([f64::NAN, 2.25]));
    show("fadd", (f + g, f - g, f * g, f / g));
    show("fminmax", (f.simd_min(g), f.simd_max(g)));
    show("fcmp", (f.simd_lt(g).to_simd(), f.simd_ne(g).to_simd(), f.is_nan().to_simd()));
    show("fround", (bb(f64x2::from_array([2.5, -3.7])).round(), bb(f64x2::from_array([2.5, -3.7])).floor(), bb(f64x2::from_array([2.5, -3.7])).ceil(), bb(f64x2::from_array([2.5, -3.7])).trunc(), bb(f64x2::from_array([2.0, 9.0])).sqrt(), (-f).abs()));
    show("fsum", (bb(f64x2::from_array([0.1, 0.2])).reduce_sum(), bb(f32x4::from_array([1e8, 1.0, -1e8, 1.0])).reduce_sum()));
    show("fconv", (bb(f64x2::from_array([1e30, -7.9])).cast::<i64>(), bb(f32x4::from_array([f32::NAN, -1.0, 3e9, 7.5])).cast::<u32>(), bb(i64x2::from_array([-3, 1 << 60])).cast::<f64>(), bb(u32x4::from_array([u32::MAX, 0, 1, 2])).cast::<f32>()));
    show("ffmin", bb(f32x4::from_array([3.0, f32::NAN, -1.0, 0.5])).reduce_min());

    let p = bb(u8x16::from_array([0, 1, 2, 250, 255, 128, 127, 3, 9, 8, 7, 6, 5, 4, 200, 100]));
    let q = bb(u8x16::splat(130));
    show("u8", (p + q, p.saturating_add(q), p.simd_lt(q).to_simd(), p.reduce_max(), p.reduce_min(), p.reduce_sum()));
    show("i8", (p.cast::<i8>().simd_lt(i8x16::splat(0)).to_simd(), p.cast::<i8>().reduce_min()));
    show("u16", (bb(u16x8::splat(65535)) + bb(u16x8::splat(2)), bb(i16x8::from_array([1, -2, 3, -4, 5, -6, 7, -8])).reduce_sum()));
    show("u64", (bb(u64x2::from_array([u64::MAX, 5])) * bb(u64x2::from_array([3, 7])), bb(u64x2::from_array([9, 5])).simd_max(bb(u64x2::from_array([3, 7])))));
    show("u8x8", (bb(u8x8::from_array([1, 2, 3, 4, 5, 6, 7, 8])) + bb(u8x8::splat(250)), bb(u8x8::from_array([1, 2, 3, 4, 5, 6, 7, 8])).reduce_max()));
    show("i32x2", (bb(i32x2::from_array([5, -6])) * bb(i32x2::splat(-3)), bb(i32x2::from_array([5, -6])).reduce_sum()));
    let wide: Simd<u8, 16> = simd_swizzle!(p, q, [0, 16, 1, 17, 2, 18, 3, 19, 15, 31, 14, 30, 13, 29, 12, 28]);
    show("zip", wide);

    #[cfg(target_arch = "aarch64")]
    {
        let ctrl = bb([0x80u8, 0x12, 0xff, 0x12, 0x05, 0x80, 0x12, 0x7f]);
        show("group", (group_match(&ctrl, 0x12), group_match(&ctrl, 0x80), group_match(&ctrl, 0x00)));
        let aa: [u8; 16] = std::array::from_fn(|i| (i * 37 + 5) as u8);
        let bbb: [u8; 16] = std::array::from_fn(|i| if i % 3 == 0 { (i * 37 + 5) as u8 } else { (i * 11) as u8 });
        show("neon", neon_misc(&aa, &bbb));
        let mut hay: [u8; 32] = std::array::from_fn(|i| (i * 7 + 3) as u8);
        hay[5] = b'x';
        hay[17] = b'x';
        hay[31] = b'x';
        show("memchr", (memchr_like(&hay, b'x'), memchr_like(&hay, 0)));
    }

    let x: Vec<f32x4> = (0..16).map(|i| f32x4::from_array([i as f32, 0.5, -1.0, i as f32 * 0.25])).collect();
    let mut y: Vec<f32x4> = (0..16).map(|i| f32x4::splat(i as f32)).collect();
    saxpy(bb(1.5), &x, &mut y);
    show("saxpy", y.iter().fold(f32x4::splat(0.0), |a, b| a + *b));

    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct I8x24([i8; 24]);

    #[repr(simd)]
    #[derive(Copy, Clone)]
    struct I8x256([i8; 256]);

    let a24: I8x24 = unsafe { std::mem::transmute(bb([1i8; 32])) };
    let b24: I8x24 = unsafe { std::mem::transmute(bb([2i8; 32])) };
    let mut c24 = [0i8; 32];
    for i in 0..24 {
        if i % 2 == 1 || i == 22 { c24[i] = -1; }
    }
    let c24: I8x24 = unsafe { std::mem::transmute(bb(c24)) };
    let mut slots24 = [[0xAAu8; 3]; 3];
    slots24[1] = unsafe { std::intrinsics::simd::simd_bitmask(c24) };
    let s24: I8x24 = unsafe { std::intrinsics::simd::simd_select_bitmask(bb([0x55u8, 0xaa, 0x0f]), a24, b24) };
    let s24_lanes: (i8, i8, i8) = unsafe {
        (
            std::intrinsics::simd::simd_extract(s24, 0),
            std::intrinsics::simd::simd_extract(s24, 20),
            std::intrinsics::simd::simd_extract(s24, 23),
        )
    };
    show("bitmask24", (slots24, s24_lanes));

    let mut c256 = [0i8; 256];
    for i in 0..256 {
        if i % 3 == 0 { c256[i] = -1; }
    }
    let c256: I8x256 = unsafe { std::mem::transmute(bb(c256)) };
    let bm256: [u8; 32] = unsafe { std::intrinsics::simd::simd_bitmask(c256) };
    let mut m256 = [0u8; 32];
    m256[0] = 0x01;
    m256[10] = 0x04;
    m256[31] = 0x80;
    let a256: I8x256 = unsafe { std::mem::transmute(bb([7i8; 256])) };
    let b256: I8x256 = unsafe { std::mem::transmute(bb([9i8; 256])) };
    let s256: [i8; 256] = unsafe { std::mem::transmute(std::intrinsics::simd::simd_select_bitmask(bb(m256), a256, b256)) };
    show("bitmask256", (bm256, s256[0], s256[82], s256[83], s256[255]));
}
