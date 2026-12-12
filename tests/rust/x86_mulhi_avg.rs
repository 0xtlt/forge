// High halves of 16-bit products and unsigned rounded averages on x86-64
// (tests/run_x86_mulhi_avg.sh, #1249):
// * `_mm{,256,512}_mulhi_ep{i,u}16` and `_mm{,256,512}_avg_ep{u8,u16}`,
//   which rustc 1.99 and 1.100 build from `simd_cast`, `simd_mul`,
//   `simd_add` and `simd_shr` on lanes twice as wide, and later releases
//   from `llvm.x86.*` intrinsics;
// * the same chains written with the generic intrinsics, and chains that
//   look alike but compute something else (shift by 15, mixed or signed
//   operands, a product read twice), which must keep their own results.
// Every lane is checked against a scalar model, and the results are hashed
// for the comparison with LLVM. The `wrap_*` and `chain_*` functions are
// also disassembled by the script.
#![feature(core_intrinsics, repr_simd)]
#![allow(internal_features, non_camel_case_types, clippy::missing_safety_doc)]

use std::arch::x86_64::*;
use std::hint::black_box;
use std::intrinsics::simd::{simd_add, simd_cast, simd_mul, simd_shr};

struct H(u64);

impl H {
    fn bytes(&mut self, b: &[u8]) {
        for c in b.chunks(8) {
            let mut w = [0u8; 8];
            w[..c.len()].copy_from_slice(c);
            self.0 = (self.0 ^ u64::from_le_bytes(w)).wrapping_mul(0x100_0000_01b3).rotate_left(17);
        }
    }
}

// ------------------------------------------------------------- core::arch

macro_rules! wrap {
    ($name:ident, $feature:literal, $load:ident, $store:ident, $op:ident) => {
        #[unsafe(no_mangle)]
        #[inline(never)]
        #[target_feature(enable = $feature)]
        pub unsafe fn $name(out: *mut u8, a: *const u8, b: *const u8) {
            unsafe {
                let x = $load(a.cast());
                let y = $load(b.cast());
                $store(out.cast(), $op(x, y));
            }
        }
    };
}

wrap!(wrap_mulhi_epu16_128, "sse2", _mm_loadu_si128, _mm_storeu_si128, _mm_mulhi_epu16);
wrap!(wrap_mulhi_epi16_128, "sse2", _mm_loadu_si128, _mm_storeu_si128, _mm_mulhi_epi16);
wrap!(wrap_avg_epu8_128, "sse2", _mm_loadu_si128, _mm_storeu_si128, _mm_avg_epu8);
wrap!(wrap_avg_epu16_128, "sse2", _mm_loadu_si128, _mm_storeu_si128, _mm_avg_epu16);
wrap!(wrap_mulhi_epu16_256, "avx2", _mm256_loadu_si256, _mm256_storeu_si256, _mm256_mulhi_epu16);
wrap!(wrap_mulhi_epi16_256, "avx2", _mm256_loadu_si256, _mm256_storeu_si256, _mm256_mulhi_epi16);
wrap!(wrap_avg_epu8_256, "avx2", _mm256_loadu_si256, _mm256_storeu_si256, _mm256_avg_epu8);
wrap!(wrap_avg_epu16_256, "avx2", _mm256_loadu_si256, _mm256_storeu_si256, _mm256_avg_epu16);
wrap!(wrap_mulhi_epu16_512, "avx512bw", _mm512_loadu_si512, _mm512_storeu_si512, _mm512_mulhi_epu16);
wrap!(wrap_mulhi_epi16_512, "avx512bw", _mm512_loadu_si512, _mm512_storeu_si512, _mm512_mulhi_epi16);
wrap!(wrap_avg_epu8_512, "avx512bw", _mm512_loadu_si512, _mm512_storeu_si512, _mm512_avg_epu8);
wrap!(wrap_avg_epu16_512, "avx512bw", _mm512_loadu_si512, _mm512_storeu_si512, _mm512_avg_epu16);

// ------------------------------------------------------ generic intrinsics

#[repr(simd)]
#[derive(Copy, Clone)]
pub struct u16x16([u16; 16]);
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct i16x16([i16; 16]);
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct u32x16([u32; 16]);
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct i32x16([i32; 16]);
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct u8x16([u8; 16]);
#[repr(simd)]
#[derive(Copy, Clone)]
pub struct u16x16w([u16; 16]);

const U32_16: u32x16 = u32x16([16; 16]);
const U32_15: u32x16 = u32x16([15; 16]);
const I32_16: i32x16 = i32x16([16; 16]);
const I32_1: i32x16 = i32x16([1; 16]);
const U16_1: u16x16w = u16x16w([1; 16]);

macro_rules! chain {
    ($name:ident, $feature:literal, $in:ident, $out:ident, |$a:ident, $b:ident| $body:expr) => {
        #[unsafe(no_mangle)]
        #[inline(never)]
        #[target_feature(enable = $feature)]
        pub unsafe fn $name(out: *mut u8, a: *const u8, b: *const u8) {
            unsafe {
                let $a: $in = a.cast::<$in>().read_unaligned();
                let $b: $in = b.cast::<$in>().read_unaligned();
                let r: $out = $body;
                out.cast::<$out>().write_unaligned(r);
            }
        }
    };
}

// `pmulhuw`, `pmulhw` and `pavgb` from the generic intrinsics.
chain!(chain_mulhi_u16x16, "avx2", u16x16, u16x16, |a, b| {
    let (a, b): (u32x16, u32x16) = (simd_cast(a), simd_cast(b));
    simd_cast(simd_shr(simd_mul(a, b), U32_16))
});
chain!(chain_mulhi_i16x16, "avx2", i16x16, i16x16, |a, b| {
    let (a, b): (i32x16, i32x16) = (simd_cast(a), simd_cast(b));
    simd_cast(simd_shr(simd_mul(a, b), I32_16))
});
chain!(chain_avg_u8x16, "sse2", u8x16, u8x16, |a, b| {
    let (a, b): (u16x16w, u16x16w) = (simd_cast(a), simd_cast(b));
    simd_cast(simd_shr(simd_add(U16_1, simd_add(a, b)), U16_1))
});
// Look-alikes, none of them one instruction.
chain!(chain_shift15_u16x16, "avx2", u16x16, u16x16, |a, b| {
    let (a, b): (u32x16, u32x16) = (simd_cast(a), simd_cast(b));
    simd_cast(simd_shr(simd_mul(a, b), U32_15))
});
chain!(chain_mixed_u16x16, "avx2", u16x16, u16x16, |a, b| {
    let s: i16x16 = std::mem::transmute(b);
    let (a, b): (u32x16, u32x16) = (simd_cast(a), simd_cast(s));
    simd_cast(simd_shr(simd_mul(a, b), U32_16))
});
chain!(chain_signed_avg_i16x16, "avx2", i16x16, i16x16, |a, b| {
    let (a, b): (i32x16, i32x16) = (simd_cast(a), simd_cast(b));
    simd_cast(simd_shr(simd_add(simd_add(a, b), I32_1), I32_1))
});
chain!(chain_reused_u16x16, "avx2", u16x16, u16x16, |a, b| {
    let (a, b): (u32x16, u32x16) = (simd_cast(a), simd_cast(b));
    let p = simd_mul(a, b);
    let hi: u16x16 = simd_cast(simd_shr(p, U32_16));
    let lo: u16x16 = simd_cast(black_box(p));
    simd_add(hi, lo)
});

// ------------------------------------------------------------ scalar models

fn hi_u(a: u16, b: u16) -> u16 {
    ((a as u32 * b as u32) >> 16) as u16
}
fn hi_s(a: u16, b: u16) -> u16 {
    ((a as i16 as i32 * b as i16 as i32) >> 16) as u16
}
fn avg_u8(a: u8, b: u8) -> u8 {
    ((a as u16 + b as u16 + 1) >> 1) as u8
}
fn avg_u16(a: u16, b: u16) -> u16 {
    ((a as u32 + b as u32 + 1) >> 1) as u16
}
fn shift15(a: u16, b: u16) -> u16 {
    ((a as u32).wrapping_mul(b as u32) >> 15) as u16
}
fn mixed(a: u16, b: u16) -> u16 {
    ((a as u32).wrapping_mul(b as i16 as i32 as u32) >> 16) as u16
}
fn signed_avg(a: u16, b: u16) -> u16 {
    ((a as i16 as i32 + b as i16 as i32 + 1) >> 1) as u16
}
fn reused(a: u16, b: u16) -> u16 {
    let p = (a as u32).wrapping_mul(b as u32);
    ((p >> 16) as u16).wrapping_add(p as u16)
}

#[derive(Copy, Clone)]
enum Model {
    Words(fn(u16, u16) -> u16),
    Bytes(fn(u8, u8) -> u8),
}

type Kernel = unsafe fn(*mut u8, *const u8, *const u8);

fn check(name: &str, bytes: usize, f: Kernel, model: Model, inputs: &[([u8; 64], [u8; 64])], h: &mut H) {
    for (a, b) in inputs {
        let mut out = [0u8; 64];
        unsafe { black_box(f)(out.as_mut_ptr(), a.as_ptr(), b.as_ptr()) };
        for i in 0..bytes {
            let want = match model {
                Model::Bytes(m) => m(a[i], b[i]),
                Model::Words(m) => {
                    let w = i & !1;
                    let r = m(u16::from_le_bytes([a[w], a[w + 1]]), u16::from_le_bytes([b[w], b[w + 1]]));
                    r.to_le_bytes()[i & 1]
                }
            };
            assert_eq!(out[i], want, "{name}: byte {i} of {a:02x?} and {b:02x?}");
        }
        h.bytes(&out[..bytes]);
    }
}

fn main() {
    // Edge lanes in every pairing, then pseudo-random lanes.
    let words: [u16; 12] = [0, 1, 2, 0x7ffe, 0x7fff, 0x8000, 0x8001, 0xfffe, 0xffff, 0x00ff, 0xff00, 0x1234];
    let mut inputs = Vec::new();
    for (i, &x) in words.iter().enumerate() {
        let (mut a, mut b) = ([0u8; 64], [0u8; 64]);
        for lane in 0..32 {
            a[2 * lane..2 * lane + 2].copy_from_slice(&x.to_le_bytes());
            b[2 * lane..2 * lane + 2].copy_from_slice(&words[(i + lane) % words.len()].to_le_bytes());
        }
        inputs.push((a, b));
    }
    let mut s = 0x9e37_79b9_7f4a_7c15u64;
    let mut next = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        s
    };
    for _ in 0..64 {
        let (mut a, mut b) = ([0u8; 64], [0u8; 64]);
        for c in a.chunks_mut(8).chain(b.chunks_mut(8)) {
            c.copy_from_slice(&next().to_le_bytes());
        }
        inputs.push((a, b));
    }

    let avx2 = is_x86_feature_detected!("avx2");
    let avx512bw = is_x86_feature_detected!("avx512bw");
    let cases: [(&str, usize, bool, Kernel, Model); 19] = [
        ("_mm_mulhi_epu16", 16, true, wrap_mulhi_epu16_128, Model::Words(hi_u)),
        ("_mm_mulhi_epi16", 16, true, wrap_mulhi_epi16_128, Model::Words(hi_s)),
        ("_mm_avg_epu8", 16, true, wrap_avg_epu8_128, Model::Bytes(avg_u8)),
        ("_mm_avg_epu16", 16, true, wrap_avg_epu16_128, Model::Words(avg_u16)),
        ("_mm256_mulhi_epu16", 32, avx2, wrap_mulhi_epu16_256, Model::Words(hi_u)),
        ("_mm256_mulhi_epi16", 32, avx2, wrap_mulhi_epi16_256, Model::Words(hi_s)),
        ("_mm256_avg_epu8", 32, avx2, wrap_avg_epu8_256, Model::Bytes(avg_u8)),
        ("_mm256_avg_epu16", 32, avx2, wrap_avg_epu16_256, Model::Words(avg_u16)),
        ("_mm512_mulhi_epu16", 64, avx512bw, wrap_mulhi_epu16_512, Model::Words(hi_u)),
        ("_mm512_mulhi_epi16", 64, avx512bw, wrap_mulhi_epi16_512, Model::Words(hi_s)),
        ("_mm512_avg_epu8", 64, avx512bw, wrap_avg_epu8_512, Model::Bytes(avg_u8)),
        ("_mm512_avg_epu16", 64, avx512bw, wrap_avg_epu16_512, Model::Words(avg_u16)),
        ("chain_mulhi_u16x16", 32, avx2, chain_mulhi_u16x16, Model::Words(hi_u)),
        ("chain_mulhi_i16x16", 32, avx2, chain_mulhi_i16x16, Model::Words(hi_s)),
        ("chain_avg_u8x16", 16, true, chain_avg_u8x16, Model::Bytes(avg_u8)),
        ("chain_shift15_u16x16", 32, avx2, chain_shift15_u16x16, Model::Words(shift15)),
        ("chain_mixed_u16x16", 32, avx2, chain_mixed_u16x16, Model::Words(mixed)),
        ("chain_signed_avg_i16x16", 32, avx2, chain_signed_avg_i16x16, Model::Words(signed_avg)),
        ("chain_reused_u16x16", 32, avx2, chain_reused_u16x16, Model::Words(reused)),
    ];
    for (name, bytes, enabled, f, model) in cases {
        if !enabled {
            println!("{name}: skipped (no CPU support)");
            continue;
        }
        let mut h = H(0);
        check(name, bytes, f, model, &inputs, &mut h);
        println!("{name}: {} inputs, hash {:016x}", inputs.len(), h.0);
    }
}
