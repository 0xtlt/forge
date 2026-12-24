//! End-to-end Rust `core::arch::x86_64` test covering all 16 AVX2 gather forms
//! (128- and 256-bit `vpgather{dd,dq,qd,qq}` and `vgather{dps,dpd,qps,qpd}`).
//! Compiles and runs with either Forge (native or `FORGE_NO_V256=1` fallback)
//! or LLVM; skips execution if the host CPU does not advertise AVX2.

use std::arch::x86_64::*;
use std::hint::black_box;

// All 16 masked gathers, parameterized over scale {1, 2, 4, 8}.
macro_rules! def_i32_gather {
    ($fn_name:ident, $intrinsic:ident, $in_ty:ty, $idx_ty:ty, $out_ty:ty, $ptr_ty:ty, $scale:literal) => {
        #[inline(never)]
        #[target_feature(enable = "avx2")]
        pub unsafe fn $fn_name(base: *const $ptr_ty, src: &$in_ty, idx: &$idx_ty, mask: &$in_ty) -> $out_ty {
            unsafe {
                let s = std::ptr::read_unaligned(src.as_ptr().cast());
                let i = std::ptr::read_unaligned(idx.as_ptr().cast());
                let m = std::ptr::read_unaligned(mask.as_ptr().cast());
                std::mem::transmute($intrinsic::<$scale>(s, base, i, m))
            }
        }
    };
}

macro_rules! def_all_scales {
    ($prefix:ident, $intrinsic:ident, $in_ty:ty, $idx_ty:ty, $out_ty:ty, $ptr_ty:ty) => {
        paste_scales!($prefix, $intrinsic, $in_ty, $idx_ty, $out_ty, $ptr_ty);
    };
}

macro_rules! paste_scales {
    ($prefix:ident, $intrinsic:ident, $in_ty:ty, $idx_ty:ty, $out_ty:ty, $ptr_ty:ty) => {
        mod $prefix {
            use super::*;
            def_i32_gather!(s1, $intrinsic, $in_ty, $idx_ty, $out_ty, $ptr_ty, 1);
            def_i32_gather!(s2, $intrinsic, $in_ty, $idx_ty, $out_ty, $ptr_ty, 2);
            def_i32_gather!(s4, $intrinsic, $in_ty, $idx_ty, $out_ty, $ptr_ty, 4);
            def_i32_gather!(s8, $intrinsic, $in_ty, $idx_ty, $out_ty, $ptr_ty, 8);
            pub fn all() -> [(isize, unsafe fn(*const $ptr_ty, &$in_ty, &$idx_ty, &$in_ty) -> $out_ty); 4] {
                [(1, s1), (2, s2), (4, s4), (8, s8)]
            }
        }
    };
}

// 1. vpgatherdd (128 / 256)
def_all_scales!(dd_128, _mm_mask_i32gather_epi32, [i32; 4], [i32; 4], [i32; 4], i32);
def_all_scales!(dd_256, _mm256_mask_i32gather_epi32, [i32; 8], [i32; 8], [i32; 8], i32);
// 2. vpgatherdq (128 / 256)
def_all_scales!(dq_128, _mm_mask_i32gather_epi64, [i64; 2], [i32; 4], [i64; 2], i64);
def_all_scales!(dq_256, _mm256_mask_i32gather_epi64, [i64; 4], [i32; 4], [i64; 4], i64);
// 3. vpgatherqd (128 / 256)
def_all_scales!(qd_128, _mm_mask_i64gather_epi32, [i32; 4], [i64; 2], [i32; 4], i32);
def_all_scales!(qd_256, _mm256_mask_i64gather_epi32, [i32; 4], [i64; 4], [i32; 4], i32);
// 4. vpgatherqq (128 / 256)
def_all_scales!(qq_128, _mm_mask_i64gather_epi64, [i64; 2], [i64; 2], [i64; 2], i64);
def_all_scales!(qq_256, _mm256_mask_i64gather_epi64, [i64; 4], [i64; 4], [i64; 4], i64);
// 5. vgatherdps (128 / 256)
def_all_scales!(dps_128, _mm_mask_i32gather_ps, [u32; 4], [i32; 4], [u32; 4], f32);
def_all_scales!(dps_256, _mm256_mask_i32gather_ps, [u32; 8], [i32; 8], [u32; 8], f32);
// 6. vgatherdpd (128 / 256)
def_all_scales!(dpd_128, _mm_mask_i32gather_pd, [u64; 2], [i32; 4], [u64; 2], f64);
def_all_scales!(dpd_256, _mm256_mask_i32gather_pd, [u64; 4], [i32; 4], [u64; 4], f64);
// 7. vgatherqps (128 / 256)
def_all_scales!(qps_128, _mm_mask_i64gather_ps, [u32; 4], [i64; 2], [u32; 4], f32);
def_all_scales!(qps_256, _mm256_mask_i64gather_ps, [u32; 4], [i64; 4], [u32; 4], f32);
// 8. vgatherqpd (128 / 256)
def_all_scales!(qpd_128, _mm_mask_i64gather_pd, [u64; 2], [i64; 2], [u64; 2], f64);
def_all_scales!(qpd_256, _mm256_mask_i64gather_pd, [u64; 4], [i64; 4], [u64; 4], f64);

// Aliasing check on mixed-width and 128-bit gathers (src == mask, or src == idx == mask).
#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn alias_dd_128(base: *const i32, shared: &[i32; 4]) -> ([i32; 4], [i32; 4]) {
    unsafe {
        let v = _mm_loadu_si128(shared.as_ptr().cast());
        let r = _mm_mask_i32gather_epi32::<4>(v, base, v, v);
        (std::mem::transmute(r), std::mem::transmute(v))
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn alias_qq_256(base: *const i64, shared: &[i64; 4]) -> ([i64; 4], [i64; 4]) {
    unsafe {
        let v = _mm256_loadu_si256(shared.as_ptr().cast());
        let r = _mm256_mask_i64gather_epi64::<8>(v, base, v, v);
        (std::mem::transmute(r), std::mem::transmute(v))
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn unmasked_qd_128(base: *const i32, idx: &[i64; 2]) -> [i32; 4] {
    unsafe {
        let i = _mm_loadu_si128(idx.as_ptr().cast());
        std::mem::transmute(_mm_i64gather_epi32::<4>(base, i))
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
#[target_feature(enable = "avx2")]
pub unsafe fn unmasked_qps_256(base: *const f32, idx: &[i64; 4]) -> [u32; 4] {
    unsafe {
        let i = _mm256_loadu_si256(idx.as_ptr().cast());
        std::mem::transmute(_mm256_i64gather_ps::<4>(base, i))
    }
}

#[inline]
unsafe fn load_i32(base: *const u8, byte_off: isize) -> i32 {
    unsafe { base.offset(byte_off).cast::<i32>().read_unaligned() }
}

#[inline]
unsafe fn load_i64(base: *const u8, byte_off: isize) -> i64 {
    unsafe { base.offset(byte_off).cast::<i64>().read_unaligned() }
}

#[cfg(target_os = "linux")]
fn guard_page_all_16() {
    use std::ffi::c_void;
    unsafe extern "C" {
        fn getpagesize() -> i32;
        fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
        fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
        fn munmap(addr: *mut c_void, len: usize) -> i32;
    }
    unsafe {
        let page = getpagesize() as usize;
        let mapping = mmap(std::ptr::null_mut(), 3 * page, 3, 0x22, -1, 0);
        assert_ne!(mapping.addr(), usize::MAX);
        assert_eq!(mprotect(mapping, page, 0), 0);
        assert_eq!(mprotect(mapping.byte_add(2 * page), page, 0), 0);
        let p = mapping.byte_add(page).cast::<u8>();
        let n32 = (page / 4) as i32;
        let n64 = (page / 8) as i64;
        p.cast::<i32>().write(0x1111_2222);
        p.cast::<i64>().offset(1).write(0x5555_6666_7777_8888u64 as i64);
        // Little-endian high half is 0x3333_4444 at `n32 - 1`, so both i32 and
        // i64 probes touch the final bytes before guard page 2 without colliding.
        p.cast::<i64>().offset(n64 as isize - 1).write(0x3333_4444_BBBB_CCCCu64 as i64);

        let guard = mapping.cast::<u8>();
        let m32_4 = [0, -1, i32::MAX, i32::MIN];
        let m32_8 = [1, -1, 0, i32::MIN, i32::MAX, -7, 2, 0];
        let m64_2 = [i64::MAX, i64::MIN];
        let m64_4 = [0, -1, i64::MAX, i64::MIN];

        // 128/256 d.d
        assert_eq!(
            dd_128::s4(p.cast(), black_box(&[10, 20, 30, 40]), black_box(&[-1, 0, n32, n32 - 1]), black_box(&m32_4)),
            [10, 0x1111_2222, 30, 0x3333_4444]
        );
        assert_eq!(
            dd_128::s4(guard.cast(), black_box(&[1, 2, 3, 4]), black_box(&[-1; 4]), black_box(&[0; 4])),
            [1, 2, 3, 4]
        );
        assert_eq!(
            dd_256::s4(
                p.cast(),
                black_box(&[1, 2, 3, 4, 5, 6, 7, 8]),
                black_box(&[-1, 0, n32, n32 - 1, -2, 0, n32 + 1, -5]),
                black_box(&m32_8)
            ),
            [1, 0x1111_2222, 3, 0x3333_4444, 5, 0x1111_2222, 7, 8]
        );
        // 128/256 d.q (lanes 2..4 of idx on 128-bit point into guard page and must be ignored!)
        assert_eq!(
            dq_128::s8(p.cast(), black_box(&[11, 22]), black_box(&[-1, n64 as i32 - 1, -99, n32 + 99]), black_box(&m64_2)),
            [11, 0x3333_4444_BBBB_CCCCu64 as i64]
        );
        assert_eq!(
            dq_256::s8(p.cast(), black_box(&[1, 2, 3, 4]), black_box(&[-1, 1, n64 as i32, n64 as i32 - 1]), black_box(&m64_4)),
            [1, 0x5555_6666_7777_8888u64 as i64, 3, 0x3333_4444_BBBB_CCCCu64 as i64]
        );
        // 128/256 q.d (128-bit must zero upper lanes 2..4 even with non-zero src and negative mask!)
        assert_eq!(
            qd_128::s4(p.cast(), black_box(&[7, 8, 99, 100]), black_box(&[-1, n32 as i64 - 1]), black_box(&[0, -1, -1, 0])),
            [7, 0x3333_4444, 0, 0]
        );
        assert_eq!(
            qd_256::s4(p.cast(), black_box(&[7, 8, 9, 10]), black_box(&[-1, 0, n32 as i64, n32 as i64 - 1]), black_box(&m32_4)),
            [7, 0x1111_2222, 9, 0x3333_4444]
        );
        // 128/256 q.q
        assert_eq!(
            qq_128::s8(p.cast(), black_box(&[11, 22]), black_box(&[-1, 1]), black_box(&m64_2)),
            [11, 0x5555_6666_7777_8888u64 as i64]
        );
        assert_eq!(
            qq_256::s8(p.cast(), black_box(&[1, 2, 3, 4]), black_box(&[-1, 1, n64, n64 - 1]), black_box(&m64_4)),
            [1, 0x5555_6666_7777_8888u64 as i64, 3, 0x3333_4444_BBBB_CCCCu64 as i64]
        );
        // 128/256 d.ps, d.pd, q.ps, q.pd (using -0.0 = 0x8000_0000 / 0x8000_0000_0000_0000 as active mask)
        let mf32_4 = [0x0000_0000u32, 0x8000_0000, 0x7FFF_FFFF, 0xFFC0_0001];
        let mf32_8 = [0u32, 0x8000_0000, 0x7F80_0001, 0x8000_0000, 0, 0x8000_0000, 0, 0];
        let mf64_2 = [0x0000_0000_0000_0000u64, 0x8000_0000_0000_0000];
        let mf64_4 = [0x7FF8_0000_0000_0000u64, 0x8000_0000_0000_0000, 0, 0xFFF8_0000_0000_0001];

        assert_eq!(
            dps_128::s4(p.cast(), black_box(&[1, 2, 3, 4]), black_box(&[-1, 0, n32, n32 - 1]), black_box(&mf32_4)),
            [1, 0x1111_2222, 3, 0x3333_4444]
        );
        assert_eq!(
            dps_256::s4(
                p.cast(),
                black_box(&[1, 2, 3, 4, 5, 6, 7, 8]),
                black_box(&[-1, 0, n32, n32 - 1, -2, 0, n32 + 1, -5]),
                black_box(&mf32_8)
            ),
            [1, 0x1111_2222, 3, 0x3333_4444, 5, 0x1111_2222, 7, 8]
        );
        assert_eq!(
            dpd_128::s8(p.cast(), black_box(&[11, 22]), black_box(&[-1, n64 as i32 - 1, -99, n32 + 99]), black_box(&mf64_2)),
            [11, 0x3333_4444_BBBB_CCCC]
        );
        assert_eq!(
            dpd_256::s8(p.cast(), black_box(&[1, 2, 3, 4]), black_box(&[-1, 1, n64 as i32, n64 as i32 - 1]), black_box(&mf64_4)),
            [1, 0x5555_6666_7777_8888, 3, 0x3333_4444_BBBB_CCCC]
        );
        assert_eq!(
            qps_128::s4(p.cast(), black_box(&[7, 8, 99, 100]), black_box(&[-1, n32 as i64 - 1]), black_box(&[0, 0x8000_0000, 0x8000_0000, 0])),
            [7, 0x3333_4444, 0, 0]
        );
        assert_eq!(
            qps_256::s4(p.cast(), black_box(&[7, 8, 9, 10]), black_box(&[-1, 0, n32 as i64, n32 as i64 - 1]), black_box(&mf32_4)),
            [7, 0x1111_2222, 9, 0x3333_4444]
        );
        assert_eq!(
            qpd_128::s8(p.cast(), black_box(&[11, 22]), black_box(&[-1, 1]), black_box(&mf64_2)),
            [11, 0x5555_6666_7777_8888]
        );
        assert_eq!(
            qpd_256::s8(p.cast(), black_box(&[1, 2, 3, 4]), black_box(&[-1, 1, n64, n64 - 1]), black_box(&mf64_4)),
            [1, 0x5555_6666_7777_8888, 3, 0x3333_4444_BBBB_CCCC]
        );

        assert_eq!(munmap(mapping, 3 * page), 0);
    }
}

fn main() {
    if !is_x86_feature_detected!("avx2") {
        println!("no avx2");
        return;
    }

    let mut data: [u8; 1024] = std::array::from_fn(|i| (i * 101 + (i >> 4)) as u8);
    // Inject sNaN / -0.0 / subnormal bit patterns into memory so FP bit-exactness is verified.
    for (k, bits) in [0x8000_0000u32, 0x7F80_0001, 0xFFC0_BEEF, 0x0000_0001].into_iter().enumerate() {
        data[512 + k * 4..512 + k * 4 + 4].copy_from_slice(&bits.to_le_bytes());
    }
    let base = unsafe { data.as_ptr().add(512) };

    // 1. dd_128 & dps_128 (4 lanes x 32-bit, i32 idx)
    let idx4_32 = [-13i32, 0, 7, 7];
    let src4_32 = [42i32, -11, 17, 1013];
    let src4_u32 = [0x8000_0000u32, 0x7F80_0001, 0xFFC0_1234, 0x0000_0003];
    for flags in 0..16u32 {
        let mask: [i32; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i32::MIN + i as i32 } else { i as i32 });
        let fmask: [u32; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000 } else { 0x7FFF_FFFF });
        for (scale, f) in dd_128::all() {
            let exp: [i32; 4] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i32(base, scale * idx4_32[i] as isize) } } else { src4_32[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_32), black_box(&idx4_32), black_box(&mask)) }, exp);
        }
        for (scale, f) in dps_128::all() {
            let exp: [u32; 4] = std::array::from_fn(|i| {
                if (fmask[i] as i32) < 0 { unsafe { load_i32(base, scale * idx4_32[i] as isize) as u32 } } else { src4_u32[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_u32), black_box(&idx4_32), black_box(&fmask)) }, exp);
        }
    }

    // 2. dd_256 & dps_256 (8 lanes x 32-bit, i32 idx)
    let idx8_32 = [-13i32, -1, 0, 9, 7, 9, -3, 16];
    let src8_32 = [42i32, 754, -11, 17, 6, 91, -9, 1013];
    let src8_u32: [u32; 8] = [0x8000_0000, 0x7F80_0001, 0xFFC0_1234, 0x0000_0001, 0x3F80_0000, 0xBF80_0000, 0x7F80_0000, 0xFF80_0000];
    for flags in [0u32, 0xFF, 0xAA, 0x55, 0x0F, 0xF0, 0x81, 0x3C, 0xC3] {
        let mask: [i32; 8] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i32::MIN + i as i32 } else { i as i32 });
        let fmask: [u32; 8] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000 } else { 0x7F80_0001 });
        for (scale, f) in dd_256::all() {
            let exp: [i32; 8] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i32(base, scale * idx8_32[i] as isize) } } else { src8_32[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src8_32), black_box(&idx8_32), black_box(&mask)) }, exp);
        }
        for (scale, f) in dps_256::all() {
            let exp: [u32; 8] = std::array::from_fn(|i| {
                if (fmask[i] as i32) < 0 { unsafe { load_i32(base, scale * idx8_32[i] as isize) as u32 } } else { src8_u32[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src8_u32), black_box(&idx8_32), black_box(&fmask)) }, exp);
        }
    }

    // 3. dq_128 & dpd_128 (2 lanes x 64-bit, i32x4 idx - only low 2 used)
    let src2_64 = [0x1111_2222_3333_4444i64, -0x5555_6666_7777_8888];
    let src2_u64 = [0x8000_0000_0000_0000u64, 0x7FF0_0000_0000_0001];
    let idx4_dq = [-9i32, 6, 999999, -999999];
    for flags in 0..4u32 {
        let mask: [i64; 2] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i64::MIN + i as i64 } else { i as i64 });
        let fmask: [u64; 2] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000_0000_0000 } else { 0x7FFF_FFFF_FFFF_FFFF });
        for (scale, f) in dq_128::all() {
            let exp: [i64; 2] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i64(base, scale * idx4_dq[i] as isize) } } else { src2_64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src2_64), black_box(&idx4_dq), black_box(&mask)) }, exp);
        }
        for (scale, f) in dpd_128::all() {
            let exp: [u64; 2] = std::array::from_fn(|i| {
                if (fmask[i] as i64) < 0 { unsafe { load_i64(base, scale * idx4_dq[i] as isize) as u64 } } else { src2_u64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src2_u64), black_box(&idx4_dq), black_box(&fmask)) }, exp);
        }
    }

    // 4. dq_256 & dpd_256 (4 lanes x 64-bit, i32x4 idx)
    let src4_64 = [111i64, -222, 333, -444];
    let src4_u64 = [0x8000_0000_0000_0000u64, 0x7FF0_0000_0000_0001, 0xFFF8_0000_0000_1234, 0x0000_0000_0000_0001];
    let idx4_dq256 = [-11i32, 0, 5, 5];
    for flags in 0..16u32 {
        let mask: [i64; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i64::MIN } else { i64::MAX });
        let fmask: [u64; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000_0000_0000 } else { 0 });
        for (scale, f) in dq_256::all() {
            let exp: [i64; 4] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i64(base, scale * idx4_dq256[i] as isize) } } else { src4_64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_64), black_box(&idx4_dq256), black_box(&mask)) }, exp);
        }
        for (scale, f) in dpd_256::all() {
            let exp: [u64; 4] = std::array::from_fn(|i| {
                if (fmask[i] as i64) < 0 { unsafe { load_i64(base, scale * idx4_dq256[i] as isize) as u64 } } else { src4_u64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_u64), black_box(&idx4_dq256), black_box(&fmask)) }, exp);
        }
    }

    // 5. qd_128 & qps_128 (2 active 32-bit lanes, lanes 2..4 ALWAYS zeroed, i64x2 idx)
    let idx2_64 = [-15i64, 3];
    for flags in 0..16u32 {
        let mask: [i32; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { -1 } else { 1 });
        let fmask: [u32; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000 } else { 0 });
        for (scale, f) in qd_128::all() {
            let exp = [
                if mask[0] < 0 { unsafe { load_i32(base, scale * idx2_64[0] as isize) } } else { src4_32[0] },
                if mask[1] < 0 { unsafe { load_i32(base, scale * idx2_64[1] as isize) } } else { src4_32[1] },
                0,
                0,
            ];
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_32), black_box(&idx2_64), black_box(&mask)) }, exp);
        }
        for (scale, f) in qps_128::all() {
            let exp = [
                if (fmask[0] as i32) < 0 { unsafe { load_i32(base, scale * idx2_64[0] as isize) as u32 } } else { src4_u32[0] },
                if (fmask[1] as i32) < 0 { unsafe { load_i32(base, scale * idx2_64[1] as isize) as u32 } } else { src4_u32[1] },
                0,
                0,
            ];
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_u32), black_box(&idx2_64), black_box(&fmask)) }, exp);
        }
    }

    // 6. qd_256 & qps_256 (4 x 32-bit lanes in xmm, i64x4 idx in ymm)
    let idx4_64 = [-17i64, 0, 8, 8];
    for flags in 0..16u32 {
        let mask: [i32; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i32::MIN } else { i32::MAX });
        let fmask: [u32; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000 } else { 0x7FFF_FFFF });
        for (scale, f) in qd_256::all() {
            let exp: [i32; 4] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i32(base, scale * idx4_64[i] as isize) } } else { src4_32[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_32), black_box(&idx4_64), black_box(&mask)) }, exp);
        }
        for (scale, f) in qps_256::all() {
            let exp: [u32; 4] = std::array::from_fn(|i| {
                if (fmask[i] as i32) < 0 { unsafe { load_i32(base, scale * idx4_64[i] as isize) as u32 } } else { src4_u32[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_u32), black_box(&idx4_64), black_box(&fmask)) }, exp);
        }
    }

    // 7. qq_128 & qpd_128 (2 x 64-bit lanes, i64x2 idx)
    for flags in 0..4u32 {
        let mask: [i64; 2] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i64::MIN } else { 0 });
        let fmask: [u64; 2] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000_0000_0000 } else { 0 });
        for (scale, f) in qq_128::all() {
            let exp: [i64; 2] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i64(base, scale * idx2_64[i] as isize) } } else { src2_64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src2_64), black_box(&idx2_64), black_box(&mask)) }, exp);
        }
        for (scale, f) in qpd_128::all() {
            let exp: [u64; 2] = std::array::from_fn(|i| {
                if (fmask[i] as i64) < 0 { unsafe { load_i64(base, scale * idx2_64[i] as isize) as u64 } } else { src2_u64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src2_u64), black_box(&idx2_64), black_box(&fmask)) }, exp);
        }
    }

    // 8. qq_256 & qpd_256 (4 x 64-bit lanes, i64x4 idx)
    for flags in 0..16u32 {
        let mask: [i64; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { i64::MIN + i as i64 } else { i as i64 });
        let fmask: [u64; 4] = std::array::from_fn(|i| if flags >> i & 1 != 0 { 0x8000_0000_0000_0000 } else { 0x7FF0_0000_0000_0001 });
        for (scale, f) in qq_256::all() {
            let exp: [i64; 4] = std::array::from_fn(|i| {
                if mask[i] < 0 { unsafe { load_i64(base, scale * idx4_64[i] as isize) } } else { src4_64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_64), black_box(&idx4_64), black_box(&mask)) }, exp);
        }
        for (scale, f) in qpd_256::all() {
            let exp: [u64; 4] = std::array::from_fn(|i| {
                if (fmask[i] as i64) < 0 { unsafe { load_i64(base, scale * idx4_64[i] as isize) as u64 } } else { src4_u64[i] }
            });
            assert_eq!(unsafe { f(black_box(base.cast()), black_box(&src4_u64), black_box(&idx4_64), black_box(&fmask)) }, exp);
        }
    }

    // Aliasing and unmasked checks.
    let s4 = [-7i32, 3, -1, 5];
    let (r4, kept4) = unsafe { alias_dd_128(base.cast(), black_box(&s4)) };
    assert_eq!(kept4, s4);
    assert_eq!(r4, s4.map(|i| if i < 0 { unsafe { load_i32(base, 4 * i as isize) } } else { i }));

    let s64 = [-5i64, 2, -1, 4];
    let (r64, kept64) = unsafe { alias_qq_256(base.cast(), black_box(&s64)) };
    assert_eq!(kept64, s64);
    assert_eq!(r64, s64.map(|i| if i < 0 { unsafe { load_i64(base, 8 * i as isize) } } else { i }));

    assert_eq!(
        unsafe { unmasked_qd_128(base.cast(), black_box(&idx2_64)) },
        [unsafe { load_i32(base, 4 * idx2_64[0] as isize) }, unsafe { load_i32(base, 4 * idx2_64[1] as isize) }, 0, 0]
    );
    assert_eq!(
        unsafe { unmasked_qps_256(base.cast(), black_box(&idx4_64)) },
        idx4_64.map(|i| unsafe { load_i32(base, 4 * i as isize) as u32 })
    );

    #[cfg(target_os = "linux")]
    guard_page_all_16();

    println!("all 16 gather forms passed");
}
