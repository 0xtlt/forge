// AVX / AVX2 masked loads and stores (`simd_masked_load` / `simd_masked_store`).
// Verifies lane values, zeroing of masked-off load lanes, untouched masked-off
// store lanes, unaligned pointers, null pointers with all-zero masks, and
// page-boundary guard-page safety (masked-off lanes never touch memory).
// Pass `native` to exercise Forge's lowering even when cpuid hides AVX/AVX2.
#[cfg(target_arch = "x86_64")]
mod x86 {
    use std::{arch::x86_64::*, hint::black_box, mem::transmute, ptr};

    fn mix(h: &mut u64, v: u64) {
        *h = (*h ^ v).wrapping_mul(0x0000_0100_0000_01b3).rotate_left(13);
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskload_ps256(p: *const f32, m: [i32; 8]) -> [u32; 8] {
        unsafe {
            let mask: __m256i = transmute(m);
            transmute(_mm256_maskload_ps(p, mask))
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskload_ps128(p: *const f32, m: [i32; 4]) -> [u32; 4] {
        unsafe {
            let mask: __m128i = transmute(m);
            transmute(_mm_maskload_ps(p, mask))
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskstore_ps256(p: *mut f32, m: [i32; 8], v: [f32; 8]) {
        unsafe {
            let mask: __m256i = transmute(m);
            let val: __m256 = transmute(v);
            _mm256_maskstore_ps(p, mask, val);
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskstore_ps128(p: *mut f32, m: [i32; 4], v: [f32; 4]) {
        unsafe {
            let mask: __m128i = transmute(m);
            let val: __m128 = transmute(v);
            _mm_maskstore_ps(p, mask, val);
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskload_pd256(p: *const f64, m: [i64; 4]) -> [u64; 4] {
        unsafe {
            let mask: __m256i = transmute(m);
            transmute(_mm256_maskload_pd(p, mask))
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskload_pd128(p: *const f64, m: [i64; 2]) -> [u64; 2] {
        unsafe {
            let mask: __m128i = transmute(m);
            transmute(_mm_maskload_pd(p, mask))
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskstore_pd256(p: *mut f64, m: [i64; 4], v: [f64; 4]) {
        unsafe {
            let mask: __m256i = transmute(m);
            let val: __m256d = transmute(v);
            _mm256_maskstore_pd(p, mask, val);
        }
    }

    #[target_feature(enable = "avx")]
    unsafe fn maskstore_pd128(p: *mut f64, m: [i64; 2], v: [f64; 2]) {
        unsafe {
            let mask: __m128i = transmute(m);
            let val: __m128d = transmute(v);
            _mm_maskstore_pd(p, mask, val);
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskload_i32x8(p: *const i32, m: [i32; 8]) -> [i32; 8] {
        unsafe {
            let mask: __m256i = transmute(m);
            transmute(_mm256_maskload_epi32(p, mask))
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskload_i32x4(p: *const i32, m: [i32; 4]) -> [i32; 4] {
        unsafe {
            let mask: __m128i = transmute(m);
            transmute(_mm_maskload_epi32(p, mask))
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskstore_i32x8(p: *mut i32, m: [i32; 8], v: [i32; 8]) {
        unsafe {
            let mask: __m256i = transmute(m);
            let val: __m256i = transmute(v);
            _mm256_maskstore_epi32(p, mask, val);
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskstore_i32x4(p: *mut i32, m: [i32; 4], v: [i32; 4]) {
        unsafe {
            let mask: __m128i = transmute(m);
            let val: __m128i = transmute(v);
            _mm_maskstore_epi32(p, mask, val);
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskload_i64x4(p: *const i64, m: [i64; 4]) -> [i64; 4] {
        unsafe {
            let mask: __m256i = transmute(m);
            transmute(_mm256_maskload_epi64(p, mask))
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskload_i64x2(p: *const i64, m: [i64; 2]) -> [i64; 2] {
        unsafe {
            let mask: __m128i = transmute(m);
            transmute(_mm_maskload_epi64(p, mask))
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskstore_i64x4(p: *mut i64, m: [i64; 4], v: [i64; 4]) {
        unsafe {
            let mask: __m256i = transmute(m);
            let val: __m256i = transmute(v);
            _mm256_maskstore_epi64(p, mask, val);
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn maskstore_i64x2(p: *mut i64, m: [i64; 2], v: [i64; 2]) {
        unsafe {
            let mask: __m128i = transmute(m);
            let val: __m128i = transmute(v);
            _mm_maskstore_epi64(p, mask, val);
        }
    }

    fn test_avx(hash: &mut u64) {
        let src_f32: [f32; 8] = [1.5, -2.25, 3.75, -0.0, 42.0, f32::INFINITY, -99.5, 0.125];
        let src_f64: [f64; 4] = [1.25, -3.5, f64::NEG_INFINITY, 1024.75];

        // All-zero mask (including non-zero low bits with sign bit = 0) on null pointers must not fault.
        let zero_masks_8: [[i32; 8]; 2] = [[0; 8], [0x7fff_ffff, 1, 42, 0x1234_5678, 0, 0x7000_0000, 7, 0x00ff_ffff]];
        for m in zero_masks_8 {
            let got = unsafe { maskload_ps256(black_box(ptr::null()), black_box(m)) };
            assert_eq!(got, [0u32; 8], "null maskload_ps256");
            unsafe { maskstore_ps256(black_box(ptr::null_mut()), black_box(m), black_box(src_f32)) };
        }
        let got = unsafe { maskload_ps128(black_box(ptr::null()), black_box([0, 1, 0x7fff_ffff, 0])) };
        assert_eq!(got, [0u32; 4], "null maskload_ps128");
        unsafe { maskstore_ps128(black_box(ptr::null_mut()), black_box([0, 1, 0x7fff_ffff, 0]), black_box([1.0; 4])) };

        let got = unsafe { maskload_pd256(black_box(ptr::null()), black_box([0, 1, i64::MAX, 0x5555])) };
        assert_eq!(got, [0u64; 4], "null maskload_pd256");
        unsafe { maskstore_pd256(black_box(ptr::null_mut()), black_box([0, 1, i64::MAX, 0]), black_box(src_f64)) };

        let got = unsafe { maskload_pd128(black_box(ptr::null()), black_box([0, i64::MAX])) };
        assert_eq!(got, [0u64; 2], "null maskload_pd128");
        unsafe { maskstore_pd128(black_box(ptr::null_mut()), black_box([0, i64::MAX]), black_box([1.0, 2.0])) };

        // Exhaustive bit patterns for 8-lane f32 (subset + single lanes + alternating + full).
        let patterns: [u8; 16] = [0x00, 0xff, 0x55, 0xaa, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x0f, 0xf0, 0x3c, 0xc3];
        for pat in patterns {
            let m8: [i32; 8] = std::array::from_fn(|i| {
                if (pat >> i) & 1 != 0 { i32::MIN | ((i as i32) * 17) } else { (i as i32) * 31 }
            });
            let got = unsafe { maskload_ps256(black_box(src_f32.as_ptr()), black_box(m8)) };
            let want: [u32; 8] = std::array::from_fn(|i| if m8[i] < 0 { src_f32[i].to_bits() } else { 0 });
            assert_eq!(got, want, "maskload_ps256 pat={pat:#x}");
            for w in got { mix(hash, w as u64); }

            let sentinel = [999.0f32; 8];
            let mut dst = sentinel;
            unsafe { maskstore_ps256(black_box(dst.as_mut_ptr()), black_box(m8), black_box(src_f32)) };
            let want_store: [u32; 8] = std::array::from_fn(|i| {
                if m8[i] < 0 { src_f32[i].to_bits() } else { sentinel[i].to_bits() }
            });
            assert_eq!(dst.map(f32::to_bits), want_store, "maskstore_ps256 pat={pat:#x}");
        }

        // Unaligned 256-bit and 128-bit float masked load/store.
        let mut raw = [0xA5u8; 40];
        for i in 0..8 {
            raw[1 + i * 4..1 + (i + 1) * 4].copy_from_slice(&src_f32[i].to_le_bytes());
        }
        let unaligned_ptr = unsafe { raw.as_ptr().add(1) as *const f32 };
        let m8 = [-1, 0, i32::MIN, 0x7fff_ffff, -1, -1, 0, i32::MIN];
        let got = unsafe { maskload_ps256(black_box(unaligned_ptr), black_box(m8)) };
        let want: [u32; 8] = std::array::from_fn(|i| if m8[i] < 0 { src_f32[i].to_bits() } else { 0 });
        assert_eq!(got, want, "unaligned maskload_ps256");

        let m4 = [i32::MIN, 0, -1, 0x7fff_ffff];
        let got4 = unsafe { maskload_ps128(black_box(unaligned_ptr), black_box(m4)) };
        let want4: [u32; 4] = std::array::from_fn(|i| if m4[i] < 0 { src_f32[i].to_bits() } else { 0 });
        assert_eq!(got4, want4, "unaligned maskload_ps128");

        let mut dst4 = [77.0f32; 4];
        unsafe { maskstore_ps128(black_box(dst4.as_mut_ptr()), black_box(m4), black_box([10.0, 20.0, 30.0, 40.0])) };
        assert_eq!(dst4.map(f32::to_bits), [10.0f32, 77.0, 30.0, 77.0].map(f32::to_bits), "maskstore_ps128");

        // f64 256-bit and 128-bit.
        let md4 = [i64::MIN, 0, -1, i64::MAX];
        let got_d4 = unsafe { maskload_pd256(black_box(src_f64.as_ptr()), black_box(md4)) };
        let want_d4: [u64; 4] = std::array::from_fn(|i| if md4[i] < 0 { src_f64[i].to_bits() } else { 0 });
        assert_eq!(got_d4, want_d4, "maskload_pd256");
        for w in got_d4 { mix(hash, w); }

        let mut dst_d4 = [88.5f64; 4];
        unsafe { maskstore_pd256(black_box(dst_d4.as_mut_ptr()), black_box(md4), black_box(src_f64)) };
        assert_eq!(dst_d4.map(f64::to_bits), [src_f64[0], 88.5, src_f64[2], 88.5].map(f64::to_bits), "maskstore_pd256");

        let md2 = [0x1234_5678, i64::MIN];
        let got_d2 = unsafe { maskload_pd128(black_box(src_f64.as_ptr()), black_box(md2)) };
        assert_eq!(got_d2, [0, src_f64[1].to_bits()], "maskload_pd128");

        let mut dst_d2 = [55.25f64; 2];
        unsafe { maskstore_pd128(black_box(dst_d2.as_mut_ptr()), black_box(md2), black_box([src_f64[0], src_f64[1]])) };
        assert_eq!(dst_d2.map(f64::to_bits), [55.25, src_f64[1]].map(f64::to_bits), "maskstore_pd128");
    }

    fn test_avx2(hash: &mut u64) {
        let src32: [i32; 8] = [10, -20, 30, -40, 50, -60, 70, -80];
        let src64: [i64; 4] = [0x1111_2222_3333_4444, -0x5555_6666_7777_8888, 99, -101];

        // Null pointers with inactive masks.
        assert_eq!(unsafe { maskload_i32x8(black_box(ptr::null()), black_box([0; 8])) }, [0; 8]);
        assert_eq!(unsafe { maskload_i32x4(black_box(ptr::null()), black_box([0; 4])) }, [0; 4]);
        assert_eq!(unsafe { maskload_i64x4(black_box(ptr::null()), black_box([0; 4])) }, [0; 4]);
        assert_eq!(unsafe { maskload_i64x2(black_box(ptr::null()), black_box([0; 2])) }, [0; 2]);
        unsafe {
            maskstore_i32x8(black_box(ptr::null_mut()), black_box([0; 8]), black_box(src32));
            maskstore_i32x4(black_box(ptr::null_mut()), black_box([0; 4]), black_box([1, 2, 3, 4]));
            maskstore_i64x4(black_box(ptr::null_mut()), black_box([0; 4]), black_box(src64));
            maskstore_i64x2(black_box(ptr::null_mut()), black_box([0; 2]), black_box([1, 2]));
        }

        let m8 = [-1, 0, i32::MIN, 0x7fff_ffff, 0, -1, i32::MIN, 0];
        let got8 = unsafe { maskload_i32x8(black_box(src32.as_ptr()), black_box(m8)) };
        let want8: [i32; 8] = std::array::from_fn(|i| if m8[i] < 0 { src32[i] } else { 0 });
        assert_eq!(got8, want8, "maskload_i32x8");
        for w in got8 { mix(hash, w as u32 as u64); }

        let mut dst8 = [0x7777_7777i32; 8];
        unsafe { maskstore_i32x8(black_box(dst8.as_mut_ptr()), black_box(m8), black_box(src32)) };
        assert_eq!(dst8, std::array::from_fn(|i| if m8[i] < 0 { src32[i] } else { 0x7777_7777 }), "maskstore_i32x8");

        let m4 = [0, -1, 0x7fff_ffff, i32::MIN];
        let got4 = unsafe { maskload_i32x4(black_box(src32.as_ptr()), black_box(m4)) };
        assert_eq!(got4, [0, src32[1], 0, src32[3]], "maskload_i32x4");

        let mut dst4 = [-999i32; 4];
        unsafe { maskstore_i32x4(black_box(dst4.as_mut_ptr()), black_box(m4), black_box([1, 2, 3, 4])) };
        assert_eq!(dst4, [-999, 2, -999, 4], "maskstore_i32x4");

        let mq4 = [i64::MIN, 0, i64::MAX, -1];
        let gotq4 = unsafe { maskload_i64x4(black_box(src64.as_ptr()), black_box(mq4)) };
        assert_eq!(gotq4, [src64[0], 0, 0, src64[3]], "maskload_i64x4");
        for w in gotq4 { mix(hash, w as u64); }

        let mut dstq4 = [12345i64; 4];
        unsafe { maskstore_i64x4(black_box(dstq4.as_mut_ptr()), black_box(mq4), black_box(src64)) };
        assert_eq!(dstq4, [src64[0], 12345, 12345, src64[3]], "maskstore_i64x4");

        let mq2 = [-1, 0];
        let gotq2 = unsafe { maskload_i64x2(black_box(src64.as_ptr()), black_box(mq2)) };
        assert_eq!(gotq2, [src64[0], 0], "maskload_i64x2");

        let mut dstq2 = [67890i64; 2];
        unsafe { maskstore_i64x2(black_box(dstq2.as_mut_ptr()), black_box(mq2), black_box([src64[0], src64[1]])) };
        assert_eq!(dstq2, [src64[0], 67890], "maskstore_i64x2");
    }

    #[cfg(unix)]
    fn test_guard_page(run_avx2: bool, hash: &mut u64) {
        use std::ffi::c_void;
        const PROT_NONE: i32 = 0;
        const PROT_READ: i32 = 1;
        const PROT_WRITE: i32 = 2;
        #[cfg(target_os = "macos")]
        const MAP_PRIVATE_ANON: i32 = 0x1002;
        #[cfg(not(target_os = "macos"))]
        const MAP_PRIVATE_ANON: i32 = 0x22;
        const MAP_FAILED: *mut c_void = !0usize as *mut c_void;

        unsafe extern "C" {
            fn mmap(addr: *mut c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut c_void;
            fn mprotect(addr: *mut c_void, len: usize, prot: i32) -> i32;
            fn munmap(addr: *mut c_void, len: usize) -> i32;
            fn sysconf(name: i32) -> i64;
        }
        #[cfg(target_os = "macos")]
        const SC_PAGESIZE: i32 = 29;
        #[cfg(not(target_os = "macos"))]
        const SC_PAGESIZE: i32 = 30;

        let page = unsafe { sysconf(SC_PAGESIZE) } as usize;
        assert!(page >= 4096);
        let mem = unsafe { mmap(ptr::null_mut(), page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE_ANON, -1, 0) };
        assert_ne!(mem, MAP_FAILED, "mmap failed");
        let guard = unsafe { (mem as *mut u8).add(page) };
        assert_eq!(unsafe { mprotect(guard as *mut c_void, page, PROT_NONE) }, 0, "mprotect failed");

        // Place pointer `k` f32s before the guard page: lanes 0..k are mapped, lanes k..8 are in PROT_NONE!
        for k in 0..=8usize {
            let base = unsafe { guard.sub(k * 4) as *mut f32 };
            for i in 0..k {
                unsafe { base.add(i).write((i + 1) as f32 * 3.5) };
            }
            let mask: [i32; 8] = std::array::from_fn(|i| if i < k { -1 } else { 0 });
            let got = unsafe { maskload_ps256(black_box(base as *const f32), black_box(mask)) };
            let want: [u32; 8] = std::array::from_fn(|i| if i < k { ((i + 1) as f32 * 3.5).to_bits() } else { 0 });
            assert_eq!(got, want, "guard page maskload_ps256 k={k}");
            for w in got { mix(hash, w as u64); }

            let vals: [f32; 8] = std::array::from_fn(|i| (i + 10) as f32 * -1.25);
            unsafe { maskstore_ps256(black_box(base), black_box(mask), black_box(vals)) };
            for i in 0..k {
                let stored = unsafe { base.add(i).read() };
                assert_eq!(stored.to_bits(), vals[i].to_bits(), "guard page maskstore_ps256 k={k} i={i}");
            }
        }

        // Also test at the start of the mapped page with a guard page before it?
        // Instead, test partial upper lanes in mapped page when base itself points into guard page?
        // No: test k f64s before guard page for 256-bit f64 & i64.
        for k in 0..=4usize {
            let base = unsafe { guard.sub(k * 8) as *mut f64 };
            for i in 0..k {
                unsafe { base.add(i).write((i + 1) as f64 * -7.25) };
            }
            let mask: [i64; 4] = std::array::from_fn(|i| if i < k { -1 } else { 0 });
            let got = unsafe { maskload_pd256(black_box(base as *const f64), black_box(mask)) };
            let want: [u64; 4] = std::array::from_fn(|i| if i < k { ((i + 1) as f64 * -7.25).to_bits() } else { 0 });
            assert_eq!(got, want, "guard page maskload_pd256 k={k}");

            if run_avx2 {
                let ibase = base as *mut i64;
                let ivals: [i64; 4] = [100, 200, 300, 400];
                unsafe { maskstore_i64x4(black_box(ibase), black_box(mask), black_box(ivals)) };
                let igot = unsafe { maskload_i64x4(black_box(ibase as *const i64), black_box(mask)) };
                let iwant: [i64; 4] = std::array::from_fn(|i| if i < k { ivals[i] } else { 0 });
                assert_eq!(igot, iwant, "guard page maskload/store_i64x4 k={k}");
            }
        }

        assert_eq!(unsafe { munmap(mem, page * 2) }, 0, "munmap failed");
    }

    pub fn run() {
        let native = std::env::args().any(|s| s == "native");
        let run_avx = is_x86_feature_detected!("avx") || native;
        let run_avx2 = is_x86_feature_detected!("avx2") || native;
        let mut hash = 0u64;
        if run_avx {
            test_avx(&mut hash);
            #[cfg(unix)]
            test_guard_page(run_avx2, &mut hash);
        }
        if run_avx2 {
            test_avx2(&mut hash);
        }
        println!("simd masked: {run_avx} {run_avx2} {hash:016x}");
    }
}

fn main() {
    #[cfg(target_arch = "x86_64")]
    x86::run();
}
