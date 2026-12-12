#![feature(simd_ffi)]
#![allow(clippy::too_many_arguments, improper_ctypes, improper_ctypes_definitions)]

use core::arch::x86_64::*;

unsafe extern "C" {
    fn c_m256_fma(a: __m256, b: __m256, c: __m256) -> __m256;
    fn c_m256d_mix(a: __m256d, b: __m256d) -> __m256d;
    fn c_m256i_add(a: __m256i, b: __m256i) -> __m256i;
    fn c_call_rust_m256(a: __m256, b: __m256, c: __m256) -> __m256;
    fn c_call_rust_m256d(a: __m256d, b: __m256d) -> __m256d;
    fn c_call_rust_m256i(a: __m256i, b: __m256i) -> __m256i;
}

#[cfg(not(target_os = "windows"))]
unsafe extern "sysv64" {
    fn c_sysv_10_m256(
        v0: __m256, v1: __m256, v2: __m256, v3: __m256,
        v4: __m256, v5: __m256, v6: __m256, v7: __m256,
        v8: __m256, v9: __m256, scale: i64,
    ) -> __m256;
    fn c_sysv_call_rust_10(
        v0: __m256, v1: __m256, v2: __m256, v3: __m256,
        v4: __m256, v5: __m256, v6: __m256, v7: __m256,
        v8: __m256, v9: __m256, scale: i64,
    ) -> __m256;
}

unsafe extern "win64" {
    fn c_win64_m256(a: __m256, b: __m256, c: __m256, d: __m256, e: __m256) -> __m256;
    fn c_win64_m256d(a: __m256d, b: __m256d) -> __m256d;
    fn c_win64_m256i(a: __m256i, b: __m256i) -> __m256i;
    fn c_win64_call_rust(a: __m256, b: __m256, c: __m256, d: __m256, e: __m256) -> __m256;
    fn c_win64_call_rust_d(a: __m256d, b: __m256d) -> __m256d;
    fn c_win64_call_rust_i(a: __m256i, b: __m256i) -> __m256i;
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn rust_m256_fma(a: __m256, b: __m256, c: __m256) -> __m256 {
    unsafe { _mm256_fmadd_ps(a, b, c) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn rust_m256d_mix(a: __m256d, b: __m256d) -> __m256d {
    unsafe { _mm256_addsub_pd(_mm256_mul_pd(a, b), _mm256_sub_pd(a, b)) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "C" fn rust_m256i_add(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_add_epi32(a, b) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "sysv64" fn rust_sysv_10_m256(
    v0: __m256, v1: __m256, v2: __m256, v3: __m256,
    v4: __m256, v5: __m256, v6: __m256, v7: __m256,
    v8: __m256, v9: __m256, scale: i64,
) -> __m256 {
    unsafe {
        let s0 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
        let s1 = _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7));
        let s2 = _mm256_add_ps(v8, v9);
        let sum = _mm256_add_ps(_mm256_add_ps(s0, s1), s2);
        _mm256_mul_ps(sum, _mm256_set1_ps(scale as f32))
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "win64" fn rust_win64_m256(a: __m256, b: __m256, c: __m256, d: __m256, e: __m256) -> __m256 {
    unsafe {
        let ab = _mm256_fmadd_ps(a, b, c);
        _mm256_add_ps(ab, _mm256_sub_ps(d, e))
    }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "win64" fn rust_win64_m256d(a: __m256d, b: __m256d) -> __m256d {
    unsafe { _mm256_fmadd_pd(a, b, _mm256_set1_pd(3.5)) }
}

#[unsafe(no_mangle)]
#[inline(never)]
pub extern "win64" fn rust_win64_m256i(a: __m256i, b: __m256i) -> __m256i {
    unsafe { _mm256_add_epi32(a, b) }
}

fn to_f32s(v: __m256) -> [f32; 8] {
    let mut out = [0.0f32; 8];
    unsafe { _mm256_storeu_ps(out.as_mut_ptr(), v) };
    out
}

fn to_f64s(v: __m256d) -> [f64; 4] {
    let mut out = [0.0f64; 4];
    unsafe { _mm256_storeu_pd(out.as_mut_ptr(), v) };
    out
}

fn to_i32s(v: __m256i) -> [i32; 8] {
    let mut out = [0i32; 8];
    unsafe { _mm256_storeu_si256(out.as_mut_ptr().cast(), v) };
    out
}

fn main() {
    unsafe {
        let a = _mm256_setr_ps(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0);
        let b = _mm256_setr_ps(2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0);
        let c = _mm256_setr_ps(0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5);
        let d = _mm256_setr_ps(10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0);
        let e = _mm256_setr_ps(1.0, 1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0);

        let da = _mm256_setr_pd(1.5, -2.5, 3.5, -4.5);
        let db = _mm256_setr_pd(4.0, 2.0, -2.0, 0.5);

        let ia = _mm256_setr_epi32(10, 20, 30, 40, 50, 60, 70, 80);
        let ib = _mm256_setr_epi32(1, -2, 3, -4, 5, -6, 7, -8);

        // 1. Default C ABI: Rust -> C and C -> Rust
        let r_c_ps = to_f32s(c_m256_fma(a, b, c));
        let r_rs_ps = to_f32s(rust_m256_fma(a, b, c));
        assert_eq!(r_c_ps, r_rs_ps);
        assert_eq!(to_f32s(c_call_rust_m256(a, b, c)), to_f32s(_mm256_add_ps(_mm256_fmadd_ps(a, b, c), a)));

        let r_c_pd = to_f64s(c_m256d_mix(da, db));
        let r_rs_pd = to_f64s(rust_m256d_mix(da, db));
        assert_eq!(r_c_pd, r_rs_pd);
        assert_eq!(to_f64s(c_call_rust_m256d(da, db)), to_f64s(_mm256_add_pd(rust_m256d_mix(da, db), db)));

        let r_c_i = to_i32s(c_m256i_add(ia, ib));
        let r_rs_i = to_i32s(rust_m256i_add(ia, ib));
        assert_eq!(r_c_i, r_rs_i);
        assert_eq!(to_i32s(c_call_rust_m256i(ia, ib)), [18, 25, 40, 43, 62, 61, 84, 79]);

        // 2. Explicit SysV64 ABI: 10 __m256 args (8 regs + 2 32B-aligned stack args)
        #[cfg(not(target_os = "windows"))]
        let sysv_val = {
            let v0 = _mm256_set1_ps(1.0);
            let v1 = _mm256_set1_ps(2.0);
            let v2 = _mm256_set1_ps(3.0);
            let v3 = _mm256_set1_ps(4.0);
            let v4 = _mm256_set1_ps(5.0);
            let v5 = _mm256_set1_ps(6.0);
            let v6 = _mm256_set1_ps(7.0);
            let v7 = _mm256_set1_ps(8.0);
            let v8 = _mm256_set1_ps(9.0);
            let v9 = _mm256_set1_ps(10.0);
            let sysv_c = to_f32s(c_sysv_10_m256(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, 3));
            let sysv_r = to_f32s(c_sysv_call_rust_10(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, 3));
            assert_eq!(sysv_c, [165.0; 8]);
            assert_eq!(sysv_r, [165.0; 8]);
            sysv_c[0]
        };
        #[cfg(target_os = "windows")]
        let sysv_val = 165.0f32;

        // 3. Explicit Win64 ABI (ms_abi): 5 __m256 args (4 reg ptrs + 1 stack ptr), YMM0 return
        let win_c = to_f32s(c_win64_m256(a, b, c, d, e));
        let win_r = to_f32s(c_win64_call_rust(a, b, c, d, e));
        assert_eq!(win_c, win_r);
        let win_cd = to_f64s(c_win64_m256d(da, db));
        let win_rd = to_f64s(c_win64_call_rust_d(da, db));
        assert_eq!(win_cd, win_rd);
        let win_ci = to_i32s(c_win64_m256i(ia, ib));
        let win_ri = to_i32s(c_win64_call_rust_i(ia, ib));
        assert_eq!(win_ci, win_ri);

        println!("avx2_clang_interop: OK c={r_c_ps:?} sysv={sysv_val} win={win_c:?}");
    }
}
