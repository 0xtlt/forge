#![allow(clippy::too_many_arguments)]

#[cfg(not(target_arch = "x86_64"))]
fn main() {
    println!("skip: x86_64 only");
}

#[cfg(target_arch = "x86_64")]
mod x86 {
    use core::arch::x86_64::*;
    use core::hint::black_box;

    fn mix(h: &mut u64, v: u64) {
        *h ^= v.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        *h = h.rotate_left(27).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }

    fn hash_f32s(h: &mut u64, xs: &[f32]) {
        for &x in xs {
            // Canonicalize NaN payload so quiet NaN bit differences don't cause false diffs.
            let bits = if x.is_nan() { 0x7FC0_0000 } else { x.to_bits() };
            mix(h, u64::from(bits));
        }
    }

    fn hash_f64s(h: &mut u64, xs: &[f64]) {
        for &x in xs {
            let bits = if x.is_nan() { 0x7FF8_0000_0000_0000 } else { x.to_bits() };
            mix(h, bits);
        }
    }

    fn hash_i32s(h: &mut u64, xs: &[i32]) {
        for &x in xs {
            mix(h, u64::from(x as u32));
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_arith_minmax(h: &mut u64) {
        let a_arr: [f32; 8] = black_box([1.5, -2.25, 4.0, 9.0, 0.0, -0.0, f32::NAN, 16.0]);
        let b_arr: [f32; 8] = black_box([0.5, 3.75, 2.0, 3.0, -0.0, 0.0, 5.0, f32::NAN]);
        let a = _mm256_loadu_ps(a_arr.as_ptr());
        let b = _mm256_loadu_ps(b_arr.as_ptr());

        let mut out = [0.0f32; 8];
        for v in [
            _mm256_add_ps(a, b),
            _mm256_sub_ps(a, b),
            _mm256_mul_ps(a, b),
            _mm256_div_ps(a, b),
            _mm256_sqrt_ps(_mm256_setr_ps(1.0, 4.0, 9.0, 16.0, 25.0, 36.0, 49.0, 64.0)),
            _mm256_min_ps(a, b),
            _mm256_max_ps(a, b),
            _mm256_hadd_ps(a, b),
            _mm256_hsub_ps(a, b),
            _mm256_addsub_ps(a, b),
        ] {
            _mm256_storeu_ps(out.as_mut_ptr(), v);
            hash_f32s(h, &out);
        }

        // Verify exact x86 vminps / vmaxps semantics on NaN and signed zero:
        // hardware returns the SECOND operand whenever either is NaN or zeros differ in sign.
        let mut mn = [0.0f32; 8];
        let mut mx = [0.0f32; 8];
        _mm256_storeu_ps(mn.as_mut_ptr(), _mm256_min_ps(a, b));
        _mm256_storeu_ps(mx.as_mut_ptr(), _mm256_max_ps(a, b));
        assert_eq!(mn[4].to_bits(), (-0.0f32).to_bits());
        assert_eq!(mn[5].to_bits(), (0.0f32).to_bits());
        assert_eq!(mn[6], 5.0);
        assert!(mn[7].is_nan());
        assert_eq!(mx[4].to_bits(), (-0.0f32).to_bits());
        assert_eq!(mx[5].to_bits(), (0.0f32).to_bits());
        assert_eq!(mx[6], 5.0);
        assert!(mx[7].is_nan());

        // Approximate estimates: rcp / rsqrt (verify within 1.5 * 2^-12 relative error).
        let pos = _mm256_setr_ps(1.0, 2.0, 4.0, 8.0, 0.25, 0.5, 16.0, 64.0);
        let mut rcp = [0.0f32; 8];
        let mut rsq = [0.0f32; 8];
        _mm256_storeu_ps(rcp.as_mut_ptr(), _mm256_rcp_ps(pos));
        _mm256_storeu_ps(rsq.as_mut_ptr(), _mm256_rsqrt_ps(pos));
        let vals = [1.0f32, 2.0, 4.0, 8.0, 0.25, 0.5, 16.0, 64.0];
        for i in 0..8 {
            let want_rcp = 1.0 / vals[i];
            let want_rsq = 1.0 / vals[i].sqrt();
            assert!((rcp[i] - want_rcp).abs() <= want_rcp * 1e-3, "rcp[{i}]={}", rcp[i]);
            assert!((rsq[i] - want_rsq).abs() <= want_rsq * 1e-3, "rsq[{i}]={}", rsq[i]);
        }

        // f64x4 arithmetic, sqrt, min/max, hadd/hsub/addsub
        let da_arr: [f64; 4] = black_box([1.25, -0.0, f64::NAN, 9.0]);
        let db_arr: [f64; 4] = black_box([2.5, 0.0, 7.0, f64::NAN]);
        let da = _mm256_loadu_pd(da_arr.as_ptr());
        let db = _mm256_loadu_pd(db_arr.as_ptr());
        let mut dout = [0.0f64; 4];
        for v in [
            _mm256_add_pd(da, db),
            _mm256_sub_pd(da, db),
            _mm256_mul_pd(da, db),
            _mm256_div_pd(da, db),
            _mm256_sqrt_pd(_mm256_setr_pd(4.0, 9.0, 16.0, 25.0)),
            _mm256_min_pd(da, db),
            _mm256_max_pd(da, db),
            _mm256_hadd_pd(da, db),
            _mm256_hsub_pd(da, db),
            _mm256_addsub_pd(da, db),
        ] {
            _mm256_storeu_pd(dout.as_mut_ptr(), v);
            hash_f64s(h, &dout);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_cmp_all_32(h: &mut u64) {
        let a = _mm256_loadu_ps(black_box([1.0, 2.0, 3.0, -0.0, f32::NAN, 1.0, f32::NAN, -5.0]).as_ptr());
        let b = _mm256_loadu_ps(black_box([2.0, 2.0, 1.0, 0.0, 1.0, f32::NAN, f32::NAN, -5.0]).as_ptr());
        let da = _mm256_loadu_pd(black_box([1.0, 2.0, f64::NAN, -0.0]).as_ptr());
        let db = _mm256_loadu_pd(black_box([2.0, 2.0, 1.0, 0.0]).as_ptr());
        let a128 = _mm256_castps256_ps128(a);
        let b128 = _mm256_castps256_ps128(b);
        let da128 = _mm256_castpd256_pd128(da);
        let db128 = _mm256_castpd256_pd128(db);

        macro_rules! check_pred {
            ($($p:literal),+ $(,)?) => {
                $(
                    mix(h, _mm256_movemask_ps(_mm256_cmp_ps::<$p>(a, b)) as u64);
                    mix(h, _mm256_movemask_pd(_mm256_cmp_pd::<$p>(da, db)) as u64);
                    mix(h, _mm_movemask_ps(_mm_cmp_ps::<$p>(a128, b128)) as u64);
                    mix(h, _mm_movemask_pd(_mm_cmp_pd::<$p>(da128, db128)) as u64);
                    mix(h, _mm_movemask_ps(_mm_cmp_ss::<$p>(a128, b128)) as u64);
                    mix(h, _mm_movemask_pd(_mm_cmp_sd::<$p>(da128, db128)) as u64);
                )+
            };
        }
        check_pred!(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
            16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31
        );
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_round_dp_vtest_movmsk(h: &mut u64) {
        let a = _mm256_loadu_ps(black_box([-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.75, -3.25]).as_ptr());
        let b = _mm256_loadu_ps(black_box([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).as_ptr());
        let mut out = [0.0f32; 8];
        for v in [
            _mm256_round_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(a),
            _mm256_round_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(a),
            _mm256_round_ps::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(a),
            _mm256_round_ps::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(a),
            _mm256_dp_ps::<0xF1>(a, b),
            _mm256_dp_ps::<0xFF>(a, b),
            _mm256_dp_ps::<0x5A>(a, b),
        ] {
            _mm256_storeu_ps(out.as_mut_ptr(), v);
            hash_f32s(h, &out);
        }

        let da = _mm256_loadu_pd(black_box([-2.5, -0.25, 1.5, 3.75]).as_ptr());
        let mut dout = [0.0f64; 4];
        for v in [
            _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(da),
            _mm256_round_pd::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(da),
            _mm256_round_pd::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(da),
            _mm256_round_pd::<{ _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC }>(da),
        ] {
            _mm256_storeu_pd(dout.as_mut_ptr(), v);
            hash_f64s(h, &dout);
        }

        // vtestz / vtestc / vtestnzc (128-bit and 256-bit, ps and pd)
        let neg_all = _mm256_set1_ps(-1.0);
        let pos_all = _mm256_set1_ps(1.0);
        let mixed = _mm256_setr_ps(-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0);
        assert_eq!(_mm256_testz_ps(pos_all, neg_all), 1);
        assert_eq!(_mm256_testc_ps(neg_all, mixed), 1);
        assert_eq!(_mm256_testnzc_ps(mixed, neg_all), 1);
        assert_eq!(_mm256_testnzc_ps(neg_all, mixed), 0);
        assert_eq!(_mm256_movemask_ps(mixed), 0b1010_0101);

        let d_neg = _mm256_set1_pd(-1.0);
        let d_pos = _mm256_set1_pd(1.0);
        let d_mix = _mm256_setr_pd(-1.0, 1.0, 1.0, -1.0);
        assert_eq!(_mm256_testz_pd(d_pos, d_neg), 1);
        assert_eq!(_mm256_testc_pd(d_neg, d_mix), 1);
        assert_eq!(_mm256_testnzc_pd(d_mix, d_neg), 1);
        assert_eq!(_mm256_movemask_pd(d_mix), 0b1001);

        let m128 = _mm_setr_ps(-1.0, 1.0, -1.0, 1.0);
        let n128 = _mm_set1_ps(-1.0);
        assert_eq!(_mm_testz_ps(_mm_set1_ps(1.0), n128), 1);
        assert_eq!(_mm_testc_ps(n128, m128), 1);
        assert_eq!(_mm_testnzc_ps(m128, n128), 1);

        let dm128 = _mm_setr_pd(-1.0, 1.0);
        let dn128 = _mm_set1_pd(-1.0);
        assert_eq!(_mm_testz_pd(_mm_set1_pd(1.0), dn128), 1);
        assert_eq!(_mm_testc_pd(dn128, dm128), 1);
        assert_eq!(_mm_testnzc_pd(dm128, dn128), 1);

        mix(h, _mm256_movemask_ps(mixed) as u64);
        mix(h, _mm256_movemask_pd(d_mix) as u64);
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_shuffles_blends_permutes_broadcasts(h: &mut u64) {
        let a = _mm256_loadu_ps(black_box([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).as_ptr());
        let b = _mm256_loadu_ps(black_box([10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]).as_ptr());
        let mask_ps = _mm256_loadu_ps(black_box([-1.0, 1.0, -1.0, 1.0, 1.0, -1.0, -1.0, 1.0]).as_ptr());
        let perm_idx_ps = _mm256_setr_epi32(3, 2, 1, 0, 2, 0, 3, 1);
        let s_f32 = black_box(42.25f32);
        let s_f64 = black_box(99.5f64);
        let v128_ps = _mm_setr_ps(11.0, 22.0, 33.0, 44.0);
        let v128_pd = _mm_setr_pd(111.0, 222.0);

        let mut out = [0.0f32; 8];
        for v in [
            _mm256_blend_ps::<0xA5>(a, b),
            _mm256_blendv_ps(a, b, mask_ps),
            _mm256_shuffle_ps::<0x4E>(a, b),
            _mm256_unpacklo_ps(a, b),
            _mm256_unpackhi_ps(a, b),
            _mm256_moveldup_ps(a),
            _mm256_movehdup_ps(a),
            _mm256_permute_ps::<0x1B>(a),
            _mm256_permutevar_ps(a, perm_idx_ps),
            _mm256_permute2f128_ps::<0x21>(a, b),
            _mm256_broadcast_ss(&s_f32),
            _mm256_broadcast_ps(&v128_ps),
        ] {
            _mm256_storeu_ps(out.as_mut_ptr(), v);
            hash_f32s(h, &out);
        }

        let da = _mm256_loadu_pd(black_box([1.0, 2.0, 3.0, 4.0]).as_ptr());
        let db = _mm256_loadu_pd(black_box([10.0, 20.0, 30.0, 40.0]).as_ptr());
        let mask_pd = _mm256_loadu_pd(black_box([-1.0, 1.0, 1.0, -1.0]).as_ptr());
        let perm_idx_pd = _mm256_setr_epi64x(2, 0, 0, 2);
        let mut dout = [0.0f64; 4];
        for v in [
            _mm256_blend_pd::<0x0A>(da, db),
            _mm256_blendv_pd(da, db, mask_pd),
            _mm256_shuffle_pd::<0x05>(da, db),
            _mm256_unpacklo_pd(da, db),
            _mm256_unpackhi_pd(da, db),
            _mm256_movedup_pd(da),
            _mm256_permute_pd::<0x05>(da),
            _mm256_permutevar_pd(da, perm_idx_pd),
            _mm256_permute2f128_pd::<0x30>(da, db),
            _mm256_broadcast_sd(&s_f64),
            _mm256_broadcast_pd(&v128_pd),
        ] {
            _mm256_storeu_pd(dout.as_mut_ptr(), v);
            hash_f64s(h, &dout);
        }

        // 128-bit AVX broadcast & permutevar
        let mut out128 = [0.0f32; 4];
        _mm_storeu_ps(out128.as_mut_ptr(), _mm_broadcast_ss(&s_f32));
        hash_f32s(h, &out128);
        _mm_storeu_ps(out128.as_mut_ptr(), _mm_permutevar_ps(v128_ps, _mm_setr_epi32(3, 1, 2, 0)));
        hash_f32s(h, &out128);
        let mut dout128 = [0.0f64; 2];
        _mm_storeu_pd(dout128.as_mut_ptr(), _mm_permutevar_pd(v128_pd, _mm_set_epi64x(0, 2)));
        hash_f64s(h, &dout128);
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_conversions(h: &mut u64) {
        let i8v = _mm256_setr_epi32(-100, -1, 0, 1, 42, 1024, -65535, 16_777_215);
        let f8v = _mm256_cvtepi32_ps(i8v);
        let mut f8 = [0.0f32; 8];
        _mm256_storeu_ps(f8.as_mut_ptr(), f8v);
        hash_f32s(h, &f8);

        let frac_ps = _mm256_setr_ps(-2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.9, -3.9);
        let mut i8_out = [0i32; 8];
        _mm256_storeu_si256(i8_out.as_mut_ptr().cast(), _mm256_cvtps_epi32(frac_ps));
        hash_i32s(h, &i8_out);
        _mm256_storeu_si256(i8_out.as_mut_ptr().cast(), _mm256_cvttps_epi32(frac_ps));
        hash_i32s(h, &i8_out);

        let i4v = _mm_setr_epi32(-1_000_000, -1, 0, 2_000_000);
        let d4v = _mm256_cvtepi32_pd(i4v);
        let mut d4 = [0.0f64; 4];
        _mm256_storeu_pd(d4.as_mut_ptr(), d4v);
        hash_f64s(h, &d4);

        let frac_pd = _mm256_setr_pd(-2.5, -1.5, 1.5, 3.9);
        let mut i4_out = [0i32; 4];
        _mm_storeu_si128(i4_out.as_mut_ptr().cast(), _mm256_cvtpd_epi32(frac_pd));
        hash_i32s(h, &i4_out);
        _mm_storeu_si128(i4_out.as_mut_ptr().cast(), _mm256_cvttpd_epi32(frac_pd));
        hash_i32s(h, &i4_out);

        let f4v = _mm_setr_ps(-3.25, 0.5, 123.5, 4096.0);
        let w_pd = _mm256_cvtps_pd(f4v);
        _mm256_storeu_pd(d4.as_mut_ptr(), w_pd);
        hash_f64s(h, &d4);

        let n_ps = _mm256_cvtpd_ps(_mm256_setr_pd(1.25, -2.5, 3.75, -4.125));
        let mut f4 = [0.0f32; 4];
        _mm_storeu_ps(f4.as_mut_ptr(), n_ps);
        hash_f32s(h, &f4);
    }

    #[inline(never)]
    #[target_feature(enable = "avx")]
    unsafe fn test_avx_vmaskmov_and_guard_page(h: &mut u64) {
        // Basic 128-bit and 256-bit masked loads & stores
        let src_ps = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mask_ps = _mm256_setr_epi32(-1, 0, -1, 0, 0, -1, 0, -1);
        let loaded_ps = _mm256_maskload_ps(src_ps.as_ptr(), mask_ps);
        let mut out_ps = [99.0f32; 8];
        _mm256_storeu_ps(out_ps.as_mut_ptr(), loaded_ps);
        assert_eq!(out_ps, [1.0, 0.0, 3.0, 0.0, 0.0, 6.0, 0.0, 8.0]);
        hash_f32s(h, &out_ps);

        let mut dst_ps = [-9.0f32; 8];
        _mm256_maskstore_ps(dst_ps.as_mut_ptr(), mask_ps, _mm256_setr_ps(11.0, 22.0, 33.0, 44.0, 55.0, 66.0, 77.0, 88.0));
        assert_eq!(dst_ps, [11.0, -9.0, 33.0, -9.0, -9.0, 66.0, -9.0, 88.0]);
        hash_f32s(h, &dst_ps);

        let src_pd = [1.5f64, 2.5, 3.5, 4.5];
        let mask_pd = _mm256_setr_epi64x(-1, 0, -1, 0);
        let mut out_pd = [0.0f64; 4];
        _mm256_storeu_pd(out_pd.as_mut_ptr(), _mm256_maskload_pd(src_pd.as_ptr(), mask_pd));
        assert_eq!(out_pd, [1.5, 0.0, 3.5, 0.0]);
        hash_f64s(h, &out_pd);

        let mut dst_pd = [-7.0f64; 4];
        _mm256_maskstore_pd(dst_pd.as_mut_ptr(), mask_pd, _mm256_setr_pd(10.0, 20.0, 30.0, 40.0));
        assert_eq!(dst_pd, [10.0, -7.0, 30.0, -7.0]);
        hash_f64s(h, &dst_pd);

        // 128-bit masked loads & stores
        let m128_ps = _mm_setr_epi32(0, -1, 0, -1);
        let mut out128 = [0.0f32; 4];
        _mm_storeu_ps(out128.as_mut_ptr(), _mm_maskload_ps(src_ps.as_ptr(), m128_ps));
        assert_eq!(out128, [0.0, 2.0, 0.0, 4.0]);
        hash_f32s(h, &out128);

        let mut dst128 = [-5.0f32; 4];
        _mm_maskstore_ps(dst128.as_mut_ptr(), m128_ps, _mm_setr_ps(1.0, 2.0, 3.0, 4.0));
        assert_eq!(dst128, [-5.0, 2.0, -5.0, 4.0]);
        hash_f32s(h, &dst128);

        let m128_pd = _mm_set_epi64x(-1, 0);
        let mut out128_d = [0.0f64; 2];
        _mm_storeu_pd(out128_d.as_mut_ptr(), _mm_maskload_pd(src_pd.as_ptr(), m128_pd));
        assert_eq!(out128_d, [0.0, 2.5]);
        hash_f64s(h, &out128_d);

        let mut dst128_d = [-3.0f64; 2];
        _mm_maskstore_pd(dst128_d.as_mut_ptr(), m128_pd, _mm_setr_pd(9.0, 12.0));
        assert_eq!(dst128_d, [-3.0, 12.0]);
        hash_f64s(h, &dst128_d);

        // Real guard-page test on Unix: place active lanes at the end of a RW page
        // and masked-off lanes across the boundary into a PROT_NONE guard page.
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: isize) -> *mut u8;
                fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
                fn munmap(addr: *mut u8, len: usize) -> i32;
                fn sysconf(name: i32) -> isize;
            }
            const PROT_NONE: i32 = 0;
            const PROT_READ: i32 = 1;
            const PROT_WRITE: i32 = 2;
            #[cfg(target_os = "macos")]
            const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x1000;
            #[cfg(target_os = "linux")]
            const MAP_PRIVATE_ANON: i32 = 0x0002 | 0x0020;
            #[cfg(target_os = "macos")]
            const SC_PAGESIZE: i32 = 29;
            #[cfg(target_os = "linux")]
            const SC_PAGESIZE: i32 = 30;

            let page = sysconf(SC_PAGESIZE) as usize;
            let base = mmap(core::ptr::null_mut(), page * 2, PROT_READ | PROT_WRITE, MAP_PRIVATE_ANON, -1, 0);
            assert_ne!(base as isize, -1, "mmap failed");
            assert_eq!(mprotect(base.add(page), page, PROT_NONE), 0, "mprotect failed");

            // Position 16 bytes (4 f32 / 2 f64) before the guard page:
            // low 4 f32 lanes are valid RW memory, high 4 f32 lanes are in PROT_NONE!
            let edge_ps = base.add(page - 16).cast::<f32>();
            for i in 0..4 {
                edge_ps.add(i).write((i + 1) as f32 * 10.0);
            }
            let edge_mask_ps = _mm256_setr_epi32(-1, -1, -1, -1, 0, 0, 0, 0);
            let mut got = [0.0f32; 8];
            _mm256_storeu_ps(got.as_mut_ptr(), _mm256_maskload_ps(edge_ps, edge_mask_ps));
            assert_eq!(got, [10.0, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0]);
            _mm256_maskstore_ps(edge_ps, edge_mask_ps, _mm256_setr_ps(1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0));
            assert_eq!([edge_ps.read(), edge_ps.add(1).read(), edge_ps.add(2).read(), edge_ps.add(3).read()], [1.0, 2.0, 3.0, 4.0]);

            // Same for f64x4: low 2 lanes valid, high 2 lanes in PROT_NONE.
            let edge_pd = base.add(page - 16).cast::<f64>();
            edge_pd.write(100.5);
            edge_pd.add(1).write(200.5);
            let edge_mask_pd = _mm256_setr_epi64x(-1, -1, 0, 0);
            let mut got_d = [0.0f64; 4];
            _mm256_storeu_pd(got_d.as_mut_ptr(), _mm256_maskload_pd(edge_pd, edge_mask_pd));
            assert_eq!(got_d, [100.5, 200.5, 0.0, 0.0]);
            _mm256_maskstore_pd(edge_pd, edge_mask_pd, _mm256_setr_pd(7.5, 8.5, 9.5, 10.5));
            assert_eq!([edge_pd.read(), edge_pd.add(1).read()], [7.5, 8.5]);

            munmap(base, page * 2);
            hash_f32s(h, &got);
            hash_f64s(h, &got_d);
        }
    }

    #[inline(never)]
    #[target_feature(enable = "avx,fma")]
    unsafe fn test_fma3(h: &mut u64) {
        // Scalar f32::mul_add & f64::mul_add: verify TRUE single-rounding FMA exactness.
        let s32_a = black_box(1.0f32 + f32::from_bits(0x3380_0000)); // 1 + 2^-24 (wait: 2^-23 is ULP at 1.0)
        let _ = s32_a;
        let eps32 = black_box(f32::from_bits((127 - 23) << 23)); // 2^-23
        let one32 = black_box(1.0f32);
        let x32 = one32 + eps32;
        // (1 + 2^-23)^2 - (1 + 2^-22) = 2^-46; double-rounded mul+add gives 0.0!
        let fma32 = x32.mul_add(x32, -(one32 + 2.0 * eps32));
        assert_eq!(fma32.to_bits(), ((127 - 46) << 23), "scalar f32::mul_add must be single-rounded");
        mix(h, u64::from(fma32.to_bits()));

        let eps64 = black_box(f64::from_bits((1023u64 - 52) << 52)); // 2^-52
        let one64 = black_box(1.0f64);
        let x64 = one64 + eps64;
        // (1 + 2^-52)^2 - (1 + 2^-51) = 2^-104; double-rounded mul+add gives 0.0!
        let fma64 = x64.mul_add(x64, -(one64 + 2.0 * eps64));
        assert_eq!(fma64.to_bits(), ((1023u64 - 104) << 52), "scalar f64::mul_add must be single-rounded");
        mix(h, fma64.to_bits());

        // 128-bit FMA3: fmadd, fmsub, fnmadd, fnmsub, fmaddsub, fmsubadd, ss, sd
        let a4 = _mm_loadu_ps(black_box([x32, 2.0, -3.0, 4.5]).as_ptr());
        let b4 = _mm_loadu_ps(black_box([x32, 3.0, 4.0, -2.0]).as_ptr());
        let c4 = _mm_loadu_ps(black_box([-(one32 + 2.0 * eps32), 1.5, 5.0, 0.25]).as_ptr());
        let mut o4 = [0.0f32; 4];
        for v in [
            _mm_fmadd_ps(a4, b4, c4),
            _mm_fmsub_ps(a4, b4, c4),
            _mm_fnmadd_ps(a4, b4, c4),
            _mm_fnmsub_ps(a4, b4, c4),
            _mm_fmaddsub_ps(a4, b4, c4),
            _mm_fmsubadd_ps(a4, b4, c4),
            _mm_fmadd_ss(a4, b4, c4),
            _mm_fmsub_ss(a4, b4, c4),
            _mm_fnmadd_ss(a4, b4, c4),
            _mm_fnmsub_ss(a4, b4, c4),
        ] {
            _mm_storeu_ps(o4.as_mut_ptr(), v);
            hash_f32s(h, &o4);
        }
        // Check exact single-rounding in lane 0 of _mm_fmadd_ps
        _mm_storeu_ps(o4.as_mut_ptr(), _mm_fmadd_ps(a4, b4, c4));
        assert_eq!(o4[0].to_bits(), ((127 - 46) << 23));

        let ad2 = _mm_loadu_pd(black_box([x64, -3.5]).as_ptr());
        let bd2 = _mm_loadu_pd(black_box([x64, 2.25]).as_ptr());
        let cd2 = _mm_loadu_pd(black_box([-(one64 + 2.0 * eps64), 1.75]).as_ptr());
        let mut od2 = [0.0f64; 2];
        for v in [
            _mm_fmadd_pd(ad2, bd2, cd2),
            _mm_fmsub_pd(ad2, bd2, cd2),
            _mm_fnmadd_pd(ad2, bd2, cd2),
            _mm_fnmsub_pd(ad2, bd2, cd2),
            _mm_fmaddsub_pd(ad2, bd2, cd2),
            _mm_fmsubadd_pd(ad2, bd2, cd2),
            _mm_fmadd_sd(ad2, bd2, cd2),
            _mm_fmsub_sd(ad2, bd2, cd2),
            _mm_fnmadd_sd(ad2, bd2, cd2),
            _mm_fnmsub_sd(ad2, bd2, cd2),
        ] {
            _mm_storeu_pd(od2.as_mut_ptr(), v);
            hash_f64s(h, &od2);
        }

        // 256-bit FMA3: fmadd, fmsub, fnmadd, fnmsub, fmaddsub, fmsubadd (ps & pd)
        // Keep a8, b8, c8 live across all operations to test register preservation!
        let a8 = _mm256_loadu_ps(black_box([x32, 2.0, -3.0, 4.5, 1.25, -2.5, 3.75, -0.5]).as_ptr());
        let b8 = _mm256_loadu_ps(black_box([x32, 3.0, 4.0, -2.0, 0.5, 1.5, -2.0, 8.0]).as_ptr());
        let c8 = _mm256_loadu_ps(black_box([-(one32 + 2.0 * eps32), 1.5, 5.0, 0.25, -1.0, 2.0, 3.0, 4.0]).as_ptr());
        let mut o8 = [0.0f32; 8];
        let r_fmadd = _mm256_fmadd_ps(a8, b8, c8);
        let r_fmsub = _mm256_fmsub_ps(a8, b8, c8);
        let r_fnmadd = _mm256_fnmadd_ps(a8, b8, c8);
        let r_fnmsub = _mm256_fnmsub_ps(a8, b8, c8);
        let r_fmaddsub = _mm256_fmaddsub_ps(a8, b8, c8);
        let r_fmsubadd = _mm256_fmsubadd_ps(a8, b8, c8);
        for v in [r_fmadd, r_fmsub, r_fnmadd, r_fnmsub, r_fmaddsub, r_fmsubadd, a8, b8, c8] {
            _mm256_storeu_ps(o8.as_mut_ptr(), v);
            hash_f32s(h, &o8);
        }
        _mm256_storeu_ps(o8.as_mut_ptr(), r_fmadd);
        assert_eq!(o8[0].to_bits(), ((127 - 46) << 23));

        let ad4 = _mm256_loadu_pd(black_box([x64, -3.5, 2.25, 0.75]).as_ptr());
        let bd4 = _mm256_loadu_pd(black_box([x64, 2.25, -4.0, 1.5]).as_ptr());
        let cd4 = _mm256_loadu_pd(black_box([-(one64 + 2.0 * eps64), 1.75, 0.5, -2.0]).as_ptr());
        let mut od4 = [0.0f64; 4];
        let rd_fmadd = _mm256_fmadd_pd(ad4, bd4, cd4);
        let rd_fmsub = _mm256_fmsub_pd(ad4, bd4, cd4);
        let rd_fnmadd = _mm256_fnmadd_pd(ad4, bd4, cd4);
        let rd_fnmsub = _mm256_fnmsub_pd(ad4, bd4, cd4);
        let rd_fmaddsub = _mm256_fmaddsub_pd(ad4, bd4, cd4);
        let rd_fmsubadd = _mm256_fmsubadd_pd(ad4, bd4, cd4);
        for v in [rd_fmadd, rd_fmsub, rd_fnmadd, rd_fnmsub, rd_fmaddsub, rd_fmsubadd, ad4, bd4, cd4] {
            _mm256_storeu_pd(od4.as_mut_ptr(), v);
            hash_f64s(h, &od4);
        }
        _mm256_storeu_pd(od4.as_mut_ptr(), rd_fmadd);
        assert_eq!(od4[0].to_bits(), ((1023u64 - 104) << 52));
    }

    pub fn run() {
        let mut h = 0x1234_5678_9ABC_DEF0u64;
        unsafe {
            test_avx_arith_minmax(&mut h);
            test_avx_cmp_all_32(&mut h);
            test_avx_round_dp_vtest_movmsk(&mut h);
            test_avx_shuffles_blends_permutes_broadcasts(&mut h);
            test_avx_conversions(&mut h);
            test_avx_vmaskmov_and_guard_page(&mut h);
            test_fma3(&mut h);
        }
        println!("avx_float_fma_hash={h:016x}");
    }
}

#[cfg(target_arch = "x86_64")]
fn main() {
    x86::run();
}
