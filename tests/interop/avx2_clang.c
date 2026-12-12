#include <immintrin.h>
#include <stdint.h>

#define SYSV_ABI __attribute__((sysv_abi, noinline))
#define WIN64_ABI __attribute__((ms_abi, noinline))

/* ---- Platform default C ABI ---- */

__attribute__((noinline))
__m256 c_m256_fma(__m256 a, __m256 b, __m256 c) {
    return _mm256_fmadd_ps(a, b, c);
}

__attribute__((noinline))
__m256d c_m256d_mix(__m256d a, __m256d b) {
    return _mm256_addsub_pd(_mm256_mul_pd(a, b), _mm256_sub_pd(a, b));
}

__attribute__((noinline))
__m256i c_m256i_add(__m256i a, __m256i b) {
    return _mm256_add_epi32(a, b);
}

extern __m256 rust_m256_fma(__m256 a, __m256 b, __m256 c);
extern __m256d rust_m256d_mix(__m256d a, __m256d b);
extern __m256i rust_m256i_add(__m256i a, __m256i b);

__attribute__((noinline))
__m256 c_call_rust_m256(__m256 a, __m256 b, __m256 c) {
    __m256 r = rust_m256_fma(a, b, c);
    return _mm256_add_ps(r, a);
}

__attribute__((noinline))
__m256d c_call_rust_m256d(__m256d a, __m256d b) {
    __m256d r = rust_m256d_mix(a, b);
    return _mm256_add_pd(r, b);
}

__attribute__((noinline))
__m256i c_call_rust_m256i(__m256i a, __m256i b) {
    __m256i r = rust_m256i_add(a, b);
    return _mm256_add_epi32(r, _mm256_set1_epi32(7));
}

/* ---- Explicit SysV64 ABI (8 YMM regs + 2 spilled 32B-aligned stack args) ---- */

SYSV_ABI
__m256 c_sysv_10_m256(
    __m256 v0, __m256 v1, __m256 v2, __m256 v3,
    __m256 v4, __m256 v5, __m256 v6, __m256 v7,
    __m256 v8, __m256 v9, int64_t scale
) {
    __m256 s0 = _mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3));
    __m256 s1 = _mm256_add_ps(_mm256_add_ps(v4, v5), _mm256_add_ps(v6, v7));
    __m256 s2 = _mm256_add_ps(v8, v9);
    __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), s2);
    return _mm256_mul_ps(sum, _mm256_set1_ps((float)scale));
}

SYSV_ABI extern __m256 rust_sysv_10_m256(
    __m256 v0, __m256 v1, __m256 v2, __m256 v3,
    __m256 v4, __m256 v5, __m256 v6, __m256 v7,
    __m256 v8, __m256 v9, int64_t scale
);

SYSV_ABI
__m256 c_sysv_call_rust_10(
    __m256 v0, __m256 v1, __m256 v2, __m256 v3,
    __m256 v4, __m256 v5, __m256 v6, __m256 v7,
    __m256 v8, __m256 v9, int64_t scale
) {
    return rust_sysv_10_m256(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, scale);
}

/* ---- Explicit Win64 ABI (ms_abi: by-ref pointer args, YMM0 return) ---- */

WIN64_ABI
__m256 c_win64_m256(__m256 a, __m256 b, __m256 c, __m256 d, __m256 e) {
    __m256 ab = _mm256_fmadd_ps(a, b, c);
    return _mm256_add_ps(ab, _mm256_sub_ps(d, e));
}

WIN64_ABI
__m256d c_win64_m256d(__m256d a, __m256d b) {
    return _mm256_fmadd_pd(a, b, _mm256_set1_pd(3.5));
}

WIN64_ABI
__m256i c_win64_m256i(__m256i a, __m256i b) {
    return _mm256_add_epi32(a, b);
}

WIN64_ABI extern __m256 rust_win64_m256(__m256 a, __m256 b, __m256 c, __m256 d, __m256 e);
WIN64_ABI extern __m256d rust_win64_m256d(__m256d a, __m256d b);
WIN64_ABI extern __m256i rust_win64_m256i(__m256i a, __m256i b);

WIN64_ABI
__m256 c_win64_call_rust(__m256 a, __m256 b, __m256 c, __m256 d, __m256 e) {
    return rust_win64_m256(a, b, c, d, e);
}

WIN64_ABI
__m256d c_win64_call_rust_d(__m256d a, __m256d b) {
    return rust_win64_m256d(a, b);
}

WIN64_ABI
__m256i c_win64_call_rust_i(__m256i a, __m256i b) {
    return rust_win64_m256i(a, b);
}
