// SSE2 to SSE4.2 intrinsics, and AVX, AVX2, FMA, BMI, AES and carry-less
// multiply where the flags enable them.
#include <immintrin.h>
#include "simd.h"

#define LOAD(p) _mm_loadu_si128((const __m128i *)(p))
#define LOAD2(p) _mm256_loadu_si256((const __m256i *)(p))

static NOINLINE void integers(__m128i a, __m128i b, int n) {
    __m128i c = _mm_cvtsi32_si128(n);
    DUMP(_mm_adds_epi8(a, b)); DUMP(_mm_subs_epu16(a, b)); DUMP(_mm_avg_epu8(a, b)); DUMP(_mm_avg_epu16(a, b)); DUMP(_mm_mulhi_epi16(a, b)); DUMP(_mm_mulhi_epu16(a, b));
    DUMP(_mm_madd_epi16(a, b)); DUMP(_mm_sad_epu8(a, b)); DUMP(_mm_mul_epu32(a, b)); DUMP(_mm_max_epu8(a, b)); DUMP(_mm_min_epi16(a, b)); DUMP(_mm_mullo_epi16(a, b));
    DUMP(_mm_packs_epi16(a, b)); DUMP(_mm_packs_epi32(a, b)); DUMP(_mm_packus_epi16(a, b)); DUMP(_mm_unpacklo_epi8(a, b)); DUMP(_mm_unpackhi_epi64(a, b));
    DUMP(_mm_sll_epi32(a, c)); DUMP(_mm_srl_epi64(a, c)); DUMP(_mm_sra_epi16(a, c)); DUMP(_mm_slli_epi32(a, 7)); DUMP(_mm_srli_epi16(a, 3)); DUMP(_mm_srai_epi32(a, 9));
    DUMP(_mm_slli_epi16(a, n)); DUMP(_mm_srai_epi16(a, n + 100)); DUMP(_mm_srli_epi32(a, n)); DUMP(_mm_srli_epi64(a, 64)); DUMP(_mm_slli_si128(a, 5)); DUMP(_mm_srli_si128(a, 11));
    DUMP(_mm_shuffle_epi32(a, 0x39)); DUMP(_mm_shufflelo_epi16(a, 0xB1)); DUMP(_mm_shufflehi_epi16(a, 0x1B)); DUMP(_mm_movemask_epi8(a)); DUMP(_mm_movemask_epi8(_mm_cmpeq_epi8(a, b)));
    DUMP(_mm_andnot_si128(a, b)); DUMP(_mm_cmpgt_epi32(a, b)); DUMP(_mm_extract_epi16(a, 5)); DUMP(_mm_insert_epi16(a, n, 2)); DUMP(_mm_cvtsi128_si64(a));
    DUMP(_mm_set_epi32(n, 2, 3, 4)); DUMP(_mm_set1_epi8(n)); DUMP(_mm_set1_epi64x(n)); DUMP(_mm_setr_epi16(1, 2, n, 4, 5, 6, 7, 8));
}

static NOINLINE void sse4(__m128i a, __m128i b) {
    DUMP(_mm_shuffle_epi8(a, b)); DUMP(_mm_alignr_epi8(a, b, 5)); DUMP(_mm_maddubs_epi16(a, b)); DUMP(_mm_mulhrs_epi16(a, b)); DUMP(_mm_sign_epi16(a, b)); DUMP(_mm_abs_epi8(a));
    DUMP(_mm_hadd_epi16(a, b)); DUMP(_mm_hsub_epi32(a, b)); DUMP(_mm_blendv_epi8(a, b, _mm_cmpgt_epi8(a, b))); DUMP(_mm_blend_epi16(a, b, 0x5A));
    DUMP(_mm_testz_si128(a, b)); DUMP(_mm_testc_si128(a, a)); DUMP(_mm_testnzc_si128(a, b)); DUMP(_mm_mullo_epi32(a, b)); DUMP(_mm_mul_epi32(a, b)); DUMP(_mm_packus_epi32(a, b));
    DUMP(_mm_cvtepu8_epi16(a)); DUMP(_mm_cvtepi16_epi32(a)); DUMP(_mm_cvtepi8_epi64(a)); DUMP(_mm_cvtepu32_epi64(a)); DUMP(_mm_cmpeq_epi64(a, b)); DUMP(_mm_cmpgt_epi64(a, b));
    DUMP(_mm_extract_epi8(a, 9)); DUMP(_mm_insert_epi32(a, 77, 3)); DUMP(_mm_minpos_epu16(a)); DUMP(_mm_mpsadbw_epu8(a, b, 5)); DUMP(_mm_max_epi8(a, b)); DUMP(_mm_min_epu32(a, b));
    DUMP(_mm_crc32_u8(1234, _mm_cvtsi128_si32(a))); DUMP(_mm_crc32_u64(99, _mm_cvtsi128_si64(b)));
}

static NOINLINE void floats(__m128 a, __m128 b, __m128d c, __m128d d) {
    DUMP(_mm_add_ss(a, b)); DUMP(_mm_div_ps(a, b)); DUMP(_mm_sqrt_ps(_mm_mul_ps(a, a))); DUMP(_mm_max_ps(a, b)); DUMP(_mm_min_sd(c, d)); DUMP(_mm_cmplt_ps(a, b)); DUMP(_mm_cmpunord_pd(c, d));
    DUMP(_mm_movemask_ps(a)); DUMP(_mm_movemask_pd(c)); DUMP(_mm_comilt_ss(a, b)); DUMP(_mm_ucomige_sd(c, d)); DUMP(_mm_cvtps_epi32(a)); DUMP(_mm_cvttps_epi32(a)); DUMP(_mm_cvtepi32_ps(_mm_castps_si128(b)));
    DUMP(_mm_cvtss_si32(a)); DUMP(_mm_cvttsd_si64(c)); DUMP(_mm_cvtps_pd(a)); DUMP(_mm_cvtpd_ps(c)); DUMP(_mm_cvtepi32_pd(_mm_castps_si128(a))); DUMP(_mm_shuffle_ps(a, b, 0x4E)); DUMP(_mm_shuffle_pd(c, d, 1));
    DUMP(_mm_unpacklo_ps(a, b)); DUMP(_mm_movehl_ps(a, b)); DUMP(_mm_hadd_ps(a, b)); DUMP(_mm_addsub_pd(c, d)); DUMP(_mm_dp_ps(a, b, 0xF3)); DUMP(_mm_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
    DUMP(_mm_floor_pd(c)); DUMP(_mm_blendv_ps(a, b, a)); DUMP(_mm_insert_ps(a, b, 0x9C)); DUMP(_mm_set1_pd(_mm_cvtsd_f64(d)));
}

#ifdef __AVX2__
static NOINLINE void integers2(__m256i a, __m256i b, int n) {
    __m128i c = _mm_cvtsi32_si128(n), l = _mm256_castsi256_si128(a);
    DUMP(_mm256_add_epi32(a, b)); DUMP(_mm256_adds_epu8(a, b)); DUMP(_mm256_avg_epu16(a, b)); DUMP(_mm256_madd_epi16(a, b)); DUMP(_mm256_maddubs_epi16(a, b)); DUMP(_mm256_sad_epu8(a, b)); DUMP(_mm256_mul_epu32(a, b));
    DUMP(_mm256_mulhi_epu16(a, b)); DUMP(_mm256_max_epi8(a, b)); DUMP(_mm256_min_epu32(a, b)); DUMP(_mm256_abs_epi16(a)); DUMP(_mm256_mullo_epi32(a, b)); DUMP(_mm256_packs_epi32(a, b)); DUMP(_mm256_packus_epi16(a, b));
    DUMP(_mm256_unpacklo_epi8(a, b)); DUMP(_mm256_unpackhi_epi16(a, b)); DUMP(_mm256_unpacklo_epi32(a, b)); DUMP(_mm256_unpackhi_epi64(a, b)); DUMP(_mm256_shuffle_epi8(a, b)); DUMP(_mm256_shuffle_epi32(a, 0x93));
    DUMP(_mm256_shufflehi_epi16(a, 0x4E)); DUMP(_mm256_alignr_epi8(a, b, 7)); DUMP(_mm256_permute2x128_si256(a, b, 0x31)); DUMP(_mm256_permute2x128_si256(a, b, 0x08)); DUMP(_mm256_permute4x64_epi64(a, 0x8D));
    DUMP(_mm256_permutevar8x32_epi32(a, b)); DUMP(_mm256_blend_epi32(a, b, 0x35)); DUMP(_mm256_blend_epi16(a, b, 0x35)); DUMP(_mm256_blendv_epi8(a, b, _mm256_cmpgt_epi8(a, b))); DUMP(_mm256_movemask_epi8(a));
    DUMP(_mm256_movemask_epi8(_mm256_cmpeq_epi8(a, b))); DUMP(_mm256_sll_epi32(a, c)); DUMP(_mm256_srli_epi64(a, 13)); DUMP(_mm256_slli_epi16(a, n)); DUMP(_mm256_srai_epi32(a, n)); DUMP(_mm256_sllv_epi32(a, _mm256_and_si256(b, _mm256_set1_epi32(63))));
    DUMP(_mm256_srlv_epi64(a, _mm256_set1_epi64x(n))); DUMP(_mm256_srav_epi32(a, b)); DUMP(_mm256_slli_si256(a, 3)); DUMP(_mm256_srli_si256(a, 9)); DUMP(_mm256_hadd_epi32(a, b)); DUMP(_mm256_sign_epi8(a, b));
    DUMP(_mm256_cvtepu8_epi16(l)); DUMP(_mm256_cvtepi16_epi64(l)); DUMP(_mm256_cvtepi32_epi64(l)); DUMP(_mm256_broadcastb_epi8(l)); DUMP(_mm256_broadcastsi128_si256(l)); DUMP(_mm256_extracti128_si256(a, 1));
    DUMP(_mm256_inserti128_si256(a, l, 1)); DUMP(_mm256_testz_si256(a, b)); DUMP(_mm256_testc_si256(a, a)); DUMP(_mm256_extract_epi32(a, 6)); DUMP(_mm256_set_epi64x(n, 2, 3, 4)); DUMP(_mm256_set1_epi16(n));
    DUMP(_mm256_setr_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, n)); DUMP(_mm256_zextsi128_si256(l)); DUMP(_mm256_mpsadbw_epu8(a, b, 0x2B));
    static int32_t to[8];
    memset(to, 0, sizeof to);
    _mm256_maskstore_epi32(to, b, a);
    dump("maskstore", to, sizeof to);
    DUMP(_mm256_maskload_epi64((const long long *)data, a));
}

static NOINLINE void floats2(__m256 a, __m256 b, __m256d c, __m256d d) {
    DUMP(_mm256_mul_ps(a, b)); DUMP(_mm256_div_pd(c, d)); DUMP(_mm256_max_ps(a, b)); DUMP(_mm256_cmp_ps(a, b, _CMP_LT_OQ)); DUMP(_mm256_cmp_pd(c, d, _CMP_NLE_UQ)); DUMP(_mm256_hadd_ps(a, b)); DUMP(_mm256_addsub_pd(c, d));
    DUMP(_mm256_movemask_ps(a)); DUMP(_mm256_movemask_pd(c)); DUMP(_mm256_blendv_ps(a, b, a)); DUMP(_mm256_permute_ps(a, 0x1B)); DUMP(_mm256_permute2f128_ps(a, b, 0x21)); DUMP(_mm256_shuffle_ps(a, b, 0x72)); DUMP(_mm256_unpackhi_pd(c, d));
    DUMP(_mm256_cvtps_epi32(a)); DUMP(_mm256_cvttpd_epi32(c)); DUMP(_mm256_cvtepi32_ps(_mm256_castps_si256(b))); DUMP(_mm256_cvtps_pd(_mm256_castps256_ps128(a))); DUMP(_mm256_cvtpd_ps(c)); DUMP(_mm256_cvtepi32_pd(_mm_castps_si128(_mm256_castps256_ps128(b))));
    DUMP(_mm256_round_ps(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC)); DUMP(_mm256_sqrt_pd(_mm256_mul_pd(c, c))); DUMP(_mm256_dp_ps(a, b, 0x7F)); DUMP(_mm256_permutevar8x32_ps(a, _mm256_castps_si256(b))); DUMP(_mm256_testz_ps(a, b));
    DUMP(_mm256_broadcast_ss((const float *)&a)); DUMP(_mm256_set1_ps(3.5f)); DUMP(_mm256_insertf128_ps(a, _mm256_extractf128_ps(b, 1), 0));
    DUMP(_mm256_fmadd_ps(a, b, a)); DUMP(_mm256_fnmsub_pd(c, d, c)); DUMP(_mm_fmadd_ps(_mm256_castps256_ps128(a), _mm256_castps256_ps128(b), _mm256_castps256_ps128(a))); DUMP(_mm256_fmaddsub_ps(a, b, b));
}

static NOINLINE void scalars(uint64_t a, uint64_t b) {
    DUMP(_bzhi_u64(a, b & 63)); DUMP(_pext_u64(a, b)); DUMP(_pdep_u32(a, b)); DUMP(_andn_u64(a, b)); DUMP(_blsr_u64(a)); DUMP(_bextr_u32(a, 5, 9)); DUMP(_tzcnt_u64(a)); DUMP(_lzcnt_u32(b)); DUMP(_mm_popcnt_u64(a));
}

static NOINLINE void crypto(__m128i a, __m128i b) {
    DUMP(_mm_aesenc_si128(a, b)); DUMP(_mm_aesdeclast_si128(a, b)); DUMP(_mm_aesimc_si128(a)); DUMP(_mm_aeskeygenassist_si128(a, 0x1B)); DUMP(_mm_clmulepi64_si128(a, b, 0x10));
}
#endif

int main(void) {
    for (int k = 0; k < 4; k++) {
        fill(k * 7919 + 1);
        for (int i = 0; i < 2; i++) {
            const unsigned char *p = data + 100 * i;
            integers(LOAD(p), LOAD(p + 16), k * 7);
            sse4(LOAD(p), LOAD(p + 16));
#ifdef __AVX2__
            integers2(LOAD2(p), LOAD2(p + 32), k * 7);
            scalars(*(const uint64_t *)p, *(const uint64_t *)(p + 8));
            crypto(LOAD(p), LOAD(p + 16));
#endif
        }
        __m128i a = _mm_srai_epi32(LOAD(data), 8), b = _mm_srai_epi32(LOAD(data + 16), 5);
        floats(_mm_mul_ps(_mm_cvtepi32_ps(a), _mm_set1_ps(0.001f)), _mm_mul_ps(_mm_cvtepi32_ps(b), _mm_set1_ps(0.0003f)), _mm_div_pd(_mm_cvtepi32_pd(a), _mm_set1_pd(77)), _mm_cvtepi32_pd(b));
#ifdef __AVX2__
        __m256i c = _mm256_srai_epi32(LOAD2(data), 8), d = _mm256_srai_epi32(LOAD2(data + 32), 5);
        floats2(_mm256_mul_ps(_mm256_cvtepi32_ps(c), _mm256_set1_ps(0.001f)), _mm256_mul_ps(_mm256_cvtepi32_ps(d), _mm256_set1_ps(0.0003f)),
                _mm256_div_pd(_mm256_cvtepi32_pd(_mm256_castsi256_si128(c)), _mm256_set1_pd(77)), _mm256_cvtepi32_pd(_mm256_castsi256_si128(d)));
#endif
    }
    return 0;
}
