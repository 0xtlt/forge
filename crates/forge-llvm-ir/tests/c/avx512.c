// AVX-512 intrinsics next to what each does to one lane. `run` leaves the
// bytes of every result in `out`, from the intrinsics with AVX-512 and from
// the plain C without it.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))

unsigned char out[16384];
int used;
static NOINLINE void put(const void *p, int n) {
    memcpy(out + used, p, n);
    used += n;
}
#define PUT(x) do { __typeof__(x) t_ = (x); put(&t_, sizeof t_); } while (0)

#ifdef __AVX512F__
#include <immintrin.h>
// The vector `v`, or a vector whose lane `i` is `lane`.
#define LANES(t, n, v, lane) do { t r[n]; _mm512_storeu_si512(r, v); put(r, sizeof r); } while (0)
#define HALF(t, n, v, lane) do { t r[n]; _mm256_storeu_si256((__m256i *)r, v); put(r, sizeof r); } while (0)
#define QUARTER(t, n, v, lane) do { t r[n]; _mm_storeu_si128((__m128i *)r, v); put(r, sizeof r); } while (0)
// The mask `v`, or the one whose bit `i` is `bit`.
#define MASK(t, n, name, v, bit) t name = (v); PUT(name)
#define ONLY(x) x
#else
#define LANES(t, n, v, lane) do { t r[n]; for (int i = 0; i < n; i++) r[i] = (lane); put(r, sizeof r); } while (0)
#define HALF LANES
#define QUARTER LANES
#define MASK(t, n, name, v, bit) t name = 0; for (int i = 0; i < n; i++) name |= (t)((uint64_t)!!(bit) << i); PUT(name)
#define ONLY(x)
#endif

static uint32_t rol(uint32_t x, unsigned n) { return n % 32 ? x << n % 32 | x >> (32 - n % 32) : x; }
static uint64_t ror64(uint64_t x, unsigned n) { return n % 64 ? x >> n % 64 | x << (64 - n % 64) : x; }

static NOINLINE void words(const uint32_t *A, const uint32_t *B) {
    ONLY(__m512i a = _mm512_loadu_si512(A); __m512i b = _mm512_loadu_si512(B);)
    MASK(uint16_t, 16, m, _mm512_cmpgt_epu32_mask(a, b), A[i] > B[i]);
    MASK(uint16_t, 16, s, _mm512_cmplt_epi32_mask(a, b), (int32_t)A[i] < (int32_t)B[i]);
    MASK(uint16_t, 16, e, _mm512_mask_cmpeq_epi32_mask(m, a, b), (m >> i & 1) && A[i] == B[i]);
    MASK(uint16_t, 16, t, _mm512_test_epi32_mask(a, b), A[i] & B[i]);
    MASK(uint16_t, 16, k, _mm512_kxor(_mm512_kand(m, s), _mm512_knot(t)), ((m & s) ^ ~t) >> i & 1);
    MASK(uint16_t, 16, u, _mm512_kunpackb(m, s), (i < 8 ? s : m) >> i % 8 & 1);
    LANES(uint32_t, 16, _mm512_mask_add_epi32(a, m, a, b), m >> i & 1 ? A[i] + B[i] : A[i]);
    LANES(uint32_t, 16, _mm512_maskz_sub_epi32(k, a, b), k >> i & 1 ? A[i] - B[i] : 0);
    LANES(uint32_t, 16, _mm512_mask_blend_epi32(s, a, b), s >> i & 1 ? B[i] : A[i]);
    LANES(uint32_t, 16, _mm512_maskz_set1_epi32(0x1234, 77), 0x1234 >> i & 1 ? 77 : 0);
    LANES(uint32_t, 16, _mm512_ternarylogic_epi32(a, b, _mm512_set1_epi32(0x0f0f1234), 0x96), A[i] ^ B[i] ^ 0x0f0f1234);
    LANES(uint32_t, 16, _mm512_rol_epi32(a, 7), rol(A[i], 7));
    LANES(uint32_t, 16, _mm512_ror_epi32(a, 12), rol(A[i], 20));
    LANES(uint32_t, 16, _mm512_rolv_epi32(a, b), rol(A[i], B[i]));
    LANES(uint32_t, 16, _mm512_mask_ror_epi32(b, m, a, 8), m >> i & 1 ? rol(A[i], 24) : B[i]);
    LANES(uint32_t, 16, _mm512_min_epu32(a, b), A[i] < B[i] ? A[i] : B[i]);
    LANES(int32_t, 16, _mm512_max_epi32(a, b), (int32_t)A[i] > (int32_t)B[i] ? A[i] : B[i]);
    LANES(uint32_t, 16, _mm512_mullo_epi32(a, b), A[i] * B[i]);
    LANES(uint32_t, 16, _mm512_srlv_epi32(a, _mm512_and_si512(b, _mm512_set1_epi32(63))), (B[i] & 63) < 32 ? A[i] >> (B[i] & 63) : 0);
    LANES(int32_t, 16, _mm512_srai_epi32(a, 9), (int32_t)A[i] >> 9);
    LANES(uint32_t, 16, _mm512_andnot_si512(a, b), ~A[i] & B[i]);
    LANES(uint32_t, 16, _mm512_unpacklo_epi32(a, b), (i & 1 ? B : A)[(i & ~3) + (i >> 1 & 1)]);
    LANES(uint32_t, 16, _mm512_unpackhi_epi64(a, b), (i & 2 ? B : A)[i | 2]);
    LANES(uint32_t, 16, _mm512_shuffle_i32x4(a, b, 0x8d), (i < 8 ? A : B)[4 * (0x8d >> i / 4 * 2 & 3) + i % 4]);
    LANES(uint32_t, 16, _mm512_shuffle_epi32(a, 0x4b), A[(i & ~3) + (0x4b >> 2 * (i & 3) & 3)]);
    LANES(uint32_t, 16, _mm512_permutexvar_epi32(_mm512_and_si512(b, _mm512_set1_epi32(15)), a), A[B[i] & 15]);
    LANES(uint32_t, 16, _mm512_permutex2var_epi32(a, _mm512_srli_epi32(b, 27), b), (B[i] >> 31 ? B : A)[B[i] >> 27 & 15]);
    LANES(uint32_t, 16, _mm512_inserti64x4(a, _mm512_castsi512_si256(b), 1), i < 8 ? A[i] : B[i - 8]);
    HALF(uint32_t, 8, _mm512_extracti64x4_epi64(a, 1), A[i + 8]);
    QUARTER(uint32_t, 4, _mm512_extracti32x4_epi32(b, 2), B[i + 8]);
    HALF(uint16_t, 16, _mm512_cvtepi32_epi16(a), A[i]);
    QUARTER(uint8_t, 16, _mm512_cvtepi32_epi8(b), B[i]);
    LANES(uint32_t, 16, _mm512_cvtepu8_epi32(_mm_loadu_si128((const void *)A)), ((const uint8_t *)A)[i]);
    LANES(int32_t, 16, _mm512_cvtepi16_epi32(_mm256_loadu_si256((const void *)B)), ((const int16_t *)B)[i]);
    LANES(uint32_t, 16, _mm512_maskz_loadu_epi32(m, B), m >> i & 1 ? B[i] : 0);
    LANES(uint32_t, 16, _mm512_mask_loadu_epi32(a, s, B), s >> i & 1 ? B[i] : A[i]);
    uint32_t to[16];
    memcpy(to, A, sizeof to);
#ifdef __AVX512F__
    _mm512_mask_storeu_epi32(to, t, b);
#else
    for (int i = 0; i < 16; i++) if (t >> i & 1) to[i] = B[i];
#endif
    put(to, sizeof to);
    uint32_t sum = 0, or = 0;
#ifdef __AVX512F__
    sum = _mm512_reduce_add_epi32(a); or = _mm512_reduce_or_epi32(b);
#else
    for (int i = 0; i < 16; i++) { sum += A[i]; or |= B[i]; }
#endif
    PUT(sum); PUT(or); PUT(__builtin_popcount(m)); PUT((int)(m == 0xffff));
}

static NOINLINE void longs(const uint64_t *A, const uint64_t *B) {
    ONLY(__m512i a = _mm512_loadu_si512(A); __m512i b = _mm512_loadu_si512(B);)
    MASK(uint8_t, 8, m, _mm512_cmple_epu64_mask(a, b), A[i] <= B[i]);
    MASK(uint8_t, 8, n, _mm512_cmpneq_epi64_mask(a, _mm512_setzero_si512()), A[i] != 0);
    LANES(uint64_t, 8, _mm512_mask_mov_epi64(a, m, b), m >> i & 1 ? B[i] : A[i]);
    LANES(uint64_t, 8, _mm512_maskz_add_epi64(m ^ n, a, b), (m ^ n) >> i & 1 ? A[i] + B[i] : 0);
    LANES(uint64_t, 8, _mm512_ror_epi64(a, 24), ror64(A[i], 24));
    LANES(uint64_t, 8, _mm512_rorv_epi64(a, b), ror64(A[i], B[i]));
    LANES(uint64_t, 8, _mm512_mul_epu32(a, b), (A[i] & 0xffffffff) * (B[i] & 0xffffffff));
    LANES(uint64_t, 8, _mm512_permutex_epi64(a, 0x1e), A[(i & 4) + (0x1e >> 2 * (i & 3) & 3)]);
    LANES(uint64_t, 8, _mm512_permutexvar_epi64(_mm512_srli_epi64(b, 61), a), A[B[i] >> 61]);
    LANES(int64_t, 8, _mm512_srai_epi64(a, 40), (int64_t)A[i] >> 40);
    LANES(uint64_t, 8, _mm512_set1_epi64(A[3]), A[3]);
    LANES(uint64_t, 8, _mm512_alignr_epi64(a, b, 3), i + 3 < 8 ? B[i + 3] : A[i - 5]);
    HALF(uint32_t, 8, _mm512_cvtepi64_epi32(a), A[i]);
}

static NOINLINE void bytes(const uint8_t *A, const uint8_t *B) {
#if !defined __AVX512F__ || defined __AVX512BW__
    ONLY(__m512i a = _mm512_loadu_si512(A); __m512i b = _mm512_loadu_si512(B);)
    MASK(uint64_t, 64, m, _mm512_cmpgt_epi8_mask(a, b), (int8_t)A[i] > (int8_t)B[i]);
    MASK(uint64_t, 64, s, _mm512_movepi8_mask(a), A[i] >> 7);
    MASK(uint64_t, 64, d, _mm512_kunpackd(m, s), (i < 32 ? s : m) >> i % 32 & 1);
    MASK(uint32_t, 32, w, _mm512_kunpackw(m, s), (i < 16 ? s : m) >> i % 16 & 1);
    LANES(uint8_t, 64, _mm512_mask_add_epi8(b, m, a, b), m >> i & 1 ? A[i] + B[i] : B[i]);
    LANES(uint8_t, 64, _mm512_maskz_mov_epi8(m & s, a), (m & s) >> i & 1 ? A[i] : 0);
    LANES(uint8_t, 64, _mm512_shuffle_epi8(a, b), B[i] >> 7 ? 0 : A[(i & ~15) + (B[i] & 15)]);
    LANES(uint8_t, 64, _mm512_maskz_loadu_epi8(s, B), s >> i & 1 ? B[i] : 0);
    LANES(uint8_t, 64, _mm512_movm_epi8(m), m >> i & 1 ? 0xff : 0);
    LANES(uint8_t, 64, _mm512_max_epu8(a, b), A[i] > B[i] ? A[i] : B[i]);
    HALF(uint8_t, 32, _mm512_cvtepi16_epi8(a), A[2 * i]);
#else
    used += 16 + 12 + 6 * 64 + 32;
#endif
}

// The lane of `A` that is the `i`-th one of `m`, or -1.
static int nth(uint64_t m, int i) {
    for (int k = 0; k < 64; k++) if (m >> k & 1 && i-- == 0) return k;
    return -1;
}
static int before(uint64_t m, int i) { return __builtin_popcountll(m & ((uint64_t)1 << i) - 1); }

// Compress and expand: 32-bit and 64-bit lanes, then those of AVX512-VBMI2.
static NOINLINE void packs(const void *P, const void *Q) {
    const uint32_t *A = P, *B = Q;
    const uint64_t *C = P, *D = Q;
    ONLY(__m512i a = _mm512_loadu_si512(A); __m512i b = _mm512_loadu_si512(B);)
    MASK(uint16_t, 16, m, _mm512_cmpgt_epu32_mask(a, b), A[i] > B[i]);
    LANES(uint32_t, 16, _mm512_mask_compress_epi32(b, m, a), nth(m, i) >= 0 ? A[nth(m, i)] : B[i]);
    LANES(uint32_t, 16, _mm512_maskz_expand_epi32(m, a), m >> i & 1 ? A[before(m, i)] : 0);
    LANES(uint64_t, 8, _mm512_maskz_compress_epi64(m, a), nth(m & 255, i) >= 0 ? C[nth(m & 255, i)] : 0);
    LANES(uint64_t, 8, _mm512_mask_expand_epi64(b, m, a), m >> i & 1 ? C[before(m, i)] : D[i]);
#if !defined __AVX512F__ || defined __AVX512VBMI2__
    const uint8_t *E = P, *F = Q;
    const uint16_t *G = P, *H = Q;
    MASK(uint64_t, 64, n, _mm512_cmpgt_epu8_mask(a, b), E[i] > F[i]);
    LANES(uint8_t, 64, _mm512_maskz_compress_epi8(n, a), nth(n, i) >= 0 ? E[nth(n, i)] : 0);
    LANES(uint8_t, 64, _mm512_mask_compress_epi8(b, n, a), nth(n, i) >= 0 ? E[nth(n, i)] : F[i]);
    LANES(uint8_t, 64, _mm512_mask_expand_epi8(b, n, a), n >> i & 1 ? E[before(n, i)] : F[i]);
    LANES(uint16_t, 32, _mm512_maskz_compress_epi16(n, a), nth(n & 0xffffffff, i) >= 0 ? G[nth(n & 0xffffffff, i)] : 0);
    LANES(uint16_t, 32, _mm512_mask_expand_epi16(b, n, a), n >> i & 1 ? G[before(n, i)] : H[i]);
    HALF(uint8_t, 32, _mm256_maskz_compress_epi8(n, _mm512_castsi512_si256(a)), nth(n & 0xffffffff, i) >= 0 ? E[nth(n & 0xffffffff, i)] : 0);
    QUARTER(uint16_t, 8, _mm_maskz_expand_epi16(n, _mm512_castsi512_si128(a)), n >> i & 1 ? G[before(n, i)] : 0);
#else
    used += 8 + 5 * 64 + 32 + 16;
#endif
}

// 256- and 128-bit vectors with masks.
static NOINLINE void halves(const uint32_t *A, const uint32_t *B) {
#if !defined __AVX512F__ || defined __AVX512VL__
    ONLY(__m256i a = _mm256_loadu_si256((const void *)A); __m256i b = _mm256_loadu_si256((const void *)B);)
    ONLY(__m128i c = _mm256_castsi256_si128(a); __m128i d = _mm256_castsi256_si128(b);)
    MASK(uint8_t, 8, m, _mm256_cmpgt_epu32_mask(a, b), A[i] > B[i]);
    MASK(uint8_t, 4, n, _mm_cmplt_epi32_mask(c, d), (int32_t)A[i] < (int32_t)B[i]);
    HALF(uint32_t, 8, _mm256_mask_xor_epi32(b, m, a, b), m >> i & 1 ? A[i] ^ B[i] : B[i]);
    HALF(uint32_t, 8, _mm256_ternarylogic_epi32(a, b, a, 0xca), (A[i] & B[i]) | (~A[i] & A[i]));
    HALF(uint32_t, 8, _mm256_ror_epi32(a, 16), rol(A[i], 16));
    HALF(uint32_t, 8, _mm256_maskz_loadu_epi32(m, B), m >> i & 1 ? B[i] : 0);
    HALF(uint32_t, 8, _mm256_permutex2var_epi32(a, _mm256_srli_epi32(b, 28), b), (B[i] >> 31 ? B : A)[B[i] >> 28 & 7]);
    QUARTER(uint32_t, 4, _mm_mask_add_epi32(c, n, c, d), n >> i & 1 ? A[i] + B[i] : A[i]);
    QUARTER(uint32_t, 4, _mm_ror_epi32(c, 7), rol(A[i], 25));
    QUARTER(uint16_t, 8, _mm256_cvtepi32_epi16(b), B[i]);
#else
    used += 2 + 5 * 32 + 3 * 16;
#endif
}

void run(void) {
    static uint32_t in[160];
    uint32_t s = 99;
    for (int i = 0; i < 160; i++) {
        s = s * 1103515245 + 12345;
        in[i] = s ^ s >> 15;
        if (i % 11 == 3) in[i] = i & 16 ? 0x80000000 : 0;
        if (i % 13 == 5 && i >= 16) in[i] = in[i - 16];
    }
    for (int i = 0; i < 3; i++) {
        const uint32_t *p = in + 32 * i;
        words(p, p + 16); longs((const uint64_t *)p, (const uint64_t *)(p + 16));
        bytes((const uint8_t *)p, (const uint8_t *)(p + 16)); halves(p, p + 16);
        packs(p, p + 16);
    }
}

#ifndef NO_MAIN
int main(void) {
    run();
    for (int i = 0; i < used; i++) printf("%02x%s", out[i], i % 32 == 31 ? "\n" : "");
    printf("\n%d\n", used);
}
#endif
