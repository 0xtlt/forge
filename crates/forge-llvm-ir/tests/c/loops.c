// Array loops. Each kernel runs on disjoint, touching, overlapping and equal
// arrays, with lengths on both sides of every vector width, and one hash of
// the results and of all the memory around them is printed per kernel.
//
// `v_*` must have vector code at -O2 and -O3 (`c_loops_are_vectorized`),
// `a_*` on AArch64,
// `r_*` (`restrict`) vector code without a test for overlap, and `s_*` none:
// each of their iterations reads what the one before wrote.
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))

// d[i] = expr, indexed by an I.
#define MAP(name, T, I, expr) \
    NOINLINE void name(T *d, const T *a, const T *b, I n) { for (I i = 0; i < n; i++) d[i] = (T)(expr); }
// Over a[i] and b[i] (and the argument t) into s, from init.
#define FOLD(name, R, T, I, init, step) \
    NOINLINE R name(const T *a, const T *b, I n, T t) { R s = init; for (I i = 0; i < n; i++) { step; } return s; }

MAP(v_add_f32, float, int, a[i] + b[i])
MAP(v_add_f64, double, size_t, a[i] + b[i])
MAP(v_mix_f64, double, int, a[i] * b[i] - d[i])
MAP(v_max_f32, float, int, a[i] > b[i] ? a[i] : b[i])
MAP(v_mul_add_u32, uint32_t, int, d[i] + a[i] * b[i])
MAP(v_mul_add_zu, uint32_t, size_t, d[i] + a[i] * b[i])
MAP(v_unsigned_index, uint32_t, unsigned, a[i] ^ b[i])
MAP(v_scale_u8, uint8_t, int, (a[i] * 3) >> 2)
MAP(v_average_u8, uint8_t, int, (a[i] + b[i] + 1) >> 1)
MAP(v_add_i16, int16_t, int, a[i] + b[i])
MAP(v_add_i64, uint64_t, int, a[i] + b[i])
MAP(v_index_value, uint32_t, int, (uint32_t)i * 3 + a[i])
MAP(v_index_wide, uint64_t, int, (uint64_t)i + a[i])
MAP(v_index_byte, uint32_t, int, (uint8_t)i)
MAP(v_stencil, uint32_t, int, a[i - 1] + a[i] + a[i + 1])
MAP(v_next_unsigned, uint32_t, unsigned, a[i + 1] - a[i])
MAP(v_reversed, uint32_t, int, a[n - 1 - i])
MAP(v_pairs, uint32_t, int, a[2 * i] + a[2 * i + 1])

NOINLINE void v_saxpy(float *y, const float *x, float k, int n) { for (int i = 0; i < n; i++) y[i] = k * x[i] + y[i]; }
NOINLINE void r_add_f32(float *restrict d, const float *restrict a, const float *restrict b, int n) {
    for (int i = 0; i < n; i++) d[i] = a[i] + b[i];
}
NOINLINE void r_saxpy(float *restrict y, const float *restrict x, float k, int n) { for (int i = 0; i < n; i++) y[i] = k * x[i] + y[i]; }

// Other ways to count.
NOINLINE void v_inclusive(uint32_t *d, const uint32_t *a, int n) { for (int i = 0; i <= n; i++) d[i] = a[i] + 1; }
NOINLINE void v_inclusive_unsigned(uint32_t *d, const uint32_t *a, unsigned n) { for (unsigned i = 1; i <= n; i++) d[i] = a[i] + 1; }
NOINLINE void v_from(uint32_t *d, const uint32_t *a, int from, int n) { for (int i = from; i < n; i++) d[i] = a[i] + 1; }
NOINLINE void v_by_two(uint32_t *d, const uint32_t *a, int n) { for (int i = 0; i < n; i += 2) { d[i] = a[i] + 1; d[i + 1] = a[i + 1] + 1; } }
NOINLINE void v_row(uint32_t *d, const uint32_t *a, int y, int w, int n) { for (int x = 0; x < n; x++) d[y * w + x] = a[y * w + x] + 1; }
NOINLINE void v_row_unsigned(uint32_t *d, const uint32_t *a, unsigned y, unsigned w, unsigned n) { for (unsigned x = 0; x < n; x++) d[y * w + x] = a[x] + 1; }
NOINLINE void v_pointers(uint32_t *d, const uint32_t *p, const uint32_t *end) { while (p < end) *d++ = *p++ + 1; }
NOINLINE uint32_t v_down(const uint32_t *a, int n) { uint32_t s = 0; for (int i = n - 1; i >= 0; i--) s += a[i]; return s; }
NOINLINE void v_do_while(uint32_t *d, const uint32_t *a, int n) { int i = 0; do { d[i] = a[i] + 1; } while (++i < n); }

FOLD(v_sum_i32, int, int, int, 0, s += a[i])
FOLD(v_sum_u32, uint64_t, uint32_t, size_t, 0, s += a[i])
FOLD(v_sum_wide, int64_t, int, int, 0, s += a[i])
FOLD(a_dot_i32, int64_t, int32_t, int, 0, s += (int64_t)a[i] * b[i])
FOLD(a_dot_u32, uint64_t, uint32_t, int, 0, s += (uint64_t)a[i] * b[i])
FOLD(x_dot_constant, int64_t, int32_t, int, 0, s += a[i] * -77777LL)
FOLD(v_dot_narrow, int, int32_t, int, 0, s += (a[i] >> 20) * (b[i] >> 20))
FOLD(v_dot_i16, int64_t, int16_t, int, 0, s += a[i] * b[i])
FOLD(v_count_gt, int, uint8_t, int, 0, s += a[i] > t)
FOLD(v_min_i32, int, int, int, t, if (a[i] < s) s = a[i])
FOLD(v_max_i32, int, int, int, t, s = s > a[i] ? s : a[i])
FOLD(v_max_u32, uint32_t, uint32_t, size_t, 0, if (s <= a[i]) s = a[i])
FOLD(v_min_u8, uint8_t, uint8_t, int, 255, s = a[i] < s ? a[i] : s)
FOLD(v_max_i16, int16_t, int16_t, int, t, if (a[i] > s) s = a[i])
// The additions of floats happen in order.
FOLD(v_dot_f32, float, float, int, 0, s += a[i] * b[i])
FOLD(x_sum_f32, float, float, int, 0, s += a[i])

NOINLINE void v_high_product(int *d, const int *a, const int *b, int n) { for (int i = 0; i < n; i++) d[i] = (int)(((int64_t)a[i] * b[i]) >> 32); }
NOINLINE void x_shift_i64(int64_t *d, const int64_t *a, int n) { for (int i = 0; i < n; i++) d[i] = a[i] >> 5; }

// True recurrences.
NOINLINE void s_prefix(uint32_t *a, int n) { for (int i = 0; i < n; i++) a[i + 1] = a[i] + 1; }
NOINLINE void s_prefix3(uint32_t *a, int n) { for (int i = 0; i < n; i++) a[i + 3] = a[i] * 3; }
NOINLINE void x_prefix64(uint32_t *a, int n) { for (int i = 0; i < n; i++) a[i + 64] = a[i] + 1; }

// The counter comes as close to INT_MAX as it can, or wraps when unsigned.
NOINLINE void v_near_max(uint8_t *d, const uint8_t *a, int from, int n) { for (int i = from; i < n; i++) d[i - from] = a[i - from] + 1; }
NOINLINE void v_near_max_inclusive(uint8_t *d, const uint8_t *a, int from, int n) { for (int i = from; i <= n; i++) d[i - from] = a[i - from] + 1; }
NOINLINE unsigned x_unsigned_wraps(const uint32_t *a, unsigned from, unsigned n) {
    unsigned s = 0;
    for (unsigned i = from; i != n; i++) s = s * 31 + a[(uint8_t)(i + 5)];
    return s;
}
NOINLINE void x_index_wraps(uint32_t *d, const uint32_t *a, unsigned from, unsigned n) { for (unsigned i = 0; i < n; i++) d[i] = a[(uint8_t)(from + i)] + 1; }
NOINLINE void x_byte_counter(uint32_t *d, const uint32_t *a, uint8_t from, uint8_t to) { for (uint8_t i = from; i != to; i++) d[i] = a[i] + 1; }

enum { WORDS = 6000, MIDDLE = 2400 };
static uint64_t memory[WORDS];
static uint64_t hash;

static void mix(uint64_t x) { hash = (hash ^ x) * 0x9e3779b97f4a7c15u; hash ^= hash >> 29; }

static uint64_t next_random(uint64_t *s) {
    *s ^= *s << 13;
    *s ^= *s >> 7;
    *s ^= *s << 17;
    return *s;
}

enum kind { INTS, SMALL, F32, F64 };

static void fill(enum kind kind, uint64_t seed) {
    static const float f[] = { 0.0f, -0.0f, 1.0f, -1.5f, 1e30f, -1e-30f, 3.25f, 16777217.0f };
    for (int i = 0; i < WORDS; i++) {
        uint64_t r = next_random(&seed);
        if (kind == F32) {
            float x[2];
            for (int k = 0; k < 2; k++) {
                unsigned pick = (r >> (32 * k)) % 64;
                x[k] = pick < 8 ? f[pick] : pick == 8 ? __builtin_inff() : pick == 9 ? __builtin_nanf("") : (float)(int)(r >> (32 * k)) / 1024.0f;
            }
            memcpy(&memory[i], x, 8);
        } else if (kind == F64) {
            double x = r % 64 < 8 ? f[r % 64] : r % 64 == 8 ? -__builtin_inf() : r % 64 == 9 ? __builtin_nan("") : (double)(int64_t)r / 4096.0;
            memcpy(&memory[i], &x, 8);
        } else {
            memory[i] = kind == SMALL ? r & 0x00007fff00007fff : r;
        }
    }
}

// Every NaN counts as the same one: which operand's payload an operation
// keeps is up to the compiler.
static void mix_memory(enum kind kind) {
    for (int i = 0; i < WORDS; i++) {
        uint64_t w = memory[i];
        if (kind == F32) {
            for (int k = 0; k < 64; k += 32)
                if (((w >> k) & 0x7fffffff) > 0x7f800000) w = (w & ~(0xffffffffull << k)) | (0x7fc00000ull << k);
        } else if (kind == F64 && (w & INT64_MAX) > 0x7ff0000000000000) {
            w = 0x7ff8000000000000;
        }
        mix(w);
    }
}

static void mix_float(float x) {
    uint32_t w = 0x7fc00000;
    if (x == x) memcpy(&w, &x, 4);
    mix(w);
}

static const int lengths[] = { 0, 1, 3, 7, 8, 15, 16, 17, 31, 32, 33, 100, 1000, -1 };
// How far `a` and `b` start from `d`, in elements.
static const int places[][2] = {
    { 1100, -1100 }, { 0, 0 }, { -1, 1100 }, { 1, 1100 }, { 1100, 1 }, { 1100, -1 }, { -2, 3 }, { 4, -4 }, { -8, 8 }, { 16, -15 }, { -33, 1100 }, { -1000, 1000 },
};

#define AT(T, k) ((T *)&memory[MIDDLE] + (k))
#define EACH(name, kind, T, call)                                                                       \
    do {                                                                                                \
        hash = 1;                                                                                       \
        for (unsigned l = 0; l < sizeof lengths / sizeof *lengths; l++)                                 \
            for (unsigned p = 0; p < sizeof places / sizeof *places; p++) {                             \
                int n = lengths[l], far = places[p][0] == 1100 && places[p][1] == -1100;                \
                T *d = AT(T, p & 3), *a = d + places[p][0], *b = d + places[p][1];                      \
                (void)a, (void)b, (void)d, (void)n, (void)far;                                          \
                fill(kind, 88172645463325252u + l * 64 + p);                                            \
                call;                                                                                   \
                mix_memory(kind);                                                                       \
            }                                                                                           \
        printf("%s %016llx\n", #name, (unsigned long long)hash);                                        \
    } while (0)
#define SIZE (n < 0 ? 0u : (unsigned)n)
#define RUN(name, kind, T) EACH(name, kind, T, name(d, a, b, n))
#define RUN_SIZE(name, kind, T) EACH(name, kind, T, name(d, a, b, SIZE))
#define REDUCE(name, kind, T) EACH(name, kind, T, mix((uint64_t)name(a, b, n, *d)))
#define REDUCE_SIZE(name, kind, T) EACH(name, kind, T, mix((uint64_t)name(a, b, SIZE, *d)))

int main(void) {
    RUN(v_add_f32, F32, float);
    RUN_SIZE(v_add_f64, F64, double);
    RUN(v_mix_f64, F64, double);
    RUN(v_max_f32, F32, float);
    RUN(v_mul_add_u32, INTS, uint32_t);
    RUN_SIZE(v_mul_add_zu, INTS, uint32_t);
    RUN_SIZE(v_unsigned_index, INTS, uint32_t);
    RUN(v_scale_u8, INTS, uint8_t);
    RUN(v_average_u8, INTS, uint8_t);
    RUN(v_add_i16, INTS, int16_t);
    RUN(v_add_i64, INTS, uint64_t);
    RUN(v_index_value, INTS, uint32_t);
    RUN(v_index_wide, INTS, uint64_t);
    RUN(v_index_byte, INTS, uint32_t);
    RUN(v_stencil, INTS, uint32_t);
    RUN_SIZE(v_next_unsigned, INTS, uint32_t);
    RUN(v_reversed, INTS, uint32_t);
    RUN(v_pairs, INTS, uint32_t);
    EACH(v_saxpy, F32, float, v_saxpy(d, a, 1.5f, n));
    EACH(r_add_f32, F32, float, if (far) r_add_f32(d, a, b, n));
    EACH(r_saxpy, F32, float, if (far) r_saxpy(d, a, -0.0f, n));
    EACH(v_inclusive, INTS, uint32_t, v_inclusive(d, a, n));
    EACH(v_inclusive_unsigned, INTS, uint32_t, v_inclusive_unsigned(d, a, SIZE));
    EACH(v_from, INTS, uint32_t, v_from(d, a, (int)p - 6, n));
    EACH(v_by_two, INTS, uint32_t, v_by_two(d, a, n));
    EACH(v_row, INTS, uint32_t, v_row(d, a, (int)p - 6, 5, n));
    EACH(v_row_unsigned, INTS, uint32_t, v_row_unsigned(d, a, p, 5, SIZE));
    EACH(v_pointers, INTS, uint32_t, v_pointers(d, a, a + SIZE));
    EACH(v_down, INTS, uint32_t, mix(v_down(a, n)));
    EACH(v_do_while, INTS, uint32_t, v_do_while(d, a, n));
    REDUCE(v_sum_i32, SMALL, int);
    REDUCE_SIZE(v_sum_u32, INTS, uint32_t);
    REDUCE(v_sum_wide, INTS, int);
    REDUCE(a_dot_i32, SMALL, int32_t);
    REDUCE(a_dot_u32, INTS, uint32_t);
    REDUCE(x_dot_constant, INTS, int32_t);
    REDUCE(v_dot_narrow, SMALL, int32_t);
    REDUCE(v_dot_i16, INTS, int16_t);
    REDUCE(v_count_gt, INTS, uint8_t);
    REDUCE(v_min_i32, INTS, int);
    REDUCE(v_max_i32, INTS, int);
    REDUCE_SIZE(v_max_u32, INTS, uint32_t);
    REDUCE(v_min_u8, INTS, uint8_t);
    REDUCE(v_max_i16, INTS, int16_t);
    EACH(v_dot_f32, F32, float, mix_float(v_dot_f32(a, b, n, 0)));
    EACH(x_sum_f32, F32, float, mix_float(x_sum_f32(a, b, n, 0)));
    RUN(v_high_product, INTS, int);
    EACH(x_shift_i64, INTS, int64_t, x_shift_i64(d, a, n));
    EACH(s_prefix, INTS, uint32_t, s_prefix(d, n));
    EACH(s_prefix3, INTS, uint32_t, s_prefix3(d, n));
    EACH(x_prefix64, INTS, uint32_t, x_prefix64(d, n));
    EACH(v_near_max, INTS, uint8_t, if (n >= 0) v_near_max(d, a, INT_MAX - n, INT_MAX));
    EACH(v_near_max_inclusive, INTS, uint8_t, if (n >= 0) v_near_max_inclusive(d, a, INT_MAX - 1 - n, INT_MAX - 1));
    EACH(x_unsigned_wraps, INTS, uint32_t, mix(x_unsigned_wraps(a, UINT_MAX - 20, SIZE)));
    EACH(x_index_wraps, INTS, uint32_t, x_index_wraps(d, a, UINT_MAX - 20, SIZE));
    EACH(x_byte_counter, INTS, uint32_t, x_byte_counter(d, a, (uint8_t)(250 + p), (uint8_t)n));
    return 0;
}
