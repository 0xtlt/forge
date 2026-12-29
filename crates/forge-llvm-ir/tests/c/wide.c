// Vector extensions on vectors of W bytes: 32 or 64. `run` leaves the bytes
// of every result in `out`.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef W
#define W 32
#endif
#define NOINLINE __attribute__((noinline))
#define VEC(t, n) __attribute__((vector_size(n))) t

typedef VEC(int8_t, W) i8v;
typedef VEC(uint8_t, W) u8v;
typedef VEC(int16_t, W) i16v;
typedef VEC(uint16_t, W) u16v;
typedef VEC(int32_t, W) i32v;
typedef VEC(uint32_t, W) u32v;
typedef VEC(int64_t, W) i64v;
typedef VEC(uint64_t, W) u64v;
typedef VEC(float, W) f32v;
typedef VEC(double, W) f64v;
// Half and quarter of one.
typedef VEC(int8_t, W / 2) i8h;
typedef VEC(uint8_t, W / 2) u8h;
typedef VEC(int16_t, W / 2) i16h;
typedef VEC(int32_t, W / 2) i32h;
typedef VEC(uint32_t, W / 2) u32h;
typedef VEC(int64_t, W / 2) i64h;
typedef VEC(float, W / 2) f32h;
typedef VEC(double, W / 2) f64h;
typedef VEC(int8_t, W / 4) i8q;
typedef VEC(uint8_t, W / 4) u8q;
typedef VEC(int16_t, W / 4) i16q;
typedef VEC(int32_t, W / 4) i32q;

unsigned char out[1 << 15];
int used;

static void put(const void *p, int n) {
    memcpy(out + used, p, n);
    used += n;
}
#define PUT(x) do { __typeof__(x) t_ = (x); put(&t_, sizeof t_); } while (0)

#define ARITH(t) \
    static NOINLINE t##v arith_##t(t##v a, t##v b) { return (a + b) * (a - b) ^ (a & ~b) | -a; } \
    static NOINLINE t##v shift_##t(t##v a, t##v n) { return (a << (n & (8 * sizeof a[0] - 1))) ^ (a >> 3) ^ (a >> (n & 7)); } \
    static NOINLINE t##v div_##t(t##v a, t##v b) { return a / 2 / (b | 1) + a / 2 % (b | 1); } \
    static NOINLINE t##v order_##t(t##v a, t##v b) { return (t##v)((a < b) | (a == b)) ^ (t##v)(a >= b) + (t##v)(a != b); } \
    static NOINLINE t##v pick_##t(t##v a, t##v b) { t##v m = (t##v)(a > b); return (m & a) | (~m & b); } \
    static NOINLINE t##v minmax_##t(t##v a, t##v b) { return __builtin_elementwise_max(a, b) - __builtin_elementwise_min(a, b); } \
    static NOINLINE t##v sat_##t(t##v a, t##v b) { return __builtin_elementwise_add_sat(a, b) ^ __builtin_elementwise_sub_sat(a, b); } \
    static NOINLINE t##v splat_##t(t##v a, int k) { return a * (__typeof__(a[0]))k + (t##v){ 1, 2, 3 }; } \
    static NOINLINE t##v lane_##t(t##v a, int i, int x) { a[i] += a[x & 1]; a[1] = x; return a; } \
    static NOINLINE int64_t sum_##t(t##v a) { \
        return (int64_t)__builtin_reduce_add(a) ^ (int64_t)__builtin_reduce_max(a) << 7 ^ (int64_t)__builtin_reduce_min(a) << 3 ^ (int64_t)__builtin_reduce_xor(a); \
    } \
    static void all_##t(const void *p, const void *q) { \
        t##v a, b; \
        memcpy(&a, p, W); \
        memcpy(&b, q, W); \
        PUT(arith_##t(a, b)); PUT(shift_##t(a, b)); PUT(div_##t(a, b)); PUT(order_##t(a, b)); PUT(pick_##t(a, b)); \
        PUT(minmax_##t(a, b)); PUT(sat_##t(a, b)); PUT(splat_##t(a, 77)); PUT(lane_##t(a, (int)sizeof a / (int)sizeof a[0] - 1, 9)); \
        PUT(sum_##t(a)); PUT(sum_##t(b)); \
    }
ARITH(i8) ARITH(u8) ARITH(i16) ARITH(u16) ARITH(i32) ARITH(u32) ARITH(i64) ARITH(u64)

#define FLOATS(t, i) \
    static NOINLINE t##v arith_##t(t##v a, t##v b) { return a * b - a / b + -a; } \
    static NOINLINE i##v order_##t(t##v a, t##v b) { return (a < b) ^ (a != b) ^ ((a >= b) << 2) ^ ((a == b) << 3); } \
    static NOINLINE t##v math_##t(t##v a, t##v b) { \
        return __builtin_elementwise_sqrt(__builtin_elementwise_abs(a)) + __builtin_elementwise_floor(b) - __builtin_elementwise_ceil(a) * \
               __builtin_elementwise_copysign(a, b) + __builtin_elementwise_max(a, b) / __builtin_elementwise_trunc(b); \
    } \
    static NOINLINE t##v lane_##t(t##v a, int i) { a[i] = a[0] + a[i - 1]; return a * (t##v){ 1, 2 }; } \
    static void all_##t(t##v a, t##v b) { PUT(arith_##t(a, b)); PUT(order_##t(a, b)); PUT(math_##t(a, b)); PUT(lane_##t(a, 3)); }
FLOATS(f32, i32) FLOATS(f64, i64)

// Conversions that change the width of the vector.
#define CONVERT(to, from) static NOINLINE to to##_##from(from a) { return __builtin_convertvector(a, to); }
CONVERT(i16v, i8h) CONVERT(u16v, u8h) CONVERT(i32v, i16h) CONVERT(i32v, i8q) CONVERT(u32v, u8q) CONVERT(i64v, i32h) CONVERT(u64v, u32h)
CONVERT(i64v, i16q) CONVERT(i8h, i16v) CONVERT(i16h, i32v) CONVERT(i8q, i32v) CONVERT(i32h, i64v) CONVERT(i16q, i64v)
CONVERT(f32v, i32v) CONVERT(f32v, u32v) CONVERT(i32v, f32v) CONVERT(f64v, i32h) CONVERT(f64v, u32h) CONVERT(f64v, f32h)
CONVERT(f32h, f64v) CONVERT(i32h, f64v) CONVERT(f64v, i64v) CONVERT(f32v, i16h) CONVERT(f32v, u8q) CONVERT(f64v, i16q)

static void convert(const void *p) {
    i8h a8; i16h a16; i32h a32; i8q b8; i16q b16; i16v c16; i32v c32; i64v c64;
    memcpy(&a8, p, sizeof a8); memcpy(&a16, p, sizeof a16); memcpy(&a32, p, sizeof a32); memcpy(&b8, p, sizeof b8);
    memcpy(&b16, p, sizeof b16); memcpy(&c16, p, sizeof c16); memcpy(&c32, p, sizeof c32); memcpy(&c64, p, sizeof c64);
    PUT(i16v_i8h(a8)); PUT(u16v_u8h((u8h)a8)); PUT(i32v_i16h(a16)); PUT(i32v_i8q(b8)); PUT(u32v_u8q((u8q)b8));
    PUT(i64v_i32h(a32)); PUT(u64v_u32h((u32h)a32)); PUT(i64v_i16q(b16)); PUT(i8h_i16v(c16)); PUT(i16h_i32v(c32));
    PUT(i8q_i32v(c32)); PUT(i32h_i64v(c64)); PUT(i16q_i64v(c64)); PUT(f32v_i32v(c32)); PUT(f32v_u32v((u32v)c32));
    PUT(i32v_f32v(f32v_i32v(c32 >> 4))); PUT(f64v_i32h(a32)); PUT(f64v_u32h((u32h)a32)); PUT(f64v_f32h(__builtin_convertvector(a32, f32h)));
    PUT(f32h_f64v(f64v_i32h(a32) / 3)); PUT(i32h_f64v(f64v_i32h(a32) / 3)); PUT(f64v_i64v(c64)); PUT(f32v_i16h(a16));
    PUT(f32v_u8q((u8q)b8)); PUT(f64v_i16q(b16));
}

#if W == 32
#define EACH(f) f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7)
#define EACH_D EACH
#define EACH_Q(f) f(0), f(1), f(2), f(3)
#define EACH_B(f) EACH(f), EACH8(f, 8), EACH8(f, 16), EACH8(f, 24)
#define EACH_W(f) EACH(f), EACH8(f, 8)
#else
#define EACH(f) f(0), f(1), f(2), f(3), f(4), f(5), f(6), f(7)
#define EACH_D(f) EACH(f), EACH8(f, 8)
#define EACH_Q EACH
#define EACH_B(f) EACH_W(f), EACH8(f, 32), EACH8(f, 40), EACH8(f, 48), EACH8(f, 56)
#define EACH_W(f) EACH(f), EACH8(f, 8), EACH8(f, 16), EACH8(f, 24)
#endif
#define EACH8(f, o) f(o + 0), f(o + 1), f(o + 2), f(o + 3), f(o + 4), f(o + 5), f(o + 6), f(o + 7)

// Lanes of one vector.
#define ND (W / 4)
#define NQ (W / 8)
#define NB W
#define NW (W / 2)

// Each shuffle, by the instruction that may do it. Lane `i` of the result:
#define UNPACKLO_D(i) (((i) & ~3) + ((i) & 3) / 2 + ((i) & 1) * ND)
#define UNPACKHI_D(i) (UNPACKLO_D(i) + 2)
#define UNPACKHI_D_SWAPPED(i) ((UNPACKHI_D(i) + ND) % (2 * ND))
#define UNPACKLO_Q(i) (((i) & ~1) + ((i) & 1) * NQ)
#define UNPACKHI_Q_SAME(i) ((i) | 1)
#define UNPACKLO_B(i) (((i) & ~15) + ((i) & 15) / 2 + ((i) & 1) * NB)
#define UNPACKHI_W(i) (((i) & ~7) + ((i) & 7) / 2 + 4 + ((i) & 1) * NW)
#define SHUFFLE_D(i) (((i) & ~3) + (0x1B >> 2 * ((i) & 3) & 3))
#define SHUFPS(i) (((i) & ~3) + (0x4E >> 2 * ((i) & 3) & 3) + ((i) & 2 ? ND : 0))
#define SHUFPS_SWAPPED(i) (((i) & ~3) + (0x72 >> 2 * ((i) & 3) & 3) + ((i) & 2 ? 0 : ND))
#define ROTATE_B(i) (((i) & ~3) + (((i) + 1) & 3))
#define MIX_B(i) (((i) & ~15) + (((i) * 7 + 3) & 15) + ((i) % 3 == 0 ? NB : 0))
#define ALIGN_B(i) (((i) & ~15) + (((i) & 15) + 5) % 16 + (((i) & 15) + 5 > 15 ? NB : 0))
#define ALIGN_B_SAME(i) (((i) & ~15) + (((i) & 15) + 11) % 16)
#define BLEND_W(i) ((i) + ((i) % 5 == 1 ? NW : 0))
#define BLOCKS_Q(i) (((i) & 1) + ((i) / 2 * 2 + 2) % (2 * NQ))
#define SWAP_BLOCKS_Q(i) ((i) ^ 2)
#define HIGH_BLOCKS_Q(i) (((i) & (NQ / 2 - 1)) + NQ / 2 + ((i) >= NQ / 2 ? NQ : 0))
#define LOW_BLOCKS_Q(i) (((i) & (NQ / 2 - 1)) + ((i) >= NQ / 2 ? NQ : 0))
#define REVERSE_Q(i) (NQ - 1 - (i))
#define REVERSE_D(i) (ND - 1 - (i))
#define REVERSE_B(i) (NB - 1 - (i))
#define EVEN_D(i) (2 * (i))
#define ODD_W(i) (2 * (i) + 1)
#define SCATTER_D(i) (((i) * 5 + 3) % (2 * ND))
#define SCATTER_W(i) (((i) * 11 + 6) % (2 * NW))
#define SCATTER_B(i) (((i) * 37 + 20) % (2 * NB))
#define HOLES_D(i) ((i) % 3 == 1 ? -1 : (i) + 1)
#define SHUFFLE(name, t, each, f) static NOINLINE t name(t a, t b) { return __builtin_shufflevector(a, b, each(f)); }
#define SHUFFLES(X) \
    X(unpacklo_d, i32v, EACH_D, UNPACKLO_D) X(unpackhi_d, i32v, EACH_D, UNPACKHI_D) X(unpackhi_d2, f32v, EACH_D, UNPACKHI_D_SWAPPED) \
    X(unpacklo_q, f64v, EACH_Q, UNPACKLO_Q) X(unpackhi_q, i64v, EACH_Q, UNPACKHI_Q_SAME) X(unpacklo_b, i8v, EACH_B, UNPACKLO_B) \
    X(unpackhi_w, i16v, EACH_W, UNPACKHI_W) X(shuffle_d, i32v, EACH_D, SHUFFLE_D) X(shufps, f32v, EACH_D, SHUFPS) \
    X(shufps2, i32v, EACH_D, SHUFPS_SWAPPED) X(rotate_b, i8v, EACH_B, ROTATE_B) X(mix_b, i8v, EACH_B, MIX_B) X(align_b, i8v, EACH_B, ALIGN_B) \
    X(align_b2, i8v, EACH_B, ALIGN_B_SAME) X(blend_w, i16v, EACH_W, BLEND_W) X(blocks_q, i64v, EACH_Q, BLOCKS_Q) \
    X(swap_blocks, i64v, EACH_Q, SWAP_BLOCKS_Q) X(high_blocks, i64v, EACH_Q, HIGH_BLOCKS_Q) X(low_blocks, i64v, EACH_Q, LOW_BLOCKS_Q) \
    X(reverse_q, i64v, EACH_Q, REVERSE_Q) X(reverse_d, f32v, EACH_D, REVERSE_D) X(reverse_b, i8v, EACH_B, REVERSE_B) \
    X(even_d, i32v, EACH_D, EVEN_D) X(odd_w, i16v, EACH_W, ODD_W) X(scatter_d, i32v, EACH_D, SCATTER_D) X(scatter_w, i16v, EACH_W, SCATTER_W) \
    X(scatter_b, i8v, EACH_B, SCATTER_B)
SHUFFLES(SHUFFLE)
static NOINLINE i32v holes(i32v a, i32v b) { return __builtin_shufflevector(a, b, EACH_D(HOLES_D)); }

// Between widths.
#define SAME(i) (i)
#define UPPER_D(i) ((i) + ND / 2)
#define FIRST(i) 0
static NOINLINE i32v widen_zero(i32h a) { return __builtin_shufflevector(a, (i32h){ 0 }, EACH_D(SAME)); }
static NOINLINE i32v widen_undef(i32h a) { return __builtin_shufflevector(a, a, EACH_D(SAME)) & 0x7fffffff; }
static NOINLINE i32v broadcast(i32h a) { return __builtin_shufflevector(a, a, EACH_D(FIRST)); }
static NOINLINE i64v interleave(i64h a, i64h b) {
#if W == 32
    return __builtin_shufflevector(a, b, 3, 0, 2, 1);
#else
    return __builtin_shufflevector(a, b, 7, 0, 6, 1, 5, 2, 4, 3);
#endif
}
static NOINLINE i32h narrow_mix(i32v a, i32v b) {
#if W == 32
    return __builtin_shufflevector(a, b, 7, 8, 0, 13);
#else
    return __builtin_shufflevector(a, b, 15, 16, 0, 29, 4, 9, 31, 22);
#endif
}
static NOINLINE int16_t __attribute__((vector_size(8))) tiny(i16v a, i16v b) { return __builtin_shufflevector(a, b, NW - 1, NW + 3, 2, 2 * NW - 2); }
static NOINLINE i32h upper(i32v a) {
#if W == 32
    return __builtin_shufflevector(a, a, 4, 5, 6, 7);
#else
    return __builtin_shufflevector(a, a, 8, 9, 10, 11, 12, 13, 14, 15);
#endif
}

static const i32v table[2] = { { 1, -2, 3, -4, 5 }, { 0, 0, 0, 7 } };
static NOINLINE i32v global(int i, i32v a) { return table[i] + a + (i32v){ 0, 5 } * 3; }

struct Pair { f64v a; char c; i16v b; };
static NOINLINE void swap(struct Pair *p, const struct Pair *q) { struct Pair t = *q; t.c++; t.b += p->b; *p = t; }

// More vectors than registers are live, and cross a loop and a call.
static NOINLINE i32v many(const int32_t *p, int n) {
    i32v x[20];
    for (int i = 0; i < 20; i++) memcpy(&x[i], p + i, W);
    i32v s = { 0 };
    for (int k = 0; k < n; k++) {
        for (int i = 0; i < 20; i++) { x[i] = x[i] * 3 + s; s ^= x[i] >> 1; }
        if (k & 1) s = global(k & 1, s);
    }
    return s;
}
static NOINLINE i32v choose(int c, i32v a, i32v b) { return c ? a : b; }
// Every register of the calling convention.
static NOINLINE f32v eight(f32v a, int i, f32v b, f64v c, i32v d, i8v e, f32h f, i64v g, double k) {
    return a * (float)i + b - __builtin_convertvector(d, f32v) + (f32v)(i32v)(e ^ (i8v)g) * 0 + (float)(c[1] + f[2] + k);
}

void run(void) {
    static unsigned char in[256];
    uint32_t s = 12345;
    for (int i = 0; i < 256; i++) { s = s * 1103515245 + 12345; in[i] = s >> 16; }
    for (int i = 0; i < 2; i++) {
        const unsigned char *p = in + 64 * i, *q = p + 64;
        all_i8(p, q); all_u8(p, q); all_i16(p, q); all_u16(p, q); all_i32(p, q); all_u32(p, q); all_i64(p, q); all_u64(p, q);
        convert(p);
        i32v a, b;
        memcpy(&a, p, W); memcpy(&b, q, W);
        f32v fa = __builtin_convertvector(a >> 12, f32v) / 8, fb = __builtin_convertvector(b >> 10 | 1, f32v) / 4;
        f64v da = __builtin_convertvector((i64v)a >> 40, f64v) / 8, db = __builtin_convertvector((i64v)b >> 44 | 1, f64v) / 4;
        all_f32(fa, fb); all_f64(da, db);
#define CALL(name, t, each, f) PUT(name((t)a, (t)b));
        SHUFFLES(CALL)
        i32v h = holes(a, b);
        h[1] = h[4] = h[7] = 0;
#if W == 64
        h[10] = h[13] = 0;
#endif
        PUT(h);
        i32h l = upper(a), m = upper(b);
        PUT(widen_zero(l)); PUT(upper(widen_zero(l))); PUT(broadcast(m)); PUT(interleave((i64h)l, (i64h)m)); PUT(narrow_mix(a, b)); PUT(tiny((i16v)a, (i16v)b));
        i32v u = widen_undef(l);
        PUT(__builtin_shufflevector(u, u, 0, 1, 2, 3));
        PUT(global(i, a)); PUT(choose(i, a, b));
        struct Pair x, y;
        memset(&x, 0, sizeof x); memset(&y, 0, sizeof y);
        x.b = (i16v)a; y.a = da; y.b = (i16v)b; y.c = 3;
        swap(&x, &y);
        PUT(x.a); PUT(x.b); PUT(x.c);
        PUT(many((const int32_t *)in, 5));
        PUT(eight(fa, 3, fb, da, a, (i8v)b, __builtin_convertvector(l, f32h), (i64v)a, 1.5));
    }
}

#ifndef NO_MAIN
int main(void) {
    run();
    for (int i = 0; i < used; i++) printf("%02x%s", out[i], i % 32 == 31 ? "\n" : "");
    printf("\n%d\n", used);
}
#endif
