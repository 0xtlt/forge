// 64- and 128-bit vector extensions.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
typedef int8_t i8x8 __attribute__((vector_size(8)));
typedef int16_t i16x4 __attribute__((vector_size(8)));
typedef int32_t i32x2 __attribute__((vector_size(8)));
typedef float f32x2 __attribute__((vector_size(8)));
typedef uint8_t u8x16 __attribute__((vector_size(16)));
typedef int16_t i16x8 __attribute__((vector_size(16)));
typedef int32_t i32x4 __attribute__((vector_size(16)));
typedef uint32_t u32x4 __attribute__((vector_size(16)));
typedef int64_t i64x2 __attribute__((vector_size(16)));
typedef uint64_t u64x2 __attribute__((vector_size(16)));
typedef float f32x4 __attribute__((vector_size(16)));
typedef double f64x2 __attribute__((vector_size(16)));

static void dump(const char *tag, const void *p, size_t n) {
    const unsigned char *b = p;
    printf("%s ", tag);
    for (size_t i = 0; i < n; i++) printf("%02x", b[i]);
    printf("\n");
}
#define DUMP(x) do { __typeof__(x) t_ = (x); dump(#x, &t_, sizeof t_); } while (0)

NOINLINE i32x4 arith(i32x4 a, i32x4 b) { return (a + b) * (a - b) ^ (a & ~b); }
NOINLINE i32x4 divs(i32x4 a, i32x4 b) { return a / b + a % b; }
NOINLINE u32x4 shifts(u32x4 a, u32x4 n) { return (a << n) | (a >> 3); }
NOINLINE i32x4 ashr(i32x4 a) { return a >> 5; }
NOINLINE f32x4 farith(f32x4 a, f32x4 b) { return a * b - a / b; }
NOINLINE f64x2 darith(f64x2 a, double k) { return -a * k + (f64x2){ 1, k }; }
NOINLINE i32x4 cmp(i32x4 a, i32x4 b) { return (a < b) | (a == b); }
NOINLINE i32x4 fcmp(f32x4 a, f32x4 b) { return (a < b) ^ (a != b); }
NOINLINE i64x2 dcmp(f64x2 a, f64x2 b) { return a >= b; }
NOINLINE i8x8 small8(i8x8 a, i8x8 b) { return a * b - (a > b); }
NOINLINE i16x4 small16(i16x4 a, i16x4 b) { return (a + b) >> 2; }
NOINLINE f32x2 small32f(f32x2 a, f32x2 b) { return a + b * (f32x2){ 2, 4 }; }
NOINLINE i32x2 small32(i32x2 a, int k) { a[1] += k; return a * k; }
NOINLINE u8x16 bytes(u8x16 a, u8x16 b) { return (a / 3) + (b ^ 0x5a) - (u8x16)(a > b); }
NOINLINE int lane(i32x4 v, int i) { return v[i]; }
NOINLINE i32x4 set(i32x4 v, int i, int x) { v[i] = x; return v; }
NOINLINE i32x4 shuf(i32x4 a, i32x4 b) { return __builtin_shufflevector(a, b, 0, 5, 2, 7); }
NOINLINE i32x2 low(i32x4 a) { return __builtin_shufflevector(a, a, 0, 1); }
NOINLINE i32x4 wide(i32x2 a, i32x2 b) { return __builtin_shufflevector(a, b, 3, 2, 1, 0); }
NOINLINE i16x8 ext(i8x8 a) { return __builtin_convertvector(a, i16x8); }
NOINLINE i8x8 narrow(i16x8 a) { return __builtin_convertvector(a, i8x8); }
NOINLINE f32x4 cvt(i32x4 a) { return __builtin_convertvector(a, f32x4); }
NOINLINE i32x4 cvti(f32x4 a) { return __builtin_convertvector(a, i32x4); }
NOINLINE f64x2 cvtd(f32x2 a) { return __builtin_convertvector(a, f64x2); }
NOINLINE i32x4 pick(i32x4 c, i32x4 a, i32x4 b) { return (c & a) | (~c & b); }
NOINLINE long long hsum(const int *p, int n) {
    i32x4 acc = { 0 };
    for (int i = 0; i + 4 <= n; i += 4) {
        i32x4 v;
        memcpy(&v, p + i, sizeof v);
        acc += v;
    }
    return (long long)acc[0] + acc[1] + acc[2] + acc[3];
}
// Vectors of less than 64 bits.
typedef uint8_t u8x4 __attribute__((vector_size(4)));
typedef uint8_t u8x2 __attribute__((vector_size(2)));
typedef int16_t i16x2 __attribute__((vector_size(4)));
static const u8x4 steps = { 1, 2, 3, 250 };
NOINLINE void tiny(const u8x4 *a, const u8x2 *b, i16x2 *out, uint32_t *bits, u8x2 *half) {
    u8x4 x = *a * 3 + steps, y = __builtin_shufflevector(x, __builtin_shufflevector(*b, *b, 1, 0, 1, 0), 0, 4, 5, 3);
    *out = ((i16x2)x >> 3) * __builtin_convertvector(*b, i16x2);
    *bits = (uint32_t)y ^ (uint32_t)(u8x4)(x > y);
    *half = __builtin_shufflevector(y, y, 2, 0);
}
NOINLINE float mean(const u8x4 *p) {
    f32x4 v = __builtin_convertvector(*p, f32x4);
    return (v[0] + v[1] + v[2] + v[3]) / 4;
}
// Comparison masks of two vectors side by side.
typedef _Bool m4 __attribute__((ext_vector_type(4)));
typedef _Bool m8 __attribute__((ext_vector_type(8)));
typedef _Bool m16 __attribute__((ext_vector_type(16)));
NOINLINE void joined(const i32x4 *v, const i16x8 *w, m8 *a, m16 *b, m16 *c) {
    m4 x = __builtin_convertvector(v[0] < v[1], m4), y = __builtin_convertvector(v[1] < v[2], m4);
    m8 z = __builtin_convertvector(w[0] < w[1], m8);
    *a = __builtin_shufflevector(x, y, 0, 1, 2, 3, 4, 5, 6, 7);
    *b = __builtin_shufflevector(*a, z, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    *c = __builtin_shufflevector(z, *a, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
}
struct vec_holder { char c; i32x2 v; char d; i32x4 w; };

int main(void) {
    i32x4 a = { 1, -2, 300, -40000 }, b = { 7, 5, -3, 11 };
    f32x4 fa = { 1.5f, -2, 3.25f, 100 }, fb = { 2, 4, 0.5f, -8 };
    f64x2 d = { 1.25, -3 };
    i8x8 sa = { 1, -2, 3, -4, 50, 60, -70, 127 }, sb = { 3, 3, -3, 5, 9, -9, 2, 2 };
    i16x4 ha = { 1000, -2000, 32767, 4 }, hb = { 9, 8, 7, -32768 };
    u8x16 ba, bb;
    for (int i = 0; i < 16; i++) { ba[i] = (uint8_t)(i * 37); bb[i] = (uint8_t)(200 - i * 11); }
    DUMP(arith(a, b)); DUMP(divs(a, b)); DUMP(shifts((u32x4)a, (u32x4){ 1, 2, 3, 31 })); DUMP(ashr(a));
    DUMP(farith(fa, fb)); DUMP(darith(d, 2.5)); DUMP(cmp(a, b)); DUMP(fcmp(fa, fb)); DUMP(dcmp(d, (f64x2){ 1.25, 0 }));
    DUMP(small8(sa, sb)); DUMP(small16(ha, hb)); DUMP(small32f((f32x2){ 1, 2 }, (f32x2){ 3, 4 })); DUMP(small32((i32x2){ 5, 6 }, 7));
    DUMP(bytes(ba, bb)); DUMP(set(a, 2, 77)); DUMP(shuf(a, b)); DUMP(low(a)); DUMP(wide(low(a), low(b)));
    DUMP(ext(sa)); DUMP(narrow(ext(sb) * 3)); DUMP(cvt(a)); DUMP(cvti(fa)); DUMP(cvtd((f32x2){ 0.1f, -7 }));
    DUMP(pick(cmp(a, b), a, b));
    for (int i = 0; i < 4; i++) printf("%d ", lane(a, i));
    int arr[19];
    for (int i = 0; i < 19; i++) arr[i] = i * i - 50;
    printf("%lld\n", hsum(arr, 19));
    u8x4 ta = { 7, 80, 190, 255 };
    u8x2 tb = { 9, 201 };
    struct { i16x2 out; uint32_t bits; u8x2 half; char after[6]; } small;
    memset(&small, 0x33, sizeof small);
    tiny(&ta, &tb, &small.out, &small.bits, &small.half);
    dump("small", &small, sizeof small);
    printf("%g\n", mean(&ta));
    i32x4 jv[3] = { { 1, 5, -3, 9 }, { 2, 4, -2, 9 }, { 3, 1, 7, 10 } };
    i16x8 jw[2] = { { 1, 2, 3, 4, 5, 6, 7, 8 }, { 2, 1, 4, 3, 6, 5, 8, 9 } };
    m8 ja;
    m16 jb, jc;
    joined(jv, jw, &ja, &jb, &jc);
    printf("%02x %04x %04x\n", *(uint8_t *)&ja, *(uint16_t *)&jb, *(uint16_t *)&jc);
    // An 8-byte store must not touch the bytes after it.
    struct vec_holder h;
    memset(&h, 0x11, sizeof h);
    h.v = (i32x2){ -1, -2 };
    dump("holder", &h, sizeof h);
    unsigned char tail[12];
    memset(tail, 0xee, sizeof tail);
    memcpy(tail, &h.v, 8);
    dump("tail", tail, sizeof tail);
    return 0;
}
