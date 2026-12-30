#include "abi.h"

#define NOPAD(T, v) hash(&(v), sizeof(v), 7)
#define DEF(T) \
    T id_##T(T v) { T r = v; return r; } \
    T late_##T(int a, int b, int c, int d, int e, int f, T v, int g) { return a + b + c + d + e + f + g == 28 ? v : (T){ 0 }; } \
    T full_##T(long a, double x1, long b, double x2, long c, double x3, long d, double x4, long e, double x5, long f, double x6, long g, double x7, T v, T w) { \
        int first = a + b + c + d + e + f + g == 28 && x1 + x2 + x3 + x4 + x5 + x6 + x7 == 3.5; \
        return first ? w : v; } \
    unsigned mix_##T(char c, T v, float f, T w, short s, T x) { \
        return hash(&v, sizeof v, hash(&w, sizeof w, hash(&x, sizeof x, (unsigned)(c + (int)f * 3 + s)))); }
AGGS(DEF)

unsigned ext(bool a, signed char b, unsigned char c, short d, unsigned short e, int f, bool g, signed char h, unsigned char i, short j, unsigned short k, signed char l) {
    long v[] = { a, b, c, d, e, f, g, h, i, j, k, l };
    return hash(v, sizeof v, 1);
}
signed char ret_s8(int x) { return (signed char)x; }
unsigned char ret_u8(int x) { return (unsigned char)x; }
short ret_s16(int x) { return (short)x; }
bool ret_bool(int x) { return x & 4; }
__int128 ret_i128(long a, __int128 b, int c, __int128 d, long e, __int128 f) { return b * a + d * c - f * e; }
V4 vec4(V4 a, double x, V4 b) { return a * b + (float)x; }
V2 vec2(V2 a, V2 b, int k) { return a * k - b; }
Pair2 pairs(Pair2 a, int k, V2 b, Pair2 c) { return (Pair2){ { a.v[1] * k - c.v[0], b + a.v[0] - c.v[1] } }; }
#ifdef __AVX__
V8 vec8(V8 a, int i, W4 b, V4 c, V8 d, double e, V8 f, V8 g, V8 h) {
    return a * (float)i + d * (float)b[3] - f * c[1] + g / h + (float)e;
}
W4 wide4(const W4 *p, W4 a) { return p[0] - a + p[1]; }
#endif
#ifdef __AVX512F__
V16 vec16(V16 a, int i, W8 b, V4 c, V8 d, double e, V16 f, V16 g, V16 h) {
    return a * (float)i + f * (float)b[7] - g * c[1] + h / d[3] + (float)e;
}
W8 wide8(const W8 *p, W8 a) { return p[0] - a + p[1]; }
S16 boxed16(S16 a, long b, S16 c) { return (S16){ a.v - c.v * (float)b }; }
#endif
double dbls(double a, float b, double c, float d, double e, float f, double g, float h, double i, float j, double k) {
    return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8 + i * 9 + j * 10 + k * 11;
}
#ifdef __aarch64__
_BitInt(7) narrow(long a, long b, long c, long d, long e, long f, long g, long h, _BitInt(7) i, unsigned _BitInt(12) j, signed char k, ...) {
    va_list ap;
    va_start(ap, k);
    long l = va_arg(ap, long);
    int m = va_arg(ap, int);
    va_end(ap);
    return (_BitInt(7))(a + h + i * 3 + j * 5 + k * 7 + l * 11 + m * 13);
}
#endif
unsigned va(const char *kinds, ...) {
    va_list ap;
    va_start(ap, kinds);
    unsigned h = 3;
#define TAKE(T) { T v = va_arg(ap, T); h = hash(&v, sizeof v, h); break; }
    for (; *kinds; kinds++) switch (*kinds) {
        case 'i': TAKE(int)
        case 'l': TAKE(long)
        case 'd': TAKE(double)
        case 'p': TAKE(void *)
        case 'q': TAKE(__int128)
        case '1': TAKE(B3)
        case '2': TAKE(B8)
        case '3': TAKE(B12)
        case '4': TAKE(B24)
        case '5': TAKE(F2)
        case '6': TAKE(D2)
        case '7': TAKE(D4)
        case '8': TAKE(LD)
        case '9': TAKE(F4)
    }
    va_end(ap);
    return h;
}
