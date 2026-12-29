#include "abi.h"

static unsigned char fill = 1;
static void init(void *p, size_t n) {
    memset(p, 0, n);
    for (size_t i = 0; i < n; i++) ((unsigned char *)p)[i] = (unsigned char)(fill += 37) & 0x3f;
}
#define CHECK(T) { \
    T a, b, c; \
    init(&a, sizeof a); init(&b, sizeof b); init(&c, sizeof c); \
    T r1 = id_##T(a), r2 = late_##T(1, 2, 3, 4, 5, 6, b, 7), r3 = full_##T(1, .5, 2, .5, 3, .5, 4, .5, 5, .5, 6, .5, 7, .5, a, c); \
    printf("%s %08x %08x %08x %08x\n", #T, hash(&r1, USED_##T, 7), hash(&r2, USED_##T, 7), hash(&r3, USED_##T, 7), PAD_##T ? 0 : mix_##T('x', a, 2.5f, b, -9, c)); }
// Bytes before any tail padding, and whether the struct has padding (whose bytes are unspecified).
#define PLAIN(T) enum { USED_##T = sizeof(T), PAD_##T = 0 };
PLAIN(B1) PLAIN(B3) PLAIN(B5) PLAIN(B8) PLAIN(B9) PLAIN(B12) PLAIN(B16) PLAIN(B24) PLAIN(Q16) PLAIN(F1) PLAIN(F2) PLAIN(F3) PLAIN(F4)
PLAIN(D2) PLAIN(D3) PLAIN(D4) PLAIN(DL) PLAIN(LD) PLAIN(IF) PLAIN(FI) PLAIN(Nest) PLAIN(U8)
enum { USED_B4 = 3, PAD_B4 = 1, USED_FD = 4, PAD_FD = 1 };

int main(void) {
    AGGS(CHECK)
    printf("%08x\n", ext(true, -3, 200, -300, 60000, -70000, false, 127, 255, 32767, 1, -128));
    printf("%d %d %d %d %d\n", ret_s8(200), ret_u8(-56), ret_s16(40000), ret_bool(4), ret_bool(3));
    __int128 q = ret_i128(3, (__int128)1 << 70, -2, -5, 4, ((__int128)7 << 65) + 1);
    printf("%016llx%016llx\n", (unsigned long long)(q >> 64), (unsigned long long)q);
    V4 v = vec4((V4){ 1, 2, 3, 4 }, 0.5, (V4){ 5, 6, 7, 8 });
    V2 w = vec2((V2){ 10, 20 }, (V2){ 1, 2 }, 3);
    Pair2 t = pairs((Pair2){ { { 1, 2 }, { 3, 4 } } }, 5, w, (Pair2){ { { 60, 70 }, { 80, 90 } } });
    printf("%d %d %d %d\n", t.v[0][0], t.v[0][1], t.v[1][0], t.v[1][1]);
    printf("%g %g %g %g %d %d\n", v[0], v[1], v[2], v[3], w[0], w[1]);
#ifdef __AVX__
    W4 pair[2];
    init(pair, sizeof pair);
    W4 x = wide4(pair, (W4){ 1, -2, 1ll << 40, 4 });
    V8 ones = { 1, 1, 1, 1, 1, 1, 1, 1 }, ramp = { 1, 2, 3, 4, 5, 6, 7, 8 };
    V8 y = vec8(ramp, 3, (W4){ 0, 0, 0, 5 }, (V4){ 0, 2 }, ramp * 2, 0.5, ones, ramp, ones * 4);
    printf("%08x %08x\n", hash(&x, sizeof x, 7), hash(&y, sizeof y, 7));
#endif
#ifdef __AVX512F__
    W8 pair8[2];
    init(pair8, sizeof pair8);
    W8 x8 = wide8(pair8, (W8){ 1, -2, 1ll << 40, 4, 5, -6, 7, 8 });
    V16 steps = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16 };
    V16 y16 = vec16(steps, 3, (W8){ 0, 0, 0, 0, 0, 0, 0, 5 }, (V4){ 0, 2 }, ramp, 0.5, steps * 2, steps + 1, steps * 4);
    S16 z16 = boxed16((S16){ steps * 5 }, 3, (S16){ steps + 2 });
    printf("%08x %08x %08x\n", hash(&x8, sizeof x8, 7), hash(&y16, sizeof y16, 7), hash(&z16, sizeof z16, 7));
#endif
#ifdef __aarch64__
    for (int n = -64; n < 64; n += 9)
        printf("%d ", (int)narrow(1, 2, 3, 4, 5, 6, 7, 8, (_BitInt(7))n, (unsigned _BitInt(12))(n * 31), (signed char)-n, n * 1000003L, n ^ 5));
    printf("\n");
#endif
    printf("%g\n", dbls(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11));
    B3 b3; B8 b8; B12 b12; B24 b24; F2 f2; D2 d2; D4 d4; LD ld; F4 f4;
    init(&b3, sizeof b3); init(&b8, sizeof b8); init(&b12, sizeof b12); init(&b24, sizeof b24); init(&f2, sizeof f2);
    init(&d2, sizeof d2); init(&d4, sizeof d4); init(&ld, sizeof ld); init(&f4, sizeof f4);
    printf("%08x\n", va("ildp", 5, -6L, 2.5, (void *)&fill == 0 ? (void *)1 : (void *)0));
    printf("%08x\n", va("1234689", b3, b8, b12, b24, d2, ld, f4));
    printf("%08x\n", va("i2d3l4d6i7d8d9i", 1, b8, 2.0, b12, 3L, b24, 4.0, d2, 5, d4, 6.0, ld, 7.0, f4, 8));
#ifndef NO_VARIADIC_I128
    printf("%08x\n", va("iqiqd", 1, (__int128)5 << 90, 2, (__int128)-3, 1.5));
    printf("%08x\n", va("5i5", f2, 3, f2));
#endif
    return 0;
}
