// Integer arithmetic of every width, builtins, 128-bit integers, _BitInt.
#include <limits.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

#define NOINLINE __attribute__((noinline))
static void p128(const char *t, unsigned __int128 v) { printf("%s %016llx%016llx\n", t, (unsigned long long)(v >> 64), (unsigned long long)v); }

#define ARITH(T, N) \
    NOINLINE T N(T a, T b) { \
        T r = (T)(a + b); r = (T)(r * a); r ^= (T)(a - b); \
        if (b && !(b == (T)-1)) r += (T)(a / b) * 3 + (T)(a % b); \
        r = (T)((r << 3) | (r >> 2)); return (T)~(r & (T)-9); }
ARITH(int8_t, ai8) ARITH(uint8_t, au8) ARITH(int16_t, ai16) ARITH(uint16_t, au16) ARITH(int32_t, ai32) ARITH(uint32_t, au32)
ARITH(int64_t, ai64) ARITH(uint64_t, au64) ARITH(__int128, ai128) ARITH(unsigned __int128, au128)

typedef unsigned _BitInt(24) u24;
typedef _BitInt(24) s24;
typedef unsigned _BitInt(40) u40;
typedef _BitInt(40) s40;
typedef unsigned _BitInt(57) u57;
typedef _BitInt(57) s57;
typedef _BitInt(7) s7;
ARITH(u24, o_u24) ARITH(s24, o_s24) ARITH(u40, o_u40) ARITH(s40, o_s40) ARITH(u57, o_u57) ARITH(s57, o_s57) ARITH(s7, o_s7)
NOINLINE int cmp24(s24 a, s24 b) { return (a < b) + 2 * (a == b) + 4 * ((u24)a > (u24)b) + 8 * (a >= b); }

NOINLINE void bits(uint64_t v) {
    uint32_t w = (uint32_t)v;
    printf("%d %d %d %d %d %d ", w ? __builtin_clz(w) : 32, w ? __builtin_ctz(w) : 32, __builtin_popcount(w),
        v ? __builtin_clzll(v) : 64, v ? __builtin_ctzll(v) : 64, __builtin_popcountll(v));
    printf("%x %llx %x %x %llx %d %d\n", __builtin_bswap32(w), (unsigned long long)__builtin_bswap64(v), __builtin_bswap16((uint16_t)v),
        __builtin_bitreverse32(w), (unsigned long long)__builtin_bitreverse64(v), __builtin_ffs((int)w), __builtin_parity(w));
}
NOINLINE uint32_t rotl(uint32_t x, int n) { return x << (n & 31) | x >> (-n & 31); }
NOINLINE uint64_t rotr(uint64_t x, int n) { return __builtin_rotateright64(x, (uint64_t)n); }
NOINLINE uint8_t rot8(uint8_t x, int n) { return __builtin_rotateleft8(x, (uint8_t)n); }

// The shift right of a narrow signed value copies its sign: no rotation. (C
// shifts an int8_t as an int, but not a _BitInt(8).)
typedef _BitInt(8) s8;
typedef _BitInt(16) s16;
NOINLINE uint8_t sar8(uint8_t x, uint32_t *p) { uint32_t r = (uint8_t)((s8)x >> 3) | (uint32_t)x << 5; *p += r; return (uint8_t)r; }
NOINLINE uint16_t sar16(uint16_t x, uint32_t *p) { uint32_t r = (uint16_t)((s16)x >> 5) | (uint32_t)x << 11; *p += r; return (uint16_t)r; }
NOINLINE uint8_t sar8_int(uint8_t x, uint32_t *p) { uint32_t r = (uint8_t)((int8_t)x >> 3) | (uint32_t)x << 5; *p += r; return (uint8_t)r; }

NOINLINE void overflow(int64_t a, int64_t b) {
    int32_t i; int64_t l; uint32_t u; uint64_t ul; int8_t c; uint16_t s; __int128 q;
    bool f[9] = {
        __builtin_add_overflow((int32_t)a, (int32_t)b, &i), __builtin_sub_overflow(a, b, &l), __builtin_mul_overflow((uint32_t)a, (uint32_t)b, &u),
        __builtin_mul_overflow((uint64_t)a, (uint64_t)b, &ul), __builtin_add_overflow((int8_t)a, (int8_t)b, &c),
        __builtin_sub_overflow((uint16_t)a, (uint16_t)b, &s), __builtin_mul_overflow((__int128)a * a, (__int128)b * b, &q),
        __builtin_add_overflow(a, b, &i), __builtin_mul_overflow(a, b, &l),
    };
    for (int k = 0; k < 9; k++) printf("%d", f[k]);
    printf(" %d %lld %u %llu %d %d ", i, (long long)l, u, (unsigned long long)ul, c, s);
    p128("q", (unsigned __int128)q);
}
NOINLINE bool boolean(bool a, int x) { return a ^ (x > 3); }
NOINLINE int conv(double d) { return (int)(uint8_t)(int)d + (int)(signed char)(int)d + (short)(int)d; }

int main(void) {
    static const int64_t v[] = { 0, 1, -1, 2, 127, -128, 255, 32767, -32768, 65535, 8388607, -8388608, INT32_MAX, INT32_MIN, 0x123456789aLL, INT64_MAX, INT64_MIN + 1, 0x7edcba9876543210LL };
    const int n = sizeof v / sizeof v[0];
    uint64_t h = 0;
    for (int i = 0; i < n; i++) {
        bits((uint64_t)v[i]);
        for (int j = 0; j < n; j++) {
            int64_t a = v[i], b = v[j];
#define MIX(x) h = h * 1000003 + (uint64_t)(x)
            MIX(ai8((int8_t)a, (int8_t)b)); MIX(au8((uint8_t)a, (uint8_t)b)); MIX(ai16((int16_t)a, (int16_t)b)); MIX(au16((uint16_t)a, (uint16_t)b));
            MIX(au32((uint32_t)a, (uint32_t)b)); MIX(au64((uint64_t)a, (uint64_t)b));
            MIX(au128((unsigned __int128)a * 12345, (unsigned __int128)b)); MIX(au128((unsigned __int128)a * a, (unsigned __int128)b * 7) >> 64);
            MIX(o_u24((u24)a, (u24)b)); MIX(o_s24((s24)a, (s24)b)); MIX(o_u40((u40)a, (u40)b)); MIX(o_s40((s40)a, (s40)b));
            MIX(o_u57((u57)a, (u57)b)); MIX(o_s57((s57)a, (s57)b)); MIX(o_s7((s7)a, (s7)b)); MIX(cmp24((s24)a, (s24)b));
            if (a > INT32_MIN && a < 30000 && a > -30000 && b < 30000 && b > -30000) { MIX(ai32((int32_t)a, (int32_t)b)); MIX(ai64(a, b)); MIX(ai128(a, b)); }
        }
        printf("%d %016llx\n", i, (unsigned long long)h);
        overflow(v[i], v[(i * 7 + 3) % n]);
        printf("%x %llx %d %d\n", rotl((uint32_t)v[i], i * 5), (unsigned long long)rotr((uint64_t)v[i], i * 11), rot8((uint8_t)v[i], i), boolean(i & 1, i));
    }
    uint32_t wide = 0;
    for (int x = 0; x < 65536; x++) { MIX(sar8((uint8_t)x, &wide)); MIX(sar16((uint16_t)x, &wide)); MIX(sar8_int((uint8_t)x, &wide)); }
    printf("%x %x %x %016llx\n", sar8(0x80, &wide), sar16(0x8000, &wide), wide, (unsigned long long)h);
    printf("%d %d %d\n", conv(200.7), conv(-3.9), conv(70000.0));
    p128("neg", (unsigned __int128)-(__int128)5); p128("shl", (unsigned __int128)0xabcdef << 77); p128("const", ((unsigned __int128)0x0123456789abcdefULL << 64) | 0xfedcba9876543210ULL);
    return 3;
}
