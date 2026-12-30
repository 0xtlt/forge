// Structs, packed structs, bit-fields of odd widths, unions, by-value aggregates.
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

struct Bits { unsigned a : 3; int b : 13; unsigned c : 20; int d : 5; unsigned long long e : 41; };
struct Odd24 { unsigned a : 7; unsigned b : 17; } __attribute__((packed));
struct Odd40 { uint64_t a : 11; int64_t b : 29; } __attribute__((packed));
struct Odd48 { uint64_t a : 1; int64_t b : 47; } __attribute__((packed));
struct Odd56 { int64_t a : 33; uint64_t b : 23; } __attribute__((packed));
struct __attribute__((packed)) Packed { uint8_t tag; uint32_t value; uint16_t flags; double d; struct Odd24 o; };
struct Nested { char c; struct Packed p[3]; union { int64_t i; double f; uint8_t bytes[8]; } u; struct Bits b; };

struct S1 { char a; };
struct S3 { char a, b, c; };
struct S8 { int a; float b; };
struct S12 { int a, b, c; };
struct S16 { long a; double b; };
struct S17 { char a[17]; };
struct S40 { long a[5]; };
struct F2 { float x, y; };
struct F4 { float x, y, z, w; };
struct D3 { double x, y, z; };
struct Mix { int i; struct F2 f; short s; };

#define NOINLINE __attribute__((noinline))
NOINLINE struct S1 f1(struct S1 s) { s.a++; return s; }
NOINLINE struct S3 f3(struct S3 s) { struct S3 r = { s.c, s.a, s.b }; return r; }
NOINLINE struct S8 f8(struct S8 s) { s.a *= 2; s.b *= 0.5f; return s; }
NOINLINE struct S12 f12(struct S12 s, int k) { s.a += k; s.c -= k; return s; }
NOINLINE struct S16 f16(struct S16 s) { s.a = -s.a; s.b += 1.25; return s; }
NOINLINE struct S17 f17(struct S17 s, char c) { s.a[16] = c; s.a[0] = s.a[1]; return s; }
NOINLINE struct S40 f40(struct S40 s, long k) { for (int i = 0; i < 5; i++) s.a[i] += k * i; return s; }
NOINLINE struct F2 ff2(struct F2 a, struct F2 b) { struct F2 r = { a.x + b.y, a.y - b.x }; return r; }
NOINLINE struct F4 ff4(struct F4 a, float k) { a.x *= k; a.w -= k; return a; }
NOINLINE struct D3 fd3(struct D3 a, struct D3 b) { struct D3 r = { a.x * b.x, a.y + b.y, a.z - b.z }; return r; }
NOINLINE struct Mix fm(struct Mix a, int x, struct Mix b) { a.i += b.s + x; a.f.x += b.f.y; a.s = (short)b.i; return a; }

NOINLINE void set_bits(struct Bits *b, int v) { b->a = v; b->b = -v; b->c = v * 77; b->d = v; b->e = (unsigned long long)v * 123456789ULL; }
NOINLINE long sum_bits(const struct Bits *b) { return (long)b->a + b->b + b->c + b->d + (long)b->e; }
NOINLINE void odd(int i) {
    struct Odd24 a = { (unsigned)i, (unsigned)i * 1001 };
    struct Odd40 b = { (uint64_t)i * 3, -(int64_t)i * 70001 };
    struct Odd48 c = { (uint64_t)i, -(int64_t)i * 123456789 };
    struct Odd56 d = { -(int64_t)i * 99999, (uint64_t)i * 4097 };
    a.b += 5; b.b -= a.a; c.b ^= 0x5555; d.a += d.b; d.b <<= 3; b.a >>= 2;
    printf("odd %d: %u %u | %llu %lld | %llu %lld | %lld %llu | %zu %zu %zu %zu\n", i, a.a, a.b, (unsigned long long)b.a,
        (long long)b.b, (unsigned long long)c.a, (long long)c.b, (long long)d.a, (unsigned long long)d.b, sizeof a, sizeof b, sizeof c, sizeof d);
    unsigned char raw[8] = { 0 };
    memcpy(raw, &d, sizeof d);
    for (size_t k = 0; k < sizeof d; k++) printf("%02x", raw[k]);
    printf("\n");
}

static struct Nested table[2] = {
    { 'x', { { 1, 0xdeadbeef, 7, 1.5, { 3, 70000 } }, { 2, 5, 6, -2.5, { 1, 2 } } }, { .f = 3.25 }, { 1, -2, 3, -4, 5 } },
    { 'y', { { 9 } }, { .bytes = { 1, 2, 3, 4, 5, 6, 7, 8 } }, { 7, 4095, 1048575, 15, (1ULL << 41) - 1 } },
};

int main(void) {
    printf("%zu %zu %zu %zu\n", sizeof(struct Bits), sizeof(struct Packed), sizeof(struct Nested), offsetof(struct Nested, u));
    for (int i = 0; i < 2; i++) {
        struct Nested n = table[i];
        for (int k = 0; k < 3; k++) printf("%u %u %u %g %u %u;", n.p[k].tag, n.p[k].value, n.p[k].flags, n.p[k].d, n.p[k].o.a, n.p[k].o.b);
        printf(" %c %lld %ld\n", n.c, (long long)n.u.i, sum_bits(&n.b));
    }
    for (int i = -40; i < 5000; i = i * 3 + 101) {
        struct Bits b;
        memset(&b, 0, sizeof b);
        set_bits(&b, i);
        printf("%u %d %u %d %llu -> %ld\n", b.a, b.b, b.c, b.d, (unsigned long long)b.e, sum_bits(&b));
        odd(i);
    }
    struct S1 s1 = f1((struct S1){ 'a' });
    struct S3 s3 = f3((struct S3){ 1, 2, 3 });
    struct S8 s8 = f8((struct S8){ 21, 3.0f });
    struct S12 s12 = f12((struct S12){ 1, 2, 3 }, 10);
    struct S16 s16 = f16((struct S16){ 77, 0.5 });
    struct S17 s17 = { "abcdefghijklmnop" };
    s17 = f17(s17, '!');
    struct S40 s40 = f40((struct S40){ { 1, 2, 3, 4, 5 } }, 100);
    struct F2 f2 = ff2((struct F2){ 1, 2 }, (struct F2){ 3, 4 });
    struct F4 f4 = ff4((struct F4){ 1, 2, 3, 4 }, 2.5f);
    struct D3 d3 = fd3((struct D3){ 1, 2, 3 }, (struct D3){ 4, 5, 6 });
    struct Mix m = fm((struct Mix){ 1, { 2, 3 }, 4 }, 5, (struct Mix){ 6, { 7, 8 }, 9 });
    printf("%c %d%d%d %d %g %d %d %d %ld %g %.17s\n", s1.a, s3.a, s3.b, s3.c, s8.a, s8.b, s12.a, s12.b, s12.c, s16.a, s16.b, s17.a);
    printf("%ld %ld %g %g %g %g %g %g %g %g %d %g %g %d\n", s40.a[0], s40.a[4], f2.x, f2.y, f4.x, f4.z, f4.w, d3.x, d3.y, d3.z, m.i, m.f.x, m.f.y, m.s);
    return 17;
}
