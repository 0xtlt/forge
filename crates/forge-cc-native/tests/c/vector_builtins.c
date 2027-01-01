#include <stdio.h>
typedef unsigned char u8x8 __attribute__((vector_size(8)));
typedef signed char i8x8 __attribute__((vector_size(8)));
typedef unsigned char u8x16 __attribute__((vector_size(16)));
typedef unsigned short u16x8 __attribute__((vector_size(16)));
typedef short i16x8 __attribute__((vector_size(16)));
typedef int i32x4 __attribute__((vector_size(16)));
typedef float f32x4 __attribute__((vector_size(16)));

static unsigned left, right;
static u8x8 lo(unsigned x) { ++left; return (u8x8){x, 240, 1, 2, 128, 254, 255, 0}; }
static u8x8 hi(unsigned x) { ++right; return (u8x8){128, x, 3, 4, 5, 6, 7, 8}; }

int main(void) {
    unsigned result = 0;
    for (unsigned i = 0; i < 256; ++i) {
        u8x16 a = __builtin_shufflevector(lo(i), hi(i ^ 127), 0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15);
        u8x8 b = __builtin_shufflevector(a, a, 0, 2, 6, 8, 9, 3, 10, 12);
        u16x8 c = __builtin_convertvector(b, u16x8);
        i16x8 s = __builtin_convertvector((i8x8)b, i16x8);
        u8x8 d = __builtin_convertvector(c + (u16x8)s, u8x8);
        u8x8 e = __builtin_shufflevector(d, d, 7, 6, 5, 4, 3, 2, 1, 0);
        for (int j = 0; j < 8; ++j)
            result = 31u * result + b[j] + s[j] + c[j] + d[j] + e[j];
        i32x4 vi = { (int)i, -55, 6, 17 };
        f32x4 vf = __builtin_convertvector(vi, f32x4);
        vi = __builtin_convertvector(vf * 2.5f, i32x4);
        for (int j = 0; j < 4; ++j) result = 17u * result + vi[j];
    }
    printf("%u %u %u\n", result, left, right);
    return left != 256 || right != 256;
}
