#include <stdint.h>
#include <stdio.h>
#include <stdbool.h>
#include <limits.h>

static int convert(unsigned char b, signed char a, short k, bool yes) {
    return a * 100 + b + (k >> 3) + yes;
}

static unsigned bump(void) {
    static unsigned calls;
    return ++calls;
}

int main(void) {
    volatile uint32_t limit = UINT32_MAX;
    uint32_t sum = limit + 9u;
    unsigned short s = 65534;
    s += 7;
    int a = -139;
    long l = -21;
    unsigned long w = 0xff123456789aff00UL;
    printf("%d %u %d %d %ld %lu %d\n", convert(250, -3, -321, 17), sum,
           a / 9, a % 9, l + sum, (w << 4) ^ (w >> 19), s * 3);
    printf("%d %d %ld %d %d %d\n", -1 < 5u, -1L < 5u, (long)(int8_t)255,
           (int)(0u - 3u), (int)(~(unsigned char)0), (int)(-4.9));
    float f = 1.25f;
    double d = f * 3 + 0.125;
    _Bool t = d > 1.0;
    int v = 7;
    int y = (v++, v * v);
    int z = 0;
    int r = (0 && ++z) || (v && ++z);
    printf("%.3f %.3f %d %d %d %d %d\n", f, d, t, y, z, r, sizeof(v++) == 4);
    unsigned first = bump();
    printf("%u %u %d\n", first, bump(), v);
    int data[16];
    struct triple { int x[3]; } triples[16];
    volatile int index = 11;
    printf("%ld %ld %ld\n", data + index - data, data - (data + index),
           triples - (triples + index));
    return 17;
}
