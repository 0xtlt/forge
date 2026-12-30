#include "hfa.h"
#include <stdarg.h>

static unsigned sum(uint8x16_t a, uint8x16_t b) { return vaddlvq_u8(a) * 3 + vaddlvq_u8(b) * 5 + vgetq_lane_u8(a, 1) + vgetq_lane_u8(b, 14); }

double regs(F1 a, F2 b, H3 c, D2 d) { return a.a + b.a * 2 + b.b * 3 + (double)c.a * 4 + (double)c.b * 5 + (double)c.c * 6 + d.a * 7 + d.b * 8; }
double floats(FULL, float x, F2 a, _Float16 y, F4 b, float z) {
    return d0 + d7 + x + a.a * 2 + a.b * 3 + (double)y * 4 + b.a.a * 5 + b.a.b * 6 + b.b.a * 7 + b.b.b * 8 + z * 9;
}
double halves(FULL, _Float16 x, H2 a, H3 b, _Float16 y) {
    return d0 + d7 + (double)x + (double)a.a * 2 + (double)a.b * 3 + (double)b.a * 4 + (double)b.b * 5 + (double)b.c * 6 + (double)y * 7;
}
double doubles(FULL, float x, D2 a, float y, D2 b) { return d0 + d7 + x + a.a * 2 + a.b * 3 + y * 4 + b.a * 5 + b.b * 6; }
unsigned vectors(FULL, double x, P2 a, float y, V2 b, float z) { return (unsigned)(d0 + d7 + x + y * 7 + z * 11) + sum(a.a, a.b) * 17 + sum(b.a, b.b); }
unsigned after(FULL, long a, long b, long c, long d, long e, long f, long g, long h, signed char i, F2 j, signed char k, P2 l) {
    return (unsigned)(d0 + d7 + a + h * 2 + i * 3 + j.a * 5 + j.b * 7 + k * 11) + sum(l.a, l.b);
}
#ifdef ONE_MEMBER
double ones(FULL, float x, F1 a, _Float16 y, H1 b, float z) { return d0 + d7 + x + a.a * 2 + (double)y * 3 + (double)b.a * 4 + z * 5; }
unsigned packed_ones(FULL, float x, P1 a, long b, float y, P1 c, float z) {
    return (unsigned)(d0 + d7 + x + b * 3 + y * 5 + z * 7) + sum(a.a, c.a) * 11;
}
#endif
#ifndef NO_VA_ARG
int mixed(FULL, float x, F2 a, _Float16 y, ...) {
    va_list ap;
    va_start(ap, y);
    int i = va_arg(ap, int);
    double d = va_arg(ap, double);
    va_end(ap);
    return (int)(d0 + d7 + x + a.a * 2 + a.b * 3 + (double)y * 4 + i * 5 + d * 6);
}
#endif
