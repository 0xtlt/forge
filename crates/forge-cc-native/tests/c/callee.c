#include "api.h"
long shared = 3;

Small small(Small s, int k) {
    s.a += k; s.b -= 2; s.c++;
    return s;
}
Triple triple(Triple t, double v) { t.c += t.a * v; return t; }
Quad quad(Quad t) { return (Quad){t.w, t.z, t.y, t.x}; }
Pair pair(Pair p) { p.s = small(p.s, 12); p.tag += 5; return p; }
Mixed mixed(Mixed m) { m.a -= 0.25; m.b++; return m; }
Big big(Big b, Pair p) {
    b.pair = pair(p); b.n ^= p.tag; b.z += shared;
    return b;
}
Bits bits(Bits u) { u.n ^= 0x0010000000000000UL; return u; }
long spill(long a, long b, long c, long d, long e, long f, long g, Pair p, long h) {
    return a + 2*b + 3*c + 4*d + 5*e + 6*f + 7*g + p.s.a + (long)p.tag + h;
}

#include <stdarg.h>

double total(unsigned n, ...) {
    va_list ap, copy;
    va_start(ap, n);
    va_copy(copy, ap);
    int check = va_arg(copy, int);
    va_end(copy);
    double value = check;
    for (unsigned i = 0; i < n; ++i) {
        int a = va_arg(ap, int);
        double b = va_arg(ap, double);
        value += a * b;
    }
    const char *tail = va_arg(ap, const char *);
    va_end(ap);
    return value + tail[0];
}

int on_stack(int a, int b, int c, int d, int e, int f, int g, int h, Three s, char t) {
    return a + b + c + d + e + f + g + h + s.a + s.b + s.c + t;
}
Unaligned move_double(int a, Unaligned x, int b, double y) {
    x.d += y + a;
    x.tag += b;
    return x;
}
TightDouble scale_double(TightDouble x, double y) {
    x.d *= y;
    return x;
}
Padded move_float(int a, Padded x, int b, float y) {
    x.f += a + b + y;
    return x;
}
TailPadding move_tail(int a, TailPadding x, int b, float y) {
    x.f += a + b + y;
    return x;
}
Padded stack_float(int a, int b, int c, int d, int e, int f, int g, int h,
                   int i, Padded x, int j) {
    x.f += a + b + c + d + e + f + g + h + i + j;
    return x;
}
int update(struct Byte *p, unsigned value) {
    p->bits = value;
    return p->bits + 10 * p->other;
}
void wait_for(volatile struct Device *d) {
    while (!d->flag[0]) {}
}
int change_low(struct Neighbor *p) {
    p->low = 6;
    return p->low;
}

static int digits(AlignedQuad v) {
    return 1000*v.v[0] + 100*v.v[1] + 10*v.v[2] + v.v[3];
}
int stack_hfa(int a, int b, int c, int d, int e, int f, int g, int h, int i,
              double j, double k, double l, double m, double n, double o, double p, double q,
              AlignedQuad v, int tail) {
    return i == 9 && q == 8 && tail == 17 ? digits(v) : -1;
}
int partial_hfa(int a, int b, int c, int d, int e, int f, int g, int h, int i,
                double j, double k, double l, double m, double n, double o,
                AlignedQuad v, double tail) {
    return i == 9 && o == 6 && tail == 17 ? digits(v) : -1;
}
int fp_only_hfa(double a, double b, double c, double d, double e, double f, double g,
                double h, double i, AlignedQuad v, AlignedQuad w, int tail) {
    return i == 9 && tail == 17 ? digits(v) + digits(w) : -1;
}

float lane_sum(Lane a, Lanes b, NextLane c, PackedLane d) {
    return a.f + b.x + b.y.f + c.x + c.y.f + d.x + d.y.f;
}

double on(double (*f)(double), int k) { return f ? f(k) : k; }
int cmpsort(void *p, int (*cmp)(const void *, const void *)) { return cmp(p, p); }

#ifdef __x86_64__
long packet_sum(Packet x, long tail) {
    return tail + x.head + x.body.bits.wide + x.body.tag + x.body.value;
}
#endif
#ifdef __aarch64__
WithBits add_bits(WithBits x, WithSeparator y) {
    x.d += y.d;
    return x;
}
#endif

#include <stdarg.h>
long records(int before, ...) {
    va_list ap;
    va_start(ap, before);
    long v = 0;
    for (int i = 0; i < before; ++i) v += va_arg(ap, int);
    TwoWords x = va_arg(ap, TwoWords);
    int after = va_arg(ap, int);
    ThreeWords y = va_arg(ap, ThreeWords);
    Word z = va_arg(ap, Word);
    double f = va_arg(ap, double);
    va_end(ap);
    return v + x.first.n + 2*x.second + 3*after + 4*y.a + 5*y.b + 6*y.c + 7*z.n + (long)f;
}
long gather(union Source a, int b, int c, int d, int e, int f, union Source g, int h, union Source i, int j, union Source k) {
    return b + c + d + e + f + h + j + *a.number * 100L + *g.number * 1000L + *i.number * 10000L + *k.number * 100000L;
}
