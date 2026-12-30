// Variadic definitions and calls.
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
struct pt { int x, y; };
struct big { long v[4]; };
struct dd { double a, b; };

NOINLINE long sum(int n, ...) {
    va_list ap;
    va_start(ap, n);
    long t = 0;
    while (n-- > 0) t += va_arg(ap, int);
    va_end(ap);
    return t;
}
NOINLINE double mixed(const char *fmt, ...) {
    va_list ap, again;
    va_start(ap, fmt);
    va_copy(again, ap);
    double t = 0;
    for (int pass = 0; pass < 2; pass++) {
        va_list *l = pass ? &again : &ap;
        for (const char *p = fmt; *p; p++) {
            switch (*p) {
            case 'i': t += va_arg(*l, int); break;
            case 'l': t += (double)va_arg(*l, long long); break;
            case 'd': t += va_arg(*l, double); break;
            case 's': t += (double)strlen(va_arg(*l, char *)); break;
            case 'p': t += *va_arg(*l, int *); break;
            case 'P': { struct pt q = va_arg(*l, struct pt); t += q.x * 10 + q.y; break; }
            case 'B': { struct big q = va_arg(*l, struct big); t += (double)(q.v[0] + q.v[3]); break; }
            case 'D': { struct dd q = va_arg(*l, struct dd); t += q.a * q.b; break; }
            }
        }
        t *= 1.5;
    }
    va_end(again);
    va_end(ap);
    return t;
}
NOINLINE int wrap(char *out, size_t n, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    int r = vsnprintf(out, n, fmt, ap);
    va_end(ap);
    return r;
}
NOINLINE int many_fixed(int a, int b, int c, int d, int e, int f, int g, int h, int i, double x, const char *fmt, ...) {
    char buf[100];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    return printf("%d %g %s\n", a + b + c + d + e + f + g + h + i, x, buf);
}

int main(void) {
    char buf[128];
    int five = 5;
    struct pt p = { 3, 4 };
    struct big b = { { 100, 2, 3, 400 } };
    struct dd d = { 1.5, 4 };
    printf("%ld %ld %ld\n", sum(0), sum(3, 1, -2, 30), sum(12, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12));
    printf("%g\n", mixed("idlspd", -3, 2.5, 1LL << 40, "hello", &five, 0.125));
    printf("%g\n", mixed("PBDiPBDd", p, b, d, 9, p, b, d, 0.5));
    printf("%g\n", mixed("ddddddddddiiiiiiii", 1., 2., 3., 4., 5., 6., 7., 8., 9., 10., 1, 2, 3, 4, 5, 6, 7, 8));
    int n = wrap(buf, sizeof buf, "%s-%d-%c-%5.2f-%llx-%%|%-6s|%06d", "str", 42, 'q', 3.14159, 0xfeedfaceULL, "ab", -77);
    printf("%d %s\n", n, buf);
    n = wrap(buf, 8, "%s", "truncated output");
    printf("%d %s\n", n, buf);
    many_fixed(1, 2, 3, 4, 5, 6, 7, 8, 9, 2.25, "%d %s %.3f %ld", 11, "tail", 1.0 / 3, -5L);
    printf("%hhd %hu %d %u %ld %zu %e %a\n", (signed char)-3, (unsigned short)65535, (short)-2, 4000000000u, -1L, sizeof buf, 12345.678, 0.1);
    return (int)sum(2, 40, 2);
}
