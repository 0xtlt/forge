// Floating point: conversions, comparisons with NaN, rounding, libm.
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define NOINLINE __attribute__((noinline))
static uint64_t dbits(double d) { uint64_t u; memcpy(&u, &d, 8); return d != d ? 0x7ff8000000000000ULL : u; }
NOINLINE int cmps(double a, double b) {
    return (a < b) | (a <= b) << 1 | (a > b) << 2 | (a >= b) << 3 | (a == b) << 4 | (a != b) << 5 | !(a < b) << 6 | !(a >= b) << 7
        | !!isunordered(a, b) << 8 | !!islessgreater(a, b) << 9 | !!isless(a, b) << 10 | !(a > b) << 11 | !(a <= b) << 12;
}
NOINLINE int cmpf(float a, float b) { return (a < b) | (a >= b) << 1 | !(a == b) << 2 | !!isunordered(a, b) << 3; }
NOINLINE int classify(double d) { return !!isnan(d) | !!isinf(d) << 1 | !!isfinite(d) << 2 | !!isnormal(d) << 3 | !!signbit(d) << 4 | (fpclassify(d) & 15) << 5; }
NOINLINE double rounding(double d) { return floor(d) * 3 + ceil(d) * 5 + trunc(d) * 7 + round(d) * 11 + rint(d) * 13 + nearbyint(d) * 17; }
NOINLINE float roundf_all(float d) { return floorf(d) * 3 + ceilf(d) * 5 + truncf(d) * 7 + roundf(d) * 11 + rintf(d) * 13; }
NOINLINE double libm(double a, double b) {
    return fmod(a, b) + fabs(a) + copysign(a, -b) + fmin(a, b) * 2 + fmax(a, b) * 4 + sqrt(fabs(b)) + fma(a, b, 0.5);
}
NOINLINE float libmf(float a, float b) { return fmodf(a, b) + fabsf(a) + copysignf(a, -b) + fminf(a, b) + fmaxf(a, b) + sqrtf(fabsf(b)); }
NOINLINE double trans(double x) { return pow(x, 1.5) + exp(x / 10) + log(x) + sin(x) + cos(x) + exp2(x / 4) + log2(x) + log10(x); }
NOINLINE long long to_ints(double d) { return (int)d + (long long)d * 3 + (unsigned)(d < 0 ? 0 : d) + (short)(int)d + (long long)(unsigned long long)(d < 0 ? -d : d); }
NOINLINE double from_ints(int a, unsigned b, long long c, unsigned long long d, unsigned char e, short f) { return a + (double)b * 2 + (double)c * 3 + (double)d + (float)e + (float)f; }
NOINLINE float narrow(double d) { return (float)d; }
NOINLINE double poly(const double *c, int n, double x) {
    double r = 0;
    for (int i = n - 1; i >= 0; i--) r = r * x + c[i];
    return r;
}

int main(void) {
    const double v[] = { 0.0, -0.0, 1.0, -1.5, 2.5, 3.5, -2.5, 0.1, 1e10, -1e18, 1e300, DBL_MIN / 4, INFINITY, -INFINITY, NAN, 0.49999999999999994, 4503599627370497.5 };
    const int n = sizeof v / sizeof v[0];
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) printf("%x.%x ", cmps(v[i], v[j]), cmpf((float)v[i], (float)v[j]));
        printf("\n%x %016llx %a %a\n", classify(v[i]), (unsigned long long)dbits(rounding(v[i])), (double)narrow(v[i]), v[i]);
        if (fabs(v[i]) < 1e6) printf("%lld %a\n", to_ints(v[i]), (double)roundf_all((float)v[i]));
    }
    for (int i = 2; i < 9; i++) printf("%a %a\n", libm(v[i], v[i + 1]), (double)libmf((float)v[i], (float)v[10 - i]));
    for (int i = 1; i < 6; i++) printf("%.9g\n", trans(i * 0.75));
    printf("%a %a\n", from_ints(-7, 4000000000u, -123456789012LL, 18446744073709551615ULL, 200, -300), from_ints(1, 2, 3, 4, 5, 6));
    const double c[] = { 1, -0.5, 0.25, -0.125, 0.0625 };
    printf("%a %.17g %g\n", poly(c, 5, 1.1), 1.0 / 3, (double)FLT_MAX);
    float acc = 0;
    for (int i = 1; i < 2000; i++) acc += 1.0f / (float)i;
    printf("%a\n", (double)acc);
    return 0;
}
