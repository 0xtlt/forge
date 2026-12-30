// What programs may use once the compiler says that it is GCC 5.5: the
// classification of numbers, checked arithmetic and types of the C library.
#include <complex.h>
#include <math.h>
#include <stdio.h>

typedef int word __attribute__((mode(__word__)));
typedef unsigned byte __attribute__((__mode__(__QI__)));
typedef unsigned half __attribute__((mode(HI)));
typedef int pair __attribute__((mode(DI)));
#ifdef __x86_64__
typedef _Complex float quad_complex __attribute__((__mode__(__TC__)));
extern __float128 quad(__float128, quad_complex *);
extern double _Complex pairs[4];
_Static_assert(sizeof(__float128) == 16 && _Alignof(__float128) == 16, "");
_Static_assert(sizeof(quad_complex) == 32 && _Alignof(quad_complex) == 16, "");
_Static_assert(sizeof(float _Complex) == 8 && _Alignof(float _Complex) == 4, "");
_Static_assert(sizeof pairs == 64 && _Alignof(_Complex double) == 8, "");
#endif
_Static_assert(sizeof(word) == 8 && sizeof(byte) == 1 && sizeof(half) == 2 && sizeof(pair) == 8, "");
_Static_assert(__builtin_choose_expr(sizeof(int) == 4, 3, "no") == 3, "");

static const int at_compile_time[] = {
    __builtin_isnan(1.0), __builtin_isinf_sign(-__builtin_inf()), __builtin_isfinite(1e308),
    __builtin_isnormal(1e-40f), __builtin_isnormal(1e-40), __builtin_isless(1, 2.5),
    __builtin_fpclassify(10, 11, 12, 13, 14, 1e-40f), __builtin_fpclassify(10, 11, 12, 13, 14, -0.0),
    __builtin_isunordered(1.0, 2.0), __builtin_islessgreater(1.0, 1.0),
};

#define NOINLINE __attribute__((noinline))
#define SHOW(T, NAME) \
    NOINLINE static void NAME(T x, T y) { \
        printf("%d%d%d%d%d%d", isnan(x), !!isinf(x), isfinite(x), isnormal(x), fpclassify(x), !!signbit(x)); \
        printf("%d", __builtin_isinf_sign(x)); \
        printf("%d%d%d%d%d%d ", isgreater(x, y), isgreaterequal(x, y), isless(x, y), islessequal(x, y), \
               islessgreater(x, y), isunordered(x, y)); \
        printf("%d ", __builtin_fpclassify(1, 2, 3, 4, 5, x) + (__builtin_isnan(x + y) ? 10 : 20)); \
    }
SHOW(float, singles)
SHOW(double, doubles)
NOINLINE static int branches(double x) {
    if (isnan(x)) return 1;
    if (isinf(x)) return x < 0 ? 2 : 3;
    while (!isnormal(x)) { if (x == 0) return 4; x *= 0x1p60; }
    return isgreater(x, 1) && !isunordered(x, 2) ? 5 : 6;
}
static int calls;
static double once(double x) { calls++; return x; }

#define CHECKED(NAME, T, F) \
    NOINLINE static void NAME(T a, T b) { \
        T r; int o = __builtin_##NAME##_overflow(a, b, &r); printf(F " %d ", r, o); \
    }
CHECKED(sadd, int, "%d") CHECKED(saddl, long, "%ld") CHECKED(saddll, long long, "%lld")
CHECKED(uadd, unsigned, "%u") CHECKED(uaddl, unsigned long, "%lu") CHECKED(uaddll, unsigned long long, "%llu")
CHECKED(ssub, int, "%d") CHECKED(ssubl, long, "%ld") CHECKED(ssubll, long long, "%lld")
CHECKED(usub, unsigned, "%u") CHECKED(usubl, unsigned long, "%lu") CHECKED(usubll, unsigned long long, "%llu")
CHECKED(smul, int, "%d") CHECKED(smull, long, "%ld") CHECKED(smulll, long long, "%lld")
CHECKED(umul, unsigned, "%u") CHECKED(umull, unsigned long, "%lu") CHECKED(umulll, unsigned long long, "%llu")

_Pragma("GCC push_options") _Pragma("GCC optimize(\"O3\", \"unroll-loops\")") _Pragma("GCC pop_options")
__attribute__((optimize("no-tree-vectorize"), optimize("O3", "-fno-unroll-loops"), optimize(2)))
NOINLINE static int hinted(const int *p) { int s = 0; for (int i = 0; i < 10; i++) s += p[i]; return s; }

int main(void) {
    static const double values[] = {0.0, -0.0, 1.0, -2.5, 1e-310, -1e-310, 1e-40, 1e39, -1e39, 1e308,
        1.0 / 0.0, -1.0 / 0.0, __builtin_nan(""), 2.2250738585072014e-308, 1.17549435e-38, 1.17549421e-38};
    enum { N = sizeof values / sizeof *values };
    for (int i = 0; i < N; i++) {
        for (int j = 0; j < N; j++) { singles(values[i], values[j]); doubles(values[i], values[j]); }
        printf("%d\n", branches(values[i]));
    }
    printf("%d %d", isnan(once(1)), fpclassify(once(0)) == FP_ZERO);
    printf(" %d\n", calls);
    static const unsigned long long numbers[] = {0, 1, 2, 65535, 65536, 0x7fffffff, 0x80000000, 0xffffffff,
        0x100000000, 0x7fffffffffffffff, 0x8000000000000000, 0xffffffffffffffff};
    for (int i = 0; i < 12; i++) for (int j = 0; j < 12; j++) {
        unsigned long long a = numbers[i], b = numbers[j];
        sadd(a, b); saddl(a, b); saddll(a, b); uadd(a, b); uaddl(a, b); uaddll(a, b);
        ssub(a, b); ssubl(a, b); ssubll(a, b); usub(a, b); usubl(a, b); usubll(a, b);
        smul(a, b); smull(a, b); smulll(a, b); umul(a, b); umull(a, b); umulll(a, b);
        printf("\n");
    }
    for (unsigned i = 0; i < sizeof at_compile_time / sizeof(int); i++) printf("%d ", at_compile_time[i]);
    printf("%d %s\n", hinted(at_compile_time), __builtin_choose_expr(0, 1, "chosen"));
    return 0;
}
