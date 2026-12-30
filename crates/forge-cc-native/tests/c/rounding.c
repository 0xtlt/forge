extern int printf(const char *, ...);

#if !__has_builtin(__builtin_ceil) || !__has_builtin(__builtin_floorf) \
    || !__has_builtin(__builtin_round) || !__has_builtin(__builtin_truncf)
#error missing rounding builtin
#endif

_Static_assert(_Generic(__builtin_floorf(0), float: 1, default: 0), "float");
_Static_assert(_Generic(__builtin_ceil(0), double: 1, default: 0), "double");
#if defined(__APPLE__) && defined(__aarch64__)
#if !__has_builtin(__builtin_ceill)
#error missing binary64 long double builtin
#endif
_Static_assert(_Generic(__builtin_ceill(0), long double: 1, default: 0), "long double");
_Static_assert(_Generic(__builtin_fabsl(0), long double: 1, default: 0), "absolute");
#endif

static volatile double values[] = {
    -0.0, 0.0, -0.5, 0.5, -0.25, 0.25, -2.5, 2.5, 1.5, -1.5,
    0x1p-1074, -0x1p-149, 0x1.fffffffffffffp-2, 0x1.000001p+24, 0x1p+52,
    __builtin_inf(), -__builtin_inf(), __builtin_nan("")
};
static void show(double x) {
    if (__builtin_isnan(x)) printf(" nan");
    else printf(" %a", x);
}
#define SHOW(s) do { \
    show(__builtin_floor##s(x)); show(__builtin_ceil##s(x)); \
    show(__builtin_round##s(x)); show(__builtin_trunc##s(x)); \
    show(__builtin_fabs##s(x)); \
} while (0)
int main(void) {
    for (unsigned i = 0; i < sizeof(values) / sizeof(*values); ++i) {
        double x = values[i];
        SHOW();
        SHOW(f);
#if __has_builtin(__builtin_roundeven)
        show(__builtin_roundeven(x));
        show(__builtin_roundevenf(x));
#endif
#if defined(__APPLE__) && defined(__aarch64__)
        SHOW(l);
        show(__builtin_roundevenl(x));
#endif
        printf("\n");
    }
    int n = 0;
    show(__builtin_floor(values[n++]));
    return n != 1;
}
