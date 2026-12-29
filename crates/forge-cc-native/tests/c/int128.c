#include <stdio.h>
#include <stdarg.h>
typedef unsigned __int128 W;
typedef __int128 S;
typedef unsigned long long U;
_Static_assert(sizeof(W)==16 && _Alignof(S)==16, "wide layout");
_Static_assert(((W)1 << 127) > (W)~0ULL, "unsigned comparison");
_Static_assert((U)(((W)1 << 91) >> 64) == 1ULL << 27, "high half");
_Static_assert((((S)-7 >> 2) == -2), "signed right shift");
static const W salt = ((W)0xfedcba9876543210ULL << 64) | 0x12345678abcdef91ULL;
static const W m = (W)~0ULL;
__attribute__((noinline)) W mix(unsigned scale, W a, W b, S c) {
    return a*b + (a<<70) + (b>>5) + (W)((c*scale) >> 3);
}
__attribute__((noinline)) W collect(unsigned n, ...) {
    va_list ap;
    va_start(ap, n);
    unsigned tag = va_arg(ap, unsigned);
    W sum = 0;
    for (unsigned i=0; i<n; i++) sum += va_arg(ap,W);
    va_end(ap);
    return sum+tag;
}
int main(int argc, char **argv){
    (void)argv;
    W x=mix(13,(W)argc+73, ((W)1<<91)+15, -((S)1<<79)+5);
    __uint128_t y=collect(3, 5u, x, salt, m);
    __int128_t z=-(S)(x>>2);
    printf("%llu %llu %llu %llu\n",(U)(x>>64),(U)x,(U)(y>>64),(U)y);
    printf("%llu %lld %d %d %d\n",(U)(y/((W)argc+191)),(long long)(z%317),z<0,y>m,(_Bool)(x<<65));
    return 0;
}
