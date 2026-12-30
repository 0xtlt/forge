// What Clang calls for `__builtin_mul_overflow` on two `__int128`. It is in
// compiler-rt and not in libgcc, which a Clang of a Linux distribution links.
__attribute__((weak)) __int128 __muloti4(__int128 a, __int128 b, int *overflow) {
    unsigned __int128 x = a < 0 ? -(unsigned __int128)a : (unsigned __int128)a;
    unsigned __int128 y = b < 0 ? -(unsigned __int128)b : (unsigned __int128)b;
    unsigned __int128 largest = ((unsigned __int128)1 << 127) - ((a < 0) == (b < 0));
    *overflow = x != 0 && y > largest / x;
    return (__int128)((unsigned __int128)a * (unsigned __int128)b);
}
