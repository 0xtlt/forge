#include <stdio.h>
#if __STDC_VERSION__ >= 202311L
#include <stdbool.h>
#if defined(bool) || defined(true) || defined(false)
#error C23 keywords must not be macros
#elifndef __STDC_VERSION__
#error missing language version
#elifdef __STDC__
#if !true || false || 0b1'1 != 3
#error wrong preprocessor value
#endif
#endif
static_assert(_Generic(true, bool: 1, default: 0));
static_assert(0b11'01 == 13);
alignas(16) static int a;
#define F(x) typeof(x)
static bool check(void) {
    F(a) n = 1'000;
    return n == 1000 && true && !false && alignof(int) == 4;
}
#else
static int check(void) { return 1; }
#endif
int main(void) {
    printf("%ld %d\n", (long)__STDC_VERSION__, (int)check());
    return 0;
}
