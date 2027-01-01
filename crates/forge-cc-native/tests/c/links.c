#include <stdio.h>
#include <stdarg.h>
__attribute__((weak,visibility("default"))) int callback(int n) { return n+3; }
__attribute__((noinline,unused)) static int sq(int x) { return x*x; }
static __attribute__((format(printf,1,2))) int logline(const char *fmt,...) {
    va_list ap; va_start(ap,fmt); int n=vprintf(fmt,ap); va_end(ap); return n;
}
#if defined(__APPLE__)
__attribute__((section("__DATA,__custom"),aligned(16)))
#else
__attribute__((section(".custom"),aligned(16)))
#endif
int mark=51;
__attribute__((always_inline)) static inline int f(int n) { return sq(callback(n)); }
int main(void) {
    int n=logline("%d/%d\n",f(17),mark);
    return n!=7;
}
