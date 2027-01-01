/* Compile the callee separately with the system compiler on SysV x86-64. */
#ifdef CALLEE
#include <stdarg.h>
int vf(int n, ...) {
    va_list ap;
    va_start(ap, n);
    double sum = 0;
    while (n--) sum += va_arg(ap, double);
    va_end(ap);
    return (int)(10 * sum);
}

/* A va_start prologue may only test whether %al is nonzero. */
__asm__(".text\n.globl xmm_count\nxmm_count:\nmovzbl %al, %eax\nret");
#else
int vf();
int printf();
int xmm_count();
int main(void) {
    int (*fp)() = vf;
    if (vf(2, 1.5, 2.5) != 40 || fp(2, 1.5f, 2.5f) != 40) return 1;
    if (xmm_count() != 0 || xmm_count(1, 2.0, 3.0f) != 2) return 2;
    if (xmm_count(1., 2., 3., 4., 5., 6., 7., 8., 9.) != 8) return 3;
    printf("%.2f", 1.5);
    return 0;
}
#endif
