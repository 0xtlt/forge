#include <stdarg.h>
struct Hfa { _Float16 a, b, c, d; };
struct Hfa llvm_half_hfa(struct Hfa x) {
    return (struct Hfa){x.d, x.c, x.b, x.a};
}
_Float16 llvm_half_scalar(_Float16 x) { return -x; }
double llvm_half_variadic(int n, ...) {
    va_list ap;
    va_start(ap, n);
    double v = va_arg(ap, double);
    va_end(ap);
    return v;
}
