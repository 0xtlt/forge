/* Called by native.rs for each element. */
#include <stdint.h>
uint64_t kernel_mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9e3779b97f4a7c15u;
    return h ^ (h >> 29);
}
double kernel_axpy(double a, double x, double y) { return a * x + y; }
