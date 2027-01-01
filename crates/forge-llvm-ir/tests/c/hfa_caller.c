#include "hfa.h"

int main(void) {
    for (int n = 1; n < 6; n++) {
        F2 f = { n + 0.5f, n * 3 };
        F4 g = { { n * 5, n * 7 }, { n * 11, n * 13 } };
        H2 h = { n, n * 2 + 0.5f };
        H3 k = { n * 3, n * 5, n * 7 };
        D2 d = { n * 1.25, n * 17 };
        P2 p = { vdupq_n_u8(n), vdupq_n_u8(n * 9) };
        V2 v = { vdupq_n_u8(n * 19), vdupq_n_u8(n * 21) };
        p.a[1] = v.b[14] = n * 23;
        printf("%g %g %g %g\n", regs((F1){ n }, f, k, d), floats(1, 2, 3, 4, 5, 6, 7, 8, n, f, n * 2, g, n * 3),
               halves(1, 2, 3, 4, 5, 6, 7, 8, n, h, k, n * 3), doubles(1, 2, 3, 4, 5, 6, 7, 8, n, d, n * 2, (D2){ d.b, d.a }));
        printf("%u %u\n", vectors(1, 2, 3, 4, 5, 6, 7, 8, n, p, n * 2, v, n * 3), after(1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4, 5, 6, 7, 8, n, f, -n, p));
#ifdef ONE_MEMBER
        printf("%g %u\n", ones(1, 2, 3, 4, 5, 6, 7, 8, n, (F1){ n * 3 }, n * 5, (H1){ n * 7 }, n * 9),
               packed_ones(1, 2, 3, 4, 5, 6, 7, 8, n, (P1){ p.a }, n * 3, n * 5, (P1){ p.b }, n * 7));
#endif
#ifndef NO_VA_ARG
        printf("%d\n", mixed(1, 2, 3, 4, 5, 6, 7, 8, n, f, n * 2, n * 3, n * 0.5));
#endif
    }
}
