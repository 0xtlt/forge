#include "arm_vectors.h"

_Static_assert(sizeof(D) == 8 && _Alignof(D) == 8, "D register");
_Static_assert(sizeof(Q) == 16 && _Alignof(Q) == 16, "Q register");
_Static_assert(sizeof(struct q_pair) == 32, "vector array");
int main(void) {
    D a = {1, 2}, b = {7, 11};
    D c = sum10(a, a, a, a, a, b, b, b, b, b);
    if (c[0] != 40 || c[1] != 65) return 1;
    struct d_pair d = shuffle_d((struct d_pair){a, b});
    if (d.a[1] != 11 || d.b[0] != 8 || d.b[1] != 13) return 2;
    Q x = {11, 12, 13, 14}, y = {71, 72, 73, 74};
    struct q_pair q = shuffle_q((struct q_pair){{x, y}});
    if (q.v[0][3] != 74 || q.v[1][1] != (12 ^ 72)) return 3;
    struct mixed_vec m = mix((struct mixed_vec){2.75, a});
    if (m.a != 5.5 || m.b[0] != 8 || m.b[1] != 11) return 4;
    F f = multiply((F){2.0f,-1.0f}, (F){1.25f,3.0f});
    if (f[0] != 2.5f || f[1] != -3.0f) return 5;
    B g = flip((B){1,2,3,4,5,6,7,8});
    if (g[0] != 254 || g[7] != 247) return 6;
    if (data(bits(0xff800a4577032281UL)) != 0xff800a4577032281UL) return 7;
    unsigned __int128 w = ((unsigned __int128)88 << 92) | 71;
    if (large_data(large_bits(w)) != w) return 8;
    volatile struct { D lo, hi; } pair = {a, b};
    pair.lo = c;
    if (pair.hi[0] != 7 || pair.hi[1] != 11) return 9;
    D t = (D)(a < b);
    if (t[0] != ~0u || t[1] != ~0u) return 10;
    D u = c / b;
    if (u[0] != 5 || u[1] != 5) return 11;
    return 0;
}
