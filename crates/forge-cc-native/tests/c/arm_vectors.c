#include "arm_vectors.h"

D sum10(D a, D b, D c, D d, D e, D f, D g, D h, D i, D j) {
    return a + b + c + d + e + f + g + h + i + j;
}
struct d_pair shuffle_d(struct d_pair p) {
    return (struct d_pair){p.b, p.a + p.b};
}
struct q_pair shuffle_q(struct q_pair p) {
    return (struct q_pair){{p.v[1], p.v[0] ^ p.v[1]}};
}
struct mixed_vec mix(struct mixed_vec p) {
    p.a *= 2.0;
    p.b += (D){7, 9};
    return p;
}
F multiply(F a, F b) { return a * b; }
B flip(B a) { return ~a; }
D bits(unsigned long n) { return (D)n; }
unsigned long long data(D a) { return (unsigned long long)a; }
Q large_bits(unsigned __int128 n) { return (Q)n; }
unsigned __int128 large_data(Q a) { return (unsigned __int128)a; }
