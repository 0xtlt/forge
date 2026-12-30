typedef unsigned D __attribute__((vector_size(8)));
typedef unsigned Q __attribute__((vector_size(16)));
typedef unsigned char B __attribute__((vector_size(8)));
typedef float F __attribute__((vector_size(8)));
struct d_pair { D a, b; };
struct q_pair { Q v[2]; };
struct mixed_vec { double a; D b; };

D sum10(D, D, D, D, D, D, D, D, D, D);
struct d_pair shuffle_d(struct d_pair);
struct q_pair shuffle_q(struct q_pair);
struct mixed_vec mix(struct mixed_vec);
F multiply(F, F);
B flip(B);
D bits(unsigned long);
unsigned long long data(D);
Q large_bits(unsigned __int128);
unsigned __int128 large_data(Q);
