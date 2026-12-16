#include <stdarg.h>
#include <stdint.h>

struct Large { uint64_t v[3]; };
struct Pair { double a, b; };
extern double forge_pair(struct Pair);
extern struct Large forge_large(uint64_t, uint64_t);
extern unsigned forge_stack(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint8_t, uint8_t);
extern int forge_variadic(int);
extern unsigned forge_atomic(_Atomic unsigned *);
extern int forge_asm(void);

int c_variadic(int tag, ...) {
    va_list args;
    va_start(args, tag);
    int x = va_arg(args, int);
    va_end(args);
    return tag + x;
}

struct LargePair { uint64_t a, b; };
extern uint64_t forge_spilled_pair(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, struct LargePair, uint64_t);
extern double forge_calls_spilled_pair(void);

double c_spilled_pair(double a, double b, double c, double d, double e, double f, double g, struct Pair pair, double tail) {
    return a + b + c + d + e + f + g + 2 * pair.a + 3 * pair.b + 7 * tail;
}

typedef uint32_t Vec2 __attribute__((vector_size(8)));
typedef uint32_t Vec4 __attribute__((vector_size(16)));
struct SmallVectors { Vec2 a, b; };
struct LargeVectors { Vec4 a, b; };
extern struct LargeVectors forge_swap_large_vectors(struct LargeVectors);
extern uint32_t forge_calls_vector_sum(void);

uint32_t c_vector_sum(double a, double b, double c, double d, double e, double f, double g, struct SmallVectors p, uint32_t tail) {
    return (uint32_t)(a + b + c + d + e + f + g) + p.a[0] + 2*p.a[1] + 3*p.b[0] + 4*p.b[1] + tail;
}

uint64_t c_next_u64(va_list args) { return va_arg(args, uint64_t); }
extern uint64_t forge_variadic_definition(uint64_t, ...);
extern uint64_t forge_crowded_variadic(uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint64_t, uint8_t, ...);
extern uint64_t forge_variadic_wide(uint64_t, ...);

int main(void) {
    uint32_t last = 19;
    unsigned __int128 wide = ((unsigned __int128)13 << 64) | 17;
    struct LargeVectors vectors = forge_swap_large_vectors((struct LargeVectors){{2, 3, 5, 7}, {11, 13, 17, 19}});
    _Atomic unsigned n = 9;
    struct Large value = forge_large(6, 3);
    return !(forge_variadic_definition(7, 11ULL, 13.0, 17ULL) == 411 &&
             forge_crowded_variadic(1, 2, 3, 4, 5, 6, 7, 8, 9, 111ULL, 7.0) == 127 &&
             forge_variadic_wide(0, 11ULL, wide, &last) == 60 &&
             value.v[0] == 6 && value.v[1] == 3 && value.v[2] == 5 &&
             forge_pair((struct Pair){1.0, 2.5}) == 3.5 &&
             forge_stack(0, 0, 0, 0, 0, 0, 0, 0, 4, 9) == 13 &&
             forge_variadic(41) == 42 && forge_atomic(&n) == 9 && n == 10 &&
             forge_spilled_pair(1, 2, 3, 4, 5, 6, 7, (struct LargePair){8, 9}, 10) == 141 &&
             forge_calls_spilled_pair() == 141 && forge_asm() == 7 &&
             vectors.a[0] == 11 && vectors.a[3] == 19 && vectors.b[0] == 2 && vectors.b[3] == 7 &&
             forge_calls_vector_sum() == 142);
}
