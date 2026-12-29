/* Unions of a vector and of what shares its first half. Built whole, or as
   the functions (PART 1) and their caller (PART 2), so that two compilers
   have to agree on the calls. A floating argument follows each union: its
   register tells how many of them the union took. */
#include <stdio.h>
#if PART == 2
#define DEFINE(HEAD, ...) HEAD;
#else
#define DEFINE(HEAD, ...) HEAD { __VA_ARGS__ }
#endif
#define FN __attribute__((noinline))

typedef long long v2di __attribute__((vector_size(16)));
typedef float v4sf __attribute__((vector_size(16)));

/* One register: the vector has both halves. */
union Double { v2di v; double d; };
union Float { v2di v; float f; };
union Floats { v2di v; float f[2]; };
union First { double d; v4sf v; };
union Inner { struct { float f[1]; } s; v2di v; union Double u; };
struct Outer { union Floats u; };
struct Array { union Double u[1]; };
/* Two of them: something else is in the second half. */
union Doubles { v2di v; double d[2]; };
union Three { v2di v; float f[3]; };
union Long { v2di v; long l; };
union Second { v2di v; struct { double d; long l; } s; };

/* The bytes of a union and the arguments around it, in one number. */
#if PART != 2
static unsigned long long mix(const void *p, double x, float y, long z) {
    const unsigned char *b = p;
    unsigned long long h = 14695981039346656037ull;
    for (int i = 0; i < 16; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h * 31 + (unsigned long long)(x * 8) * 7 + (unsigned long long)(y * 8) * 5 + z;
}
#endif

#define FUNCTIONS(N, T) \
    DEFINE(FN unsigned long long take_##N(T u, double y), return mix(&u, y, 0, 0);) \
    DEFINE(FN unsigned long long among_##N(int a, double x, T u, float y, long z, T w, double t), \
        return mix(&u, x, y, z) + 3 * mix(&w, t, a, z);) \
    /* The last ones find no register. */ \
    DEFINE(FN unsigned long long many_##N(T a, T b, T c, T d, double x, T e, T f, T g, double y, T h, double z), \
        return mix(&a, x, y, 1) + 3 * mix(&b, z, 0, 2) + 5 * mix(&c, 0, 0, 3) + 7 * mix(&d, 0, 0, 4) \
            + 11 * mix(&e, 0, 0, 5) + 13 * mix(&f, 0, 0, 6) + 17 * mix(&g, 0, 0, 7) + 19 * mix(&h, 0, 0, 8);) \
    DEFINE(FN T give_##N(double y, T u, double z), \
        unsigned char *b = (unsigned char *)&u; b[1] ^= (int)y; b[9] ^= (int)z; return u;) \
    DEFINE(FN unsigned long long through_##N(T (*f)(double, T, double), T u, double y), \
        u = f(y, u, y + 1); return mix(&u, y, 0, 0);)

FUNCTIONS(double, union Double)
FUNCTIONS(float, union Float)
FUNCTIONS(floats, union Floats)
FUNCTIONS(first, union First)
FUNCTIONS(inner, union Inner)
FUNCTIONS(outer, struct Outer)
FUNCTIONS(array, struct Array)
FUNCTIONS(doubles, union Doubles)
FUNCTIONS(three, union Three)
FUNCTIONS(long, union Long)
FUNCTIONS(second, union Second)

#if PART != 1
#define TRY(N, T) do { \
    T u[8]; \
    for (int i = 0; i < 8; i++) \
        for (int j = 0; j < 16; j++) ((unsigned char *)&u[i])[j] = i * 29 + j * 7 + 1; \
    printf(#N " %llx %llx %llx", take_##N(u[0], 2.5), among_##N(3, 4.5, u[1], 5.5f, 6, u[2], 7.5), \
        many_##N(u[0], u[1], u[2], u[3], 8.5, u[4], u[5], u[6], 9.5, u[7], 10.5)); \
    T r = give_##N(11, u[3], 12); \
    for (int j = 0; j < 16; j++) printf(" %d", ((unsigned char *)&r)[j]); \
    printf(" %llx\n", through_##N(give_##N, u[5], 13)); \
} while (0)
int main(void) {
    TRY(double, union Double); TRY(float, union Float); TRY(floats, union Floats);
    TRY(first, union First); TRY(inner, union Inner); TRY(outer, struct Outer);
    TRY(array, struct Array); TRY(doubles, union Doubles); TRY(three, union Three);
    TRY(long, union Long); TRY(second, union Second);
    return 0;
}
#endif
