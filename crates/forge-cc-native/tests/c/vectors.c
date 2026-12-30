// Vectors of GNU C on x86-64. Built whole, or as the functions (PART 1) and
// their caller (PART 2), so that two compilers have to agree on the calls.
#include <stdio.h>
#if PART == 2
#define DEFINE(HEAD, ...) HEAD;
#else
#define DEFINE(HEAD, ...) HEAD { __VA_ARGS__ }
#endif
#define FN __attribute__((noinline))
#define AVX __attribute__((noinline, target("avx")))
#define AVX2 __attribute__((noinline, target("avx2")))

typedef int v4si __attribute__((vector_size(16)));
typedef unsigned v4su __attribute__((__vector_size__(16)));
typedef float v4sf __attribute__((vector_size(16)));
typedef double v2df __attribute__((vector_size(16)));
typedef short v8hi __attribute__((vector_size(16)));
typedef unsigned char v16qu __attribute__((vector_size(16)));
typedef long long v2di __attribute__((__vector_size__(16), __may_alias__));
typedef long long v2di_u __attribute__((__vector_size__(16), __may_alias__, __aligned__(1)));
typedef int v8si __attribute__((vector_size(32)));
typedef float v8sf __attribute__((vector_size(32)));
typedef double v4df __attribute__((vector_size(32)));
typedef int v8si_u __attribute__((vector_size(32), aligned(4)));

struct Tail { v4si v; int n; };
struct One { v4si v; };
union Longs { v4si v; long l[2]; };
union Doubles { v4si v; double d[2]; };
struct Nested { char c; v4si v; union { v2di q; unsigned char b[16]; } u; };
struct __attribute__((packed)) Packed { char c; v4si v; };
/* Elements that are not aligned, whatever their type says. */
struct __attribute__((packed)) Row { char c; v4si v[2], m[2][2]; struct One one[2]; };

DEFINE(FN v4si add(v4si a, v4si b), return a + b * 3;)
DEFINE(FN v4si bits(v4si a, v4si b), return ((a ^ b) | (a & ~b)) - (-a >> 2) + (b << 1);)
DEFINE(FN v4si divide(v4si a, v4si b), return a / b + a % b;)
DEFINE(FN v4su divide_unsigned(v4su a, v4su b), return a / b + (a >> b);)
DEFINE(FN v4si compare(v4sf a, v4sf b), return (a < b) + (a == b) * 2 + (a != b) * 4 - (a >= b) * 8;)
DEFINE(FN struct One set(struct One a, int k), a.v[k] += 100; return a;)
DEFINE(FN union Longs longs(union Longs a), a.l[1]++; return a;)
DEFINE(FN union Doubles doubles(union Doubles a, double x), a.d[0] += x; return a;)
DEFINE(FN struct Tail tail(int z, struct Tail a, v4si q), a.v += q; a.n += z; return a;)
DEFINE(FN v2df mixed(int a, double b, v2df c, long d, float e, v4sf f),
    return c * b + (v2df){a, d} + (double)e + f[2];)
DEFINE(FN v2di load(const unsigned char *p), return *(const v2di_u *)p;)
DEFINE(FN void store(unsigned char *p, v2di v), *(v2di_u *)p = v;)
DEFINE(FN v4si many(v4si a, v4si b, v4si c, v4si d, v4si e, v4si f, v4si g, v4si h, v4si i, int z, v4si j),
    return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8 - i * j * z;)
DEFINE(FN v4si call(v4si (*f)(v4si, v4si), v4si a, v4si b), return f(b, a) - a;)
DEFINE(FN struct Packed packed(struct Packed p), p.v += p.c; return p;)
DEFINE(FN v4si elements(const struct Row *r, v4si a, int i),
    a += r->v[1]; a ^= r->v[i]; a += r->m[1][i]; a -= r->one[i].v; return a + r->one[1].v;)
DEFINE(FN void set_elements(struct Row *r, v4si a, int i),
    r->v[1] = a; r->v[i] += a; r->m[1][i] = a - 1; r->one[i].v = a * 2;)
DEFINE(AVX v8si negate(v8si a, int k), a[k] = 7; return -a;)
DEFINE(AVX v4df wide_many(v4df a, v4df b, v4df c, v4df d, v4df e, v4df f, v4df g, v4df h, double x, v4df i),
    return a + b * 2 + c * 3 + d * 4 + e * 5 + f * 6 + g * 7 + h * 8 - i * x;)
DEFINE(AVX void caller(double *o),
    v4df a = {1, 2, 3, 4}; a = wide_many(a, a, a, a, a, a, a, a + 1, 0.5, a * a);
    v8si n = {1, 2, 3, 4, 5, 6, 7, 8}; n = negate(n, 5);
    for (int i = 0; i < 4; i++) o[i] = a[i] + n[i] * n[i + 4];)
DEFINE(AVX2 void wide(int *o, const int *i),
    v8si a = *(const v8si_u *)i; v8si b = a * a + 5;
    v8sf f = {1, 2, 3, 4, 5, 6, 7, 8}; f = f / 2 + 1;
    b += (v8si)(f > 3.0f); b ^= b >> 3; *(v8si_u *)o = b;)

#if PART != 1
static const v4si constant = {1, -2, 3};
static v2df table[2] = {{1.5, 2.5}, {3.5}};
static struct Nested nested = {1, {4, 5, 6, 7}, {{8, 9}}};
static struct Packed unaligned = {1, {7, 8, 9, 10}};
static v16qu bytes[] = {{0, 0, 0, 9, 200}, {1}};
static void show(const char *name, v4si v) {
    printf("%s %d %d %d %d\n", name, v[0], v[1], v[2], v[3]);
}
static v4si evaluated(int *n) { ++*n; return (v4si){*n, *n, *n, *n}; }
int main(int argc, char **argv) {
    v4si a = {10, -20, 30, -40}, b = {3, 4, -5, 6};
    show("add", add(a, b)); show("bits", bits(a, b)); show("divide", divide(a, b));
    show("unsigned", (v4si)divide_unsigned((v4su)a, (v4su)b));
    show("compare", compare((v4sf){1, 2, 3, __builtin_nanf("")}, (v4sf){2, 2, 1, 1}));
    show("set", set((struct One){a}, 2).v); show("longs", longs((union Longs){a}).v);
    union Doubles d = doubles((union Doubles){.d = {1, 2}}, 3);
    struct Tail t = tail(4, (struct Tail){a, 3}, b);
    v2df m = mixed(1, 2.5, table[0], 4, 5.5f, (v4sf){0, 0, 9});
    show("tail", t.v); printf("%d %g %g %g %g\n", t.n, d.d[0], d.d[1], m[0], m[1]);
    unsigned char buf[40];
    for (int i = 0; i < 40; i++) buf[i] = i * 7;
    store(buf + 19, load(buf + 1));
    for (int i = 0; i < 40; i++) printf("%d ", buf[i]);
    show("many", many(a, b, a, b, a, b, a, b, a, 2, b)); show("call", call(bits, a, b));
    show("constant", constant); show("nested", nested.v); show("packed", packed(unaligned).v);
    unaligned.v = a; nested.u.q += 1; bytes[1] = bytes[0] + 1;
    printf("%d %d %d %d %d\n", unaligned.v[1], nested.u.b[0], nested.u.b[8], bytes[1][3], bytes[1][4]);
    static struct Row row;
    set_elements(&row, a, argc); set_elements(&row, b, argc - 1);
    show("elements", elements(&row, a, argc)); show("last", row.one[argc].v);
    v16qu z = (v16qu)a; z += 1; z[argc] |= 64;
    v8hi h = (v8hi)z >> 1; h -= h[0];
    printf("%d %d %d %d\n", z[0], z[1], (z == 255)[4], h[2]);
    int n = 0;
    v4si e = argc ? evaluated(&n) : b; e += evaluated(&n); e[evaluated(&n)[0] & 3]++;
    show("once", e); show("if", argc > 5 ? a : b);
    v4si all = {0}, one = {0, 0, 5}; all += argc; show("lanes", all + one);
    printf("%d %d %d %d %d\n", n, (int)_Alignof(v4si), (int)_Alignof(v2di_u), (int)sizeof(v8si), (int)sizeof nested);
    if (argv[1]) {
        int in[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8}, out[9] = {0}; double o[4];
        wide(out + 1, in + 1); caller(o);
        for (int i = 0; i < 9; i++) printf("%d ", out[i]);
        printf("%g %g %g %g\n", o[0], o[1], o[2], o[3]);
    }
    return 0;
}
#endif
