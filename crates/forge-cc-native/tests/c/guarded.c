/* What portable code uses once a feature query says yes. */
int printf(const char *, ...);
#if !__has_attribute(aligned) || !__has_attribute(constructor) || !__has_attribute(visibility) \
    || !__has_builtin(__builtin_assume_aligned) || !__has_attribute(transparent_union) \
    || !__has_attribute(gnu_inline) || !__has_builtin(__builtin_offsetof) || !__has_builtin(__builtin_nan) \
    || !__has_builtin(__builtin_fabs) || !__has_builtin(__builtin_signbit)
#error a supported feature is missing
#endif

static int order[8], count;
static void mark(int n) { order[count++] = n; }

/* The attribute before and on the definition, with and without a priority. */
static void before(void) __attribute__((constructor));
static void before(void) { mark(3); }
__attribute__((constructor(300))) static void third(void) { mark(2); }
__attribute__((__constructor__(101))) void first(void) { mark(0); }
void second(void) __attribute__((constructor(200)));
void second(void);
void second(void) { mark(1); }
/* Defined nowhere: no effect. */
void absent(void) __attribute__((constructor));

static int arguments;
__attribute__((constructor(400))) static int with_arguments(int argc, char **argv) {
    arguments = argc == 1 && argv[0] && !argv[1];
    return 7;
}

int wide(int) __attribute__((aligned(256)));
int wide(int x) { return x + 1; }
__attribute__((aligned(64), noinline)) static int local(int x) { return x * 3; }
__attribute__((aligned)) int plain(int x) { return x - 1; }

__attribute__((visibility("protected"))) int shown = 5;
extern int shown;
__attribute__((visibility("protected"))) int show(int x) { return x + shown; }
int show(int);

struct __attribute__((visibility("default"))) Buffer { _Alignas(32) char bytes[64]; };
enum __attribute__((visibility("default"))) Kind { NONE };
typedef int (*__attribute__((visibility("default"))) Call)(int);
static int calls;
static unsigned long offset(void) { return ++calls * 4ul; }
static int load(const char *p, int o) {
    const int *a = __builtin_assume_aligned(p, 16, 4);
    const int *b = __builtin_assume_aligned(p, 32, o);
    const int *c = __builtin_assume_aligned(p, 4, offset());
    int *d = __builtin_assume_aligned((char *)p, 4, 0);
    return *a + *b * 2 + *c * 4 + *d * 8;
}
static struct Buffer table;

/* A union takes the attribute before its tag, after its members, or from a typedef. */
union After { int *number; const void *any; char *text; } __attribute__((transparent_union));
union __attribute__((__transparent_union__)) Before { int *number; const void *any; };
typedef union { int *number; const void *any; } __attribute__((transparent_union)) Unnamed;
typedef union { int *number; const void *any; } Named __attribute__((transparent_union));
struct Holder { int kind; union Inner { const int *number; void *any; } __attribute__((transparent_union)) value; };
static __attribute__((noinline)) int after(union After u) { return u.any ? *u.number : -1; }
static __attribute__((noinline)) int both(union Before u, Unnamed v) { return *u.number * 10 + *v.number; }
static __attribute__((noinline)) int spilled(int a, int b, int c, int d, int e, int f, int g, int h, const Named u, int i, union Inner v) {
    return a + b + c + d + e + f + g + h + i + *u.number * 100 + *v.number * 1000;
}
static void unions(void) {
    int n = 3, many[2] = {4, 5};
    const int fixed = 6;
    void *any = &n;
    union After u = {.any = &fixed};
    struct Holder holder = {1, {&fixed}};
    int (*call)(union After) = after;
    printf("%d %d %d %d %d %d %d\n", after(&n), after(many), after(&fixed), after(any), after(0), after(u), call(many + 1));
    printf("%d %d\n", both(&n, &fixed), both(many, any));
    printf("%d %d\n", spilled(1, 1, 1, 1, 1, 1, 1, 1, &n, 1, many), spilled(1, 1, 1, 1, 1, 1, 1, 1, any, 1, holder.value));
}

/* The other members only have to be as big as the first one. */
typedef union { int *p; long n; } Argument __attribute__((transparent_union));
typedef union { long n; const int *p; } Reversed __attribute__((transparent_union));
struct Longs { long a, b; };
struct Mixed { long c; const int *d; };
typedef union { struct Longs longs; struct Mixed mixed; } Pair __attribute__((transparent_union));
typedef union { struct Longs *longs; struct Mixed *mixed; const void *any; } Record __attribute__((transparent_union));
static __attribute__((noinline)) long get(Argument a) { return a.n != 0; }
static __attribute__((noinline)) long value(Reversed a, int read) { return read ? *a.p : a.n; }
static __attribute__((noinline)) long pair(Pair p, long k, Pair q) { return p.longs.a * k + q.longs.a + *q.mixed.d; }
static __attribute__((noinline)) long stack(long a, long b, long c, long d, long e, long f, long g, long h, Argument i, Pair j, Argument k) {
    return a + b + c + d + e + f + g + h + i.n * 100 + j.longs.b * 1000 + *k.p * 10000;
}
/* A prototype can name a member instead of the union. */
static int kind(Record);
static int kind(const void *any) { return any != 0; }
static void members(void) {
    int x = 7;
    struct Longs longs = {2, 3};
    struct Mixed mixed = {4, &x};
    long (*call)(Argument) = get;
    printf("%ld %ld %ld %ld\n", get(&x), get(3L), get(0), call(-1L));
    printf("%ld %ld %ld\n", value(-5L, 0), value(&x, 1), value((Reversed){.p = &x}, 1));
    printf("%ld %ld\n", pair(longs, 10, mixed), stack(1, 1, 1, 1, 1, 1, 1, 1, 9L, longs, &x));
    printf("%d %d %d\n", kind(&longs), kind(&mixed), kind(0));
}

struct Part { short s; int b[4]; };
struct Whole { char k; struct Part c; struct Part d[3]; long m[2][5]; };
static __attribute__((noinline)) unsigned long inner(int i) { return __builtin_offsetof(struct Whole, c.b[i]); }
static __attribute__((noinline)) unsigned long indices(long i, unsigned char j) { return __builtin_offsetof(struct Whole, d[i].b[j]); }
static char bound[__builtin_offsetof(struct Whole, d[1].b[2])];
static void offsets(void) {
    int i = 1;
    unsigned long once = __builtin_offsetof(struct Whole, m[i++][2]);
    printf("%lu %lu %lu %lu\n", inner(0), inner(3), indices(0, 1), indices(2, 3));
    printf("%lu %d %lu\n", once, i, (unsigned long)sizeof bound);
}

static double magnitude = __builtin_fabs(-1.5), sums[2] = {__builtin_fabs(1.0 - 3.5) + 1, -__builtin_fabs(-0.0)};
static float single = __builtin_fabsf(-0.1f);
static int negative = __builtin_signbit(-1.0) != 0;
static double quiet = __builtin_nan("0x12"), behind = __builtin_nan((""));
static __attribute__((noinline)) double tagged(const char *tag) { return __builtin_nan(tag); }
static unsigned long bits(double x) {
    union { double value; unsigned long bits; } u = {x};
    return u.bits;
}
static void constants(void) {
    printf("%g %g %lx %g %d\n", magnitude, sums[0], bits(sums[1]), single, negative);
    printf("%lx %lx %lx %lx\n", bits(quiet), bits(behind), bits(tagged("")), bits(tagged("33")));
}

/* GNU C uses the first body only to inline it, and always emits the last. */
extern __inline__ __attribute__((gnu_inline)) int twice(int x) { return 2 * x; }
int twice(int x) { return x + x; }
__inline__ __attribute__((gnu_inline)) int thrice(int x) { return 3 * x; }

/* Where the attributes have no effect, with a warning. */
typedef int Plain __attribute__((weak));
struct Ignored { int first __attribute__((noinline)), second; } __attribute__((used));
union Tall { int small; void *big; } __attribute__((transparent_union));
static __attribute__((noinline)) int tall(union Tall t) { return t.small; }
static int ignored(void) __attribute__((packed));
static int ignored(void) {
    int n __attribute__((used)) = 4;
    Plain m = 5;
    struct Ignored s = {n, m};
    return tall((union Tall){s.second}) + s.first;
}

/* Other spellings of the arguments. */
struct Widest { char byte; } __attribute__((aligned(__BIGGEST_ALIGNMENT__)));
struct Default { char byte; } __attribute__((aligned()));
/* GCC's maximum depends on the enabled vector extensions. */
_Static_assert(sizeof(struct Widest) == __BIGGEST_ALIGNMENT__, "explicit alignment");
__attribute__((visibility(("hidden")))) int spelled = sizeof(struct Default);

int main(void) {
    unions();
    members();
    offsets();
    constants();
    printf("%d %d %d %d\n", twice(4), thrice(5), ignored(), spelled);
    printf("%d:", count);
    for (int i = 0; i < count; i++) printf(" %d", order[i]);
    printf(" %d\n", arguments);
    printf("%lu %lu %lu\n", (unsigned long)wide % 256, (unsigned long)local % 64, (unsigned long)plain % 16);
    printf("%d %d %d %d\n", ((Call)wide)(1), local(2), plain(3), show(4));
    for (int i = 0; i < 64; i++) table.bytes[i] = i;
    int sum = load(table.bytes + 4, 4);
    printf("%d %d\n", sum, calls);
    return 0;
}
