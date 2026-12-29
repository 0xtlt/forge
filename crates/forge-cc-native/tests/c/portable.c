typedef int ZeroBound[0];
_Static_assert(sizeof(int[0]) == 0, "zero bound");
_Static_assert(sizeof(const ZeroBound) == 0, "qualified zero bound");
_Static_assert(!__builtin_types_compatible_p(int[0], int[1]), "different bounds");
#include <stdatomic.h>
#include <stddef.h>

typedef enum State State;
typedef State Alias;
enum State { NEG = -1, POS = 1 };
typedef enum State State;
_Static_assert(__builtin_types_compatible_p(Alias, State), "forward typedef");
_Static_assert((Alias)-1 < 0, "delayed signed representation");
_Static_assert(sizeof(struct {}) == 0, "empty struct");
_Static_assert(sizeof(union { int a[0]; }) == 0, "empty union");
struct Opaque;
struct Opaque make_opaque(void);
struct Buffer { unsigned len; union { char bytes[0]; short words[0]; } tail; };
_Static_assert(offsetof(struct Buffer, tail) == 4, "tail alignment");
_Static_assert(__builtin_types_compatible_p(const State, int), "signed representation");
_Static_assert(!__builtin_types_compatible_p(int *, const int *), "nested qualification");
_Static_assert(!__builtin_types_compatible_p(int[3], int *), "no array decay");
typedef int Matrix[2][3];
_Static_assert(__builtin_types_compatible_p(const int[3], int[3]), "const array");
_Static_assert(__builtin_types_compatible_p(volatile int[3], int[3]), "volatile array");
_Static_assert(__builtin_types_compatible_p(const int[2][3], int[2][3]), "nested array");
_Static_assert(__builtin_types_compatible_p(volatile Matrix, Matrix), "array typedef");
_Static_assert(__builtin_types_compatible_p(int *const[2], int *[2]), "const pointer array");
_Static_assert(!__builtin_types_compatible_p(const int *[2], int *[2]), "array of pointers");
_Static_assert(!__builtin_types_compatible_p(const int (*)[2], int (*)[2]), "pointer to array");
_Static_assert(!__builtin_types_compatible_p(const int[2][3], int[2][4]), "nested bounds");
void *memcpy(void *,const void *,unsigned long);
void *memmove(void *,const void *,unsigned long);
static double inf = 1.0 / 0.0;

#define CHECK(T) do { \
    _Atomic(T) x = 1; T expected = 0; \
    if (atomic_fetch_add(&x, 7) != 1 || atomic_fetch_sub(&x, 1) != 8) return 1; \
    if (atomic_fetch_and(&x, 3) != 7 || atomic_fetch_or(&x, 8) != 3) return 2; \
    if (atomic_fetch_xor(&x, 1) != 11 || atomic_exchange(&x, 12) != 10) return 3; \
    if (atomic_compare_exchange_strong(&x, &expected, 9) || expected != 12) return 4; \
    if (!atomic_compare_exchange_strong(&x, &expected, 13) || expected != 12) return 5; \
    if (atomic_load(&x) != 13) return 6; \
    atomic_store(&x, 42); if (x != 42) return 7; \
} while (0)

static int dispatch(unsigned i) {
    static void *const targets[] = { &&zero, [1 ... 6] = &&many, &&last };
    goto *targets[i++];
zero: return i;
many: return 100 + i;
last: return 200 + i;
}

static int scratch(unsigned n) {
    unsigned char *p[4];
    for (unsigned i = 0; i < 4; ++i) {
        p[i] = __builtin_alloca(n + i);
        p[i][n - 1] = i;
        if (((unsigned long)p[i] & 15) != 0) return 1;
    }
    for (unsigned i = 0; i < 4; ++i)
        if (p[i][n - 1] != i) return 2;
    return __builtin_frame_address(0) == NULL;
}
#define HAS(X) __has_builtin(__builtin_ ## X)
#if !HAS(ctzll) || !HAS(clz) || !HAS(popcountl) || !HAS(bswap32) || !HAS(expect)
#error missing bit or prediction builtin
#endif
#if __has_builtin(__unknown_operation)
#error unsupported builtin
#endif
_Static_assert(sizeof(__builtin_expect(1, 0)) == sizeof(long), "long prediction");
static int predict(int x) {
    if (__builtin_expect(x++ == 0, 0)) return x;
    return __builtin_expect(x, -1) ? 2 * x : 13;
}
static int predictions;
static struct { int value; } forecast;
enum { PRED_SIZE = __builtin_expect(3, predictions) };
static int table[__builtin_expect(PRED_SIZE + 1, predictions & 3)];
static int *second = table + __builtin_expect(1, predictions);
struct Width { unsigned bits : __builtin_expect(5, !predictions); };
static long wide = __builtin_expect(0x100000002L, (long)predictions);
static double real = __builtin_expect(-3.0, predictions);
_Static_assert(__builtin_expect(0xffffffffu + 2u, predictions) == 1, "unsigned wrap");
_Static_assert(__builtin_expect((unsigned char)258, predictions + 1) == 2, "converted prediction");
_Static_assert(__builtin_expect(__builtin_expect(4, predictions), predictions != 1) == 4,
               "nested prediction");
_Static_assert(__builtin_expect(1, __builtin_expect(forecast.value, 0)) == 1, "nested hint");
static int constant_predictions(int n) {
    static int limit = __builtin_expect(31, n ? n : predictions);
    struct Width w = { 31 };
    switch (n) {
    case __builtin_expect(4, n):
        return sizeof(table) != 4 * sizeof(int) || w.bits != limit ||
               wide != 0x100000002L || real != -3.0 || second != &table[1];
    default: return 1;
    }
}
static int hint(int n) { ++predictions; return n; }
static long dynamic(long x, int n) { return __builtin_expect(x, n); }
static int runtime_predictions(void) {
    volatile int v = 2, flag = 1;
    int i = -3;
    long x = __builtin_expect(i++, hint(v++));
    if (x != -3 || predictions != 1 || i != -2 || v != 3) return 1;
    if (!__builtin_expect(flag, (v = 9)) || v != 9) return 2;
    if (__builtin_expect(!flag, v && hint(0))) return 3;
    if (predictions != 2 || dynamic(0x100000002L, v) != 0x100000002L) return 4;
    if (__builtin_expect(x, 0 && hint(5)) != x) return 5;
    if (predictions != 2) return 6;
    return 0;
}
static unsigned long bits(unsigned long seed) {
    unsigned long a = 0, b = 0;
    for (unsigned i = 0; i < 64; ++i) {
        if ((seed >> i) & 1) {
            a |= 1UL << i;
            b ^= ((seed + i) & 1) << i;
        }
    }
    return a ^ b;
}

int main(void) {
    if (constant_predictions(4)) return 105;
    if (runtime_predictions()) return 104;
    if (predict(0) != 1 || predict(-1) != 13 || predict(3) != 8) return 101;
    unsigned long v = 0xd38175bed97ab321UL;
    if (bits(v) != (v & 0xaaaaaaaaaaaaaaaaUL)) return 102;
    if (__builtin_ctzll(v) != 0 || __builtin_clz(8) != 28 ||
        __builtin_popcountl(37) != 3 || __builtin_bswap32(1) != 0x01000000) return 103;
    CHECK(unsigned char); CHECK(unsigned short); CHECK(unsigned); CHECK(unsigned long);
    if (dispatch(0) != 1 || dispatch(3) != 104 || dispatch(7) != 208) return 8;
    if (scratch(1) || scratch(256) || scratch(4096)) return 9;
    if (!__builtin_signbit(-0.0) || __builtin_signbitf(0.0f)) return 10;
    if (inf <= 0x1p1023 || 0x1.8P+1 != 3.0 || 0x1p-149f <= 0) return 11;
    char out[9] = {0};
    int i = 0;
    if (memcpy(out + i++, "abcde", 5) != out || i != 1) return 12;
    if (memmove(out + 1, out, 5) != out + 1 || out[5] != 'e' || out[2] != 'b') return 13;
    __builtin_bzero(out + 2, 3);
    if (out[1] != 'a' || out[2] || out[4] || out[5] != 'e') return 14;
    struct Buffer b = { .len = 9 };
    return ((struct Buffer)b).len != 9;
}
