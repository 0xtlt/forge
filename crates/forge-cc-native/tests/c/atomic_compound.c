#include <stdio.h>
#include <stdatomic.h>

static int pointed, added;
static _Atomic int value = 81;
static _Atomic int *target(void) { ++pointed; return &value; }
static int factor(void) { ++added; return 3; }

#define OPERATIONS(T, x) do { \
    _Atomic(T) a = (x); \
    T plus = (a += 5); \
    T product = (a *= 3); \
    T minus = (a -= 3); \
    T divided = (a /= 2); \
    T remain = (a %= 257); \
    T shift = (a <<= 2); \
    T other = (a >>= 1); \
    T set = (a |= 7); \
    T clear = (a &= 0xff); \
    T change = (a ^= 3); \
    printf("%lld %lld %lld %lld %lld %lld %lld %lld %lld %lld %lld\n", \
      (long long)plus, (long long)product, (long long)minus, (long long)divided, \
      (long long)remain, (long long)shift, (long long)other, (long long)set, \
      (long long)clear, (long long)change, (long long)a); \
} while(0)

int main(void) {
    OPERATIONS(unsigned char, 220);
    OPERATIONS(short, 523);
    OPERATIONS(unsigned, 4000000000U);
    OPERATIONS(long, 1234567890123L);
    int q = (*target() /= factor());
    int r = (*target() += factor());
    int s = (value *= 0.75);
    printf("%d %d %d %d %d %d\n", q, r, s, pointed, added, value);

    _Atomic(_Bool) b = 0;
    int a0 = b++, a1 = ++b, a2 = b--;
    b = 1;
    int a3 = --b;
    b--;
    printf("%d %d %d %d %d\n", a0, a1, a2, a3, b);

    struct field { int a, b, c; } array[32];
    _Atomic(struct field *) p = array + 7;
    struct field *old = p++;
    struct field *next = --p;
    struct field *forward = ++p;
    struct field *back = p--;
    printf("%ld %ld %ld %ld %ld\n", old-array, next-array, forward-array,
           back-array, atomic_load(&p)-array);
#ifdef __APPLE__
    old = atomic_fetch_add(&p, -3);
    next = atomic_fetch_sub_explicit(&p, 2, memory_order_relaxed);
    printf("%ld %ld %ld\n", old-array, next-array, atomic_load(&p)-array);
#endif
}
