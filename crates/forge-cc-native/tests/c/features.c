// Feature queries, prefetches, expanded library calls, promises about control
// flow, and optimization next to a function that calls setjmp.
#include <setjmp.h>
#include <stdio.h>
#include <string.h>

#define HAS_ATTRIBUTE(X) __has_attribute(X)
#define PLACED aligned
#define noinline something_else
#if !HAS_ATTRIBUTE(always_inline) || !HAS_ATTRIBUTE(__noinline__) || !HAS_ATTRIBUTE(packed) \
    || !__has_attribute(PLACED) || !__has_attribute(__format__) || !__has_attribute(cold)
#error a supported attribute is missing
#endif
#if __has_attribute(noinline) || __has_attribute(no_such_attribute) || __has_attribute(_packed_)
#error an unknown attribute is reported
#endif
#undef noinline
#if !__has_builtin(__builtin_prefetch) || !__has_builtin(__builtin_memcpy) \
    || !__has_builtin(__builtin_unreachable) || __has_builtin(__builtin_no_such_thing)
#error wrong builtin query
#endif

static int steps;
static const int *step(const int *p) {
    steps++;
    return p + 1;
}
__attribute__((noinline)) static unsigned long walk(const int *p, int n) {
    unsigned long sum = 0;
    for (int i = 0; i < n; i++) {
        __builtin_prefetch(p + i + 64);
        __builtin_prefetch(p + i, 1, 0);
        __builtin_prefetch(p - i, 0, 1);
        __builtin_prefetch(step(p), 0, 2);
        sum = sum * 3 + p[i];
    }
    __builtin_prefetch(0);
    static short table[4];
    __builtin_prefetch(table);
    __builtin_prefetch(walk);
    return sum;
}

struct Block { unsigned char b[40]; };
__attribute__((noinline)) static void *fill(struct Block *p, int value) {
    return memset(p, value, sizeof *p);
}
__attribute__((noinline)) static void *copy(struct Block *p, const struct Block *q) {
    return (char *)memcpy(p, q, 33) + 1;
}
__attribute__((noinline)) static void shift(struct Block *p, int by) {
    memmove(p->b + by, p->b, 20);
    memmove(p->b, p->b + 3, 17);
}
__attribute__((noinline)) static void *variable(struct Block *p, int value, size_t n) {
    return memset(p, value, n);
}
__attribute__((noinline)) static unsigned hash(const struct Block *p) {
    unsigned h = 0;
    for (size_t i = 0; i < sizeof *p; i++) h = h * 131 + p->b[i];
    return h;
}

__attribute__((noinline)) static int pick(int x) {
    switch (x & 3) {
    case 0: return 5;
    case 1: if (x < 0) goto out; return 9;
    case 2: x += 4; __attribute__((fallthrough));
    case 3: __attribute__((__fallthrough__)); case 7: goto out;
    default: __builtin_unreachable();
    }
out: __attribute__((unused));
    __attribute__((aligned(16))) int copy = x;
    return copy;
}

static jmp_buf env;
static int square(int x) { return x * x; }
__attribute__((noinline)) static int fails(int x) {
    if (x > 2) longjmp(env, x);
    return square(x) + 1;
}
__attribute__((noinline)) static int guarded(int n) {
    volatile int done = 0;
    int code = setjmp(env);
    if (code) return done * 100 + code;
    for (int i = 0; i < n; i++) {
        fails(i);
        done += square(i) + 1;
    }
    return done;
}
__attribute__((noinline)) static int plain(int n) {
    int sum = 0;
    for (int i = 0; i < n; i++) sum += square(i) ^ pick(i);
    return sum;
}

int main(void) {
    int numbers[50];
    struct Block a, b;
    for (int i = 0; i < 50; i++) numbers[i] = i * i - 7;
    unsigned long total = walk(numbers, 40);
    printf("%lu %d\n", total, steps);
    int same = fill(&a, 0x1234) == &a;
    printf("%d %u\n", same, hash(&a));
    for (int i = 0; i < 40; i++) a.b[i] = i * 7;
    fill(&b, -1);
    same = copy(&b, &a) == b.b + 1;
    printf("%d %u\n", same, hash(&b));
    shift(&b, 5);
    printf("%u\n", hash(&b));
    same = variable(&b, 0x1ff, 11) == &b;
    printf("%d %u\n", same, hash(&b));
    same = variable(&b, 3, 0) == &b;
    printf("%d %u\n", same, hash(&b));
    printf("%d %d %d %d\n", pick(0), pick(1), pick(2), pick(7));
    printf("%d %d\n", guarded(3), guarded(9));
    printf("%d\n", plain(20));
    return 0;
}
