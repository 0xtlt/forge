#include <stdio.h>
#include <stddef.h>
#include <stdint.h>
#include <stdarg.h>

#define EMIT(fmt, ...) printf(fmt, ##__VA_ARGS__)
#define SUM(first, rest...) ((first) + (rest))
#define ONCE(a) __extension__ ({ __typeof__(a) saved = (a); saved + 1; })

struct Packet {
    unsigned short key : 5;
    signed short delta : 10;
    unsigned : 0;
    union {
        struct { int low, high; };
        long pair;
    };
    unsigned long flags : 43;
    unsigned char last : 3;
    unsigned char bytes[];
};
_Static_assert(_Alignof(struct Packet) == 8, "LP64 alignment");
_Alignas(32) static unsigned char page[35];

static __inline__ int classify(int x) {
    static void *const targets[] = { &&zero, &&one, &&two };
    goto *targets[x % 3];
zero:
    return 40;
one:
    return 41;
two:
    return 42;
}

static int numbers(int count, ...) {
    __builtin_va_list args, copy;
    __builtin_va_start(args, count);
    __builtin_va_copy(copy, args);
    int acc = __builtin_va_arg(copy, int);
    __builtin_va_end(copy);
    for (int i = 0; i < count; ++i) acc += __builtin_va_arg(args, int);
    __builtin_va_end(args);
    return acc;
}

static __attribute__((noinline)) void arithmetic(unsigned n, long x) {
    unsigned sum;
    long sub, prod;
    int a = __builtin_add_overflow(n, 5u, &sum);
    int b = __builtin_sub_overflow(x, 2L, &sub);
    int c = __builtin_mul_overflow(x, 3L, &prod);
    printf("%d %u %d %ld %d %ld\n", a, sum, b, sub, c, prod);
    printf("%d %d %d %x %x %lx\n", __builtin_ctz(n), __builtin_clz(n),
           __builtin_popcountll(n), __builtin_bswap16(n), __builtin_bswap32(n),
           (unsigned long)__builtin_bswap64(n));
}

int main(void) {
    _Alignas(16) char text[16];
    __builtin_memset(text, 0, sizeof text);
    __builtin_memcpy(text, "tests", 5);
    int n = 2;
    int x = ONCE(n++);
    EMIT("extensions\n");
    EMIT("%d %d %d %d %d %d\n", n, x, SUM(3, 4), __builtin_constant_p(3 * 2),
         __builtin_expect(__builtin_memcmp(text, "tests", 6) == 0, 1) != 0, numbers(3, 2, 4, 8));
    printf("%d %d %d %zu %zu\n", classify(0), classify(1), classify(5),
           (size_t)page % 32, (size_t)text % 16);
    struct Packet p = {0};
    p.low = 17;
    p.high = -7;
    p.key = 29;
    p.delta = -271;
    p.flags = 0x123456789abUL;
    p.last = 7;
    printf("%zu %zu %zu %d %d %ld %lu %d\n", sizeof(p), offsetof(struct Packet, high),
           offsetof(struct Packet, bytes), p.key, p.delta, p.pair, (unsigned long)p.flags, p.last);
    arithmetic(0xfffffffeU, -9223372036854775807L);
    arithmetic(1024, 1234);
    return 0;
}
