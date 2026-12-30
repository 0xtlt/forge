#include <stdio.h>
#include <stdint.h>

typedef struct { unsigned char a, b, c, d; } __attribute__((aligned(4))) Color;
static unsigned total;
static Color current = { 12, 43, 23, 55 };
static Color *location(void) { ++total; return &current; }
static void show(Color c) {
    printf("%u %u %u %u\n", (unsigned)c.a, (unsigned)c.b, (unsigned)c.c, (unsigned)c.d);
}
#define SCALAR(T) do { \
    T dst = 8, src = 13, out; \
    __atomic_load(&dst, &out, __ATOMIC_ACQUIRE); \
    printf("%d ", (int)out); \
    __atomic_store(&dst, &src, __ATOMIC_RELEASE); \
    src = 9; \
    __atomic_exchange(&dst, &src, &out, __ATOMIC_RELAXED); \
    int a = __atomic_compare_exchange(&dst, &out, &src, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE); \
    src = 21; \
    int b = __atomic_compare_exchange(&dst, &out, &src, 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED); \
    printf("%d %d %d %d\n", (int)dst, (int)out, a, b); \
} while(0)

int main(void) {
    SCALAR(unsigned char);
    SCALAR(short);
    SCALAR(int);
    SCALAR(long);
    SCALAR(float);
    SCALAR(double);
    Color old, other = { 9, 8, 7, 6 }, wanted = { 100, 99, 98, 97 };
    __atomic_load(location(), &old, __ATOMIC_ACQUIRE);
    show(old);
    __atomic_store(location(), &other, __ATOMIC_RELEASE);
    __atomic_exchange(location(), &wanted, &old, __ATOMIC_ACQ_REL);
    show(old);
    int ok = __atomic_compare_exchange(location(), &old, &other, 0,
        __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    show(old);
    printf("%d %u\n", ok, total);
    ok = __atomic_compare_exchange(location(), &old, &other, 0,
        __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE);
    show(current);
    printf("%d %u\n", ok, total);
    union { double d; unsigned long long bits; } actual, expected, desired, copy;
    actual.bits = 0x8000000000000000ULL;
    expected.bits = 0;
    desired.bits = 0x7ff8000012345678ULL;
    int a = __atomic_compare_exchange(&actual.d, &expected.d, &desired.d, 0,
        __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    int b = __atomic_compare_exchange(&actual.d, &expected.d, &desired.d, 0,
        __ATOMIC_SEQ_CST, __ATOMIC_RELAXED);
    __atomic_load(&actual.d, &copy.d, __ATOMIC_SEQ_CST);
    printf("%d %d %llx %llx\n", a, b, expected.bits, copy.bits);
    const volatile unsigned input = 68;
    unsigned output = 0;
    __atomic_load(&input, &output, __ATOMIC_ACQUIRE);
    printf("%u\n", output);
    int n = 0, m = 1, *p = &n, *q = &m, *r = 0;
    __atomic_exchange(&p, &q, &r, __ATOMIC_ACQUIRE);
    printf("%d %d\n", *p, *r);
}
