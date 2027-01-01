#include <stdatomic.h>

#define START 0
#line START "source.c"
_Static_assert(__LINE__ == 0, "line zero");
_Static_assert(__LINE__ == 1, "line increment");

static _Thread_local int tls = 4;
static __thread int other;
static int initialized;
static void __attribute__((constructor)) start(void) { initialized = tls + 2; }
static int sum(int template, int class, int namespace, int constexpr) {
    return template + class + namespace + constexpr;
}
static int arrays(int n) {
    int a[n++], b[n];
    int *p = __builtin_assume_aligned(a, 4);
    for (int i = 0; i < n-1; ++i) p[i] = i;
    b[n-1] = p[n-2];
    return n == 18 && sizeof a == 17*sizeof(int) && sizeof b == 18*sizeof(int)
        && b[n-1] == 16;
}

int main(void) {
    if (initialized != 6 || other || sum(2, 3, 5, 7) != 17 || !arrays(17)) return 1;
    unsigned char bytes[4] = {1, 2, 3, 4};
    int i = 0, j = 1, k = 2, r = 5;
    __asm__ volatile("" : "+m"(bytes[i++]), "+r"(r) : "m"(bytes[j++]));
    __asm__ volatile("" : "=m"(bytes[k++]));
    if (i != 1 || j != 2 || k != 3 || r != 5) return 2;

    _Atomic int a = 1;
    int expected = 0;
    if (atomic_fetch_add_explicit(&a, 4, memory_order_relaxed) != 1) return 3;
    if (atomic_compare_exchange_weak_explicit(&a, &expected, 9,
            memory_order_release, memory_order_relaxed) || expected != 5) return 4;
    if (!atomic_compare_exchange_strong_explicit(&a, &expected, 8,
            memory_order_acq_rel, memory_order_acquire)) return 5;
    if (a-- != 8 || ++a != 8) return 6;
    if (atomic_fetch_xor_explicit(&a, 1, memory_order_seq_cst) != 8) return 7;
    int *ptr = &tls;
    _Atomic(int *) next = &other;
    if (atomic_exchange_explicit(&next, ptr, memory_order_acq_rel) != &other) return 8;
    if (!atomic_compare_exchange_strong(&next, &ptr, &other)) return 9;
    atomic_thread_fence(memory_order_seq_cst);
    if (atomic_load_explicit(&next, memory_order_consume) != &other) return 10;
    _Atomic(_Bool) b = 0;
    atomic_store_explicit(&b, 1, memory_order_release);
    if (!atomic_load_explicit(&b, memory_order_acquire)) return 11;
    long total = 0, old = 1;
    if (__atomic_add_fetch(&total, 3, __ATOMIC_RELAXED) != 3) return 12;
    if (__atomic_compare_exchange_n(&total, &old, 4, 0,
            __ATOMIC_SEQ_CST, __ATOMIC_ACQUIRE) || old != 3) return 13;
    return __atomic_load_n(&total, __ATOMIC_ACQUIRE) != 3;
}
