#include <stdatomic.h>
#include <stdio.h>

static int seen[6];
static memory_order order(memory_order o) { ++seen[o]; return o; }
static int weak(void) { ++seen[1]; return 0; }

int main(void) {
    _Atomic int a = 0;
    atomic_store_explicit(&a, 11, order(memory_order_release));
    int b = atomic_fetch_add_explicit(&a, 2, order(memory_order_acq_rel));
    int c = atomic_load_explicit(&a, order(memory_order_acquire));
    int old = 13;
    int d = atomic_compare_exchange_strong_explicit(
        &a, &old, 4, order(memory_order_release), order(memory_order_relaxed));
    atomic_thread_fence(order(memory_order_acquire));
    int n = 21;
    int j = __atomic_load_n(&n, order(memory_order_consume));
    __atomic_store_n(&n, 24, order(memory_order_release));
    int k = __atomic_exchange_n(&n, 25, order(memory_order_relaxed));
    int expected = 26;
    int e = __atomic_compare_exchange_n(&n, &expected, 30, weak(),
        order(memory_order_seq_cst), order(memory_order_acquire));
    int first = __atomic_fetch_add(&n, 100, order(memory_order_acq_rel));
    __atomic_signal_fence(order(memory_order_acq_rel));
    unsigned char flag = 1;
    __atomic_clear(&flag, order(memory_order_release));
    int f = __atomic_test_and_set(&flag, order(memory_order_acquire));
    volatile int selected = __ATOMIC_RELAXED;
    int l = __atomic_load_n(&n, (seen[5]++, selected));
    printf("%d %d %d %d %d %d %d %d %d %d %d %d %d\n",
           a, b, c, d, n, j, k, e, expected, first, flag, f, l);
    for (int i = 0; i < 6; ++i) printf("%d\n", seen[i]);
}
