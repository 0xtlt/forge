#include <stdio.h>
#define OPERATIONS(T) do { \
    T x = 25; \
    T a = __atomic_sub_fetch(&x, 7, __ATOMIC_RELAXED); \
    T b = __atomic_fetch_and(&x, 15, __ATOMIC_ACQ_REL); \
    T c = __atomic_xor_fetch(&x, 21, __ATOMIC_RELEASE); \
    T d = __atomic_fetch_or(&x, 1, __ATOMIC_ACQUIRE); \
    T e = __atomic_nand_fetch(&x, 7, __ATOMIC_SEQ_CST); \
    T f = __sync_fetch_and_xor(&x, 42); \
    T g = __sync_fetch_and_or(&x, 64); \
    T h = __sync_and_and_fetch(&x, 15); \
    T i = __sync_lock_test_and_set(&x, 1); \
    __sync_lock_release(&x); \
    int ok = __sync_bool_compare_and_swap(&x, 0, 9); \
    T j = __sync_val_compare_and_swap(&x, 0, 99); \
    printf("%u %u %u %u %u %u %u %u %u %d %u %u\n", (unsigned)a, (unsigned)b, (unsigned)c, (unsigned)d, (unsigned)e, (unsigned)f, (unsigned)g, (unsigned)h, (unsigned)i, ok, (unsigned)j, (unsigned)x); \
} while(0)
int main(void) {
    OPERATIONS(unsigned char);
    OPERATIONS(unsigned short);
    OPERATIONS(unsigned);
    OPERATIONS(unsigned long);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    __sync_synchronize();
    return 0;
}
