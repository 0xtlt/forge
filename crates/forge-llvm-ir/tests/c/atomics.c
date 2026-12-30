// C11 atomics, legacy __sync/__atomic builtins, threads.
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>

static _Atomic int counter;
static _Atomic uint64_t wide;
static _Atomic unsigned char tiny;
static _Atomic short small;
static _Atomic double dsum;
static _Atomic float fsum;
static atomic_flag lock = ATOMIC_FLAG_INIT;
static int guarded;
static _Atomic(int *) shared;
static atomic_bool flag;

static void *worker(void *arg) {
    int id = (int)(intptr_t)arg;
    for (int i = 0; i < 2000; i++) {
        atomic_fetch_add(&counter, 1);
        atomic_fetch_add_explicit(&wide, 0x100000001ULL, memory_order_relaxed);
        tiny += 3;
        small--;
        dsum += 0.5;
        fsum += 1.0f;
        while (atomic_flag_test_and_set_explicit(&lock, memory_order_acquire)) {}
        guarded += id;
        atomic_flag_clear_explicit(&lock, memory_order_release);
    }
    return 0;
}

__attribute__((noinline)) int cas(_Atomic int *p, int want, int set) {
    int e = want;
    int ok = atomic_compare_exchange_strong(p, &e, set);
    return ok * 1000 + e;
}
__attribute__((noinline)) long legacy(volatile long *p) {
    long r = __sync_fetch_and_add(p, 5);
    r += __sync_add_and_fetch(p, 7);
    r += __sync_val_compare_and_swap(p, 12, 99);
    r += __sync_bool_compare_and_swap(p, 99, 3);
    r += __atomic_fetch_nand(p, 6, __ATOMIC_SEQ_CST);
    r += __atomic_exchange_n(p, 1234, __ATOMIC_ACQ_REL);
    r += __atomic_load_n(p, __ATOMIC_ACQUIRE);
    __atomic_store_n(p, 17, __ATOMIC_RELEASE);
    __sync_synchronize();
    atomic_signal_fence(memory_order_seq_cst);
    atomic_thread_fence(memory_order_acquire);
    return r + *p;
}

int main(void) {
    pthread_t t[4];
    for (int i = 0; i < 4; i++) pthread_create(&t[i], 0, worker, (void *)(intptr_t)(i + 1));
    for (int i = 0; i < 4; i++) pthread_join(t[i], 0);
    printf("%d %llx %d %d %g %g %d\n", counter, (unsigned long long)wide, tiny, small, dsum, (double)fsum, guarded);
    _Atomic int x = 5;
    int hit = cas(&x, 5, 6), miss = cas(&x, 5, 7);
    printf("%d %d %d\n", hit, miss, x);
    long l = 0;
    printf("%ld\n", legacy(&l));
    _Atomic int bits = 0xff00;
    int a = atomic_fetch_or(&bits, 0x0f), b = atomic_fetch_and(&bits, 0xf0f), c = atomic_fetch_xor(&bits, -1), d = atomic_exchange(&bits, 9);
    printf("%x %x %x %x %d\n", a, b, c, d, bits);
    int v = 3;
    atomic_store(&shared, &v);
    *atomic_load(&shared) += 4;
    flag = v == 7;
    printf("%d %d\n", v, flag);
    _Atomic int64_t s64 = -10;
    s64 *= 3;
    s64 /= 4;
    s64 <<= 2;
    _Atomic uint8_t u8 = 250;
    uint8_t old = u8++;
    printf("%lld %d %d %d\n", (long long)s64, old, u8, (int)__atomic_fetch_min(&v, 2, __ATOMIC_RELAXED));
    return v;
}
