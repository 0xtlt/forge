#include <stdatomic.h>
#include <stdio.h>
#include <stdint.h>
#include <stdatomic.h>

static atomic_flag busy = ATOMIC_FLAG_INIT;
static volatile atomic_flag other = ATOMIC_FLAG_INIT;
static atomic_int calls;
static atomic_flag *address(void) { ++calls; return &busy; }
#if __STDC_VERSION__ >= 202311L
#ifdef ATOMIC_VAR_INIT
#error C23 removes ATOMIC_VAR_INIT
#endif
#else
static atomic_uint counter = ATOMIC_VAR_INIT(21);
#endif
#define LAYOUT(name) do { \
    atomic_##name v = 0; \
    printf("%u:%u:%d ", (unsigned)sizeof(v), (unsigned)_Alignof(atomic_##name), \
           atomic_is_lock_free(&v)); \
} while(0)

int main(void) {
    LAYOUT(bool); LAYOUT(char); LAYOUT(schar); LAYOUT(uchar);
    LAYOUT(short); LAYOUT(ushort); LAYOUT(int); LAYOUT(uint);
    LAYOUT(long); LAYOUT(ulong); LAYOUT(llong); LAYOUT(ullong);
#if __STDC_VERSION__ >= 202311L
    LAYOUT(char8_t);
    printf("%d ", ATOMIC_CHAR8_T_LOCK_FREE);
#endif
    LAYOUT(char16_t); LAYOUT(char32_t); LAYOUT(wchar_t);
    LAYOUT(int_least8_t); LAYOUT(int_least16_t); LAYOUT(int_least32_t); LAYOUT(int_least64_t);
    LAYOUT(uint_least8_t); LAYOUT(uint_least16_t); LAYOUT(uint_least32_t); LAYOUT(uint_least64_t);
    LAYOUT(int_fast8_t); LAYOUT(int_fast16_t); LAYOUT(int_fast32_t); LAYOUT(int_fast64_t);
    LAYOUT(uint_fast8_t); LAYOUT(uint_fast16_t); LAYOUT(uint_fast32_t); LAYOUT(uint_fast64_t);
    LAYOUT(intptr_t); LAYOUT(uintptr_t); LAYOUT(size_t); LAYOUT(ptrdiff_t);
    LAYOUT(intmax_t); LAYOUT(uintmax_t);
    printf("\n%d%d%d%d%d%d%d%d%d%d\n", ATOMIC_BOOL_LOCK_FREE, ATOMIC_CHAR_LOCK_FREE,
           ATOMIC_CHAR16_T_LOCK_FREE, ATOMIC_CHAR32_T_LOCK_FREE, ATOMIC_WCHAR_T_LOCK_FREE,
           ATOMIC_SHORT_LOCK_FREE, ATOMIC_INT_LOCK_FREE, ATOMIC_LONG_LOCK_FREE,
           ATOMIC_LLONG_LOCK_FREE, ATOMIC_POINTER_LOCK_FREE);
    int first = atomic_flag_test_and_set(address());
    int again = atomic_flag_test_and_set_explicit(address(), memory_order_acquire);
    atomic_flag_clear_explicit(address(), memory_order_release);
    int after = atomic_flag_test_and_set(address());
    atomic_flag_clear(address());
    int b = atomic_flag_test_and_set(&other);
    atomic_flag_clear(&other);
    atomic_signal_fence(memory_order_acq_rel);
#if __STDC_VERSION__ >= 202311L
    atomic_uint counter;
    atomic_init(&counter, 21);
#endif
    printf("%d %d %d %d %d %u %u\n", first, again, after, b, calls,
           (unsigned)sizeof(busy), atomic_fetch_add(&counter, 3));
}
