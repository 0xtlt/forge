#include <stdio.h>
#include <stdint.h>
#if defined(__aarch64__)
#if !__ARM_FEATURE_UNALIGNED || !__ARM_FEATURE_CLZ || !__ARM_FEATURE_IDIV
#error missing baseline ARM integer operation
#endif
#if __ARM_FEATURE_LDREX != 15 || __ARM_SIZEOF_MINIMAL_ENUM != 4 || __ARM_SIZEOF_WCHAR_T != 4
#error wrong ARM sizes
#endif
#if !__AARCH64EL__ || !__ARM_64BIT_STATE || !__ARM_ARCH_ISA_A64 || __ARM_ARCH_PROFILE != 'A'
#error wrong ARM target
#endif
#elif defined(__ARM_FEATURE_UNALIGNED) || defined(__ARM_64BIT_STATE) || defined(__AARCH64EL__)
#error ARM feature macro on a non-ARM target
#endif

#define TEST(T) do { \
    T x = 0, y = 0; \
    __builtin_memcpy(&x, input + i, sizeof(x)); \
    __builtin_memcpy(scratch + 63 - i, &x, sizeof(x)); \
    __builtin_memcpy(&y, scratch + 63 - i, sizeof(y)); \
    printf("%llu ", (unsigned long long)y); \
} while(0)
int main(void) {
    unsigned char input[80], scratch[80];
    for (unsigned i=0; i<80; ++i) input[i] = i*43+1;
    for (unsigned i=0; i<64; ++i) {
        TEST(uint16_t); TEST(uint32_t); TEST(uint64_t);
    }
    puts("");
}
