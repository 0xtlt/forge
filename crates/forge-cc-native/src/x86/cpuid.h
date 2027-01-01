#pragma once
#define bit_SSE3 (1 << 0)
#define bit_PCLMUL (1 << 1)
#define bit_SSSE3 (1 << 9)
#define bit_FMA (1 << 12)
#define bit_CMPXCHG16B (1 << 13)
#define bit_SSE4_1 (1 << 19)
#define bit_SSE4_2 (1 << 20)
#define bit_MOVBE (1 << 22)
#define bit_POPCNT (1 << 23)
#define bit_AES (1 << 25)
#define bit_XSAVE (1 << 26)
#define bit_OSXSAVE (1 << 27)
#define bit_AVX (1 << 28)
#define bit_F16C (1 << 29)
#define bit_RDRND (1 << 30)
#define bit_CMPXCHG8B (1 << 8)
#define bit_CMOV (1 << 15)
#define bit_MMX (1 << 23)
#define bit_FXSAVE (1 << 24)
#define bit_SSE (1 << 25)
#define bit_SSE2 (1 << 26)
#define bit_BMI (1 << 3)
#define bit_AVX2 (1 << 5)
#define bit_BMI2 (1 << 8)
#define bit_AVX512F (1 << 16)
#define bit_AVX512DQ (1 << 17)
#define bit_RDSEED (1 << 18)
#define bit_ADX (1 << 19)
#define bit_AVX512IFMA (1 << 21)
#define bit_CLFLUSHOPT (1 << 23)
#define bit_CLWB (1 << 24)
#define bit_AVX512CD (1 << 28)
#define bit_SHA (1 << 29)
#define bit_AVX512BW (1 << 30)
#define bit_AVX512VL (1u << 31)
#define bit_AVX512VBMI (1 << 1)
#define bit_AVX512VBMI2 (1 << 6)
#define bit_GFNI (1 << 8)
#define bit_VAES (1 << 9)
#define bit_VPCLMULQDQ (1 << 10)
#define bit_AVX512VNNI (1 << 11)
#define bit_LAHF_LM (1 << 0)
#define bit_LZCNT (1 << 5)
#define bit_ABM (1 << 5)
#define bit_PRFCHW (1 << 8)
#define bit_LM (1 << 29)
#define __cpuid(level,a,b,c,d) \
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "0"(level))
#define __cpuid_count(level,count,a,b,c,d) \
    __asm__ __volatile__("cpuid" : "=a"(a), "=b"(b), "=c"(c), "=d"(d) : "0"(level), "2"(count))
static __inline__ unsigned __get_cpuid_max(unsigned level, unsigned *signature) {
    unsigned a, b, c, d;
    __cpuid(level, a, b, c, d);
    if (signature) *signature = b;
    return a;
}
static __inline__ int __get_cpuid_count(unsigned level, unsigned count,
    unsigned *a, unsigned *b, unsigned *c, unsigned *d) {
    unsigned max = __get_cpuid_max(level & 0x80000000u, 0);
    if (max == 0 || max < level) return 0;
    __cpuid_count(level, count, *a, *b, *c, *d);
    return 1;
}
static __inline__ int __get_cpuid(unsigned level,
    unsigned *a, unsigned *b, unsigned *c, unsigned *d) {
    return __get_cpuid_count(level, 0, a, b, c, d);
}
