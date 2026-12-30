//! Small, freestanding declarations for the LP64 C library surface used here.
//! Explicit -I and -isystem directories take precedence.
pub fn header(name: &str, apple: bool, x86: bool) -> Option<&'static str> {
    Some(match name {
        // The intrinsics themselves need no declaration, see x86/table.rs.
        "immintrin.h" if x86 => include_str!("x86/immintrin.h"),
        "mm_malloc.h" if x86 => include_str!("x86/mm_malloc.h"),
        "cpuid.h" if x86 => include_str!("x86/cpuid.h"),
        // AArch64 CRC instructions are part of the Apple platform baseline.
        // Narrow arguments explicitly before passing the 32-bit register.
        "arm_acle.h" if apple && !x86 => ARM_ACLE,
        "arm_neon.h" if !x86 => include_str!("arm_neon.h"),
        "stddef.h" => {
            r#"#pragma once
typedef unsigned long size_t;
typedef long ptrdiff_t;
#if __STDC_VERSION__ >= 202311L
typedef typeof(nullptr) nullptr_t;
#endif
typedef __WCHAR_TYPE__ wchar_t;
#define NULL ((void *)0)
#define offsetof(T,M) __builtin_offsetof(T,M)
"#
        }
        "stdbool.h" => {
            "#pragma once\n#if __STDC_VERSION__ < 202311L\n#define bool _Bool\n#define true 1\n#define false 0\n#endif\n#define __bool_true_false_are_defined 1\n"
        }
        "stdint.h" => {
            r#"#pragma once
typedef signed char int8_t;
typedef unsigned char uint8_t;
typedef short int16_t;
typedef unsigned short uint16_t;
typedef int int32_t;
typedef unsigned int uint32_t;
typedef long int64_t;
typedef unsigned long uint64_t;
typedef long intptr_t;
typedef unsigned long uintptr_t;
typedef long intmax_t;
typedef unsigned long uintmax_t;
typedef int8_t int_least8_t;
typedef uint8_t uint_least8_t;
typedef int16_t int_least16_t;
typedef uint16_t uint_least16_t;
typedef int32_t int_least32_t;
typedef uint32_t uint_least32_t;
typedef int64_t int_least64_t;
typedef uint64_t uint_least64_t;
typedef int8_t int_fast8_t;
typedef uint8_t uint_fast8_t;
typedef int64_t int_fast64_t;
typedef uint64_t uint_fast64_t;
#if defined(__linux__)
typedef long int_fast16_t;
typedef long int_fast32_t;
typedef unsigned long uint_fast16_t;
typedef unsigned long uint_fast32_t;
#else
typedef int16_t int_fast16_t;
typedef int32_t int_fast32_t;
typedef uint16_t uint_fast16_t;
typedef uint32_t uint_fast32_t;
#endif
#define UINT8_MAX 255
#define UINT16_MAX 65535
#define UINT32_MAX 4294967295U
#define UINT64_MAX 18446744073709551615UL
#define INT32_MAX 2147483647
#define INT32_MIN (-INT32_MAX-1)
#define INT64_MAX 9223372036854775807L
#define INT64_MIN (-INT64_MAX-1)
#define SIZE_MAX UINT64_MAX
#define UINT32_C(x) x##U
#define UINT64_C(x) x##UL
#define INT64_C(x) x##L
#define INT32_C(x) x
"#
        }
        "inttypes.h" if apple => {
            "#pragma once\n#include <stdint.h>\n#define PRIu64 \"llu\"\n#define PRIx64 \"llx\"\n#define PRId64 \"lld\"\n#define PRIu32 \"u\"\n#define PRIx32 \"x\"\n"
        }
        "inttypes.h" => {
            "#pragma once\n#include <stdint.h>\n#define PRIu64 \"lu\"\n#define PRIx64 \"lx\"\n#define PRId64 \"ld\"\n#define PRIu32 \"u\"\n#define PRIx32 \"x\"\n"
        }
        "stdatomic.h" => include_str!("stdatomic.h"),
        "stdarg.h" => {
            r#"#pragma once
typedef __builtin_va_list va_list;
typedef __builtin_va_list __gnuc_va_list;
#define va_start __builtin_va_start
#define va_arg __builtin_va_arg
#define va_copy __builtin_va_copy
#define va_end __builtin_va_end
#define __va_copy va_copy
"#
        }
        "errno.h" if apple => {
            "#pragma once
int *__error(void);
#define errno (*__error())
"
        }
        "errno.h" => {
            "#pragma once
int *__errno_location(void);
#define errno (*__errno_location())
"
        }
        "unistd.h" => {
            r#"#pragma once
#include <stddef.h>
typedef long ssize_t;
ssize_t read(int, void *, size_t);
ssize_t write(int, const void *, size_t);
int close(int);
#define STDIN_FILENO 0
#define STDOUT_FILENO 1
#define STDERR_FILENO 2
"#
        }
        "stdio.h" => {
            r#"#pragma once
#include <stddef.h>
#define EOF (-1)
typedef struct _File FILE;
#ifdef __APPLE__
#define BUFSIZ 1024
extern FILE *__stdinp, *__stdoutp, *__stderrp;
#define stdin __stdinp
#define stdout __stdoutp
#define stderr __stderrp
#else
#define BUFSIZ 8192
extern FILE *stdin, *stdout, *stderr;
#endif
int printf(const char *, ...);
int sprintf(char *, const char *, ...);
int snprintf(char *, size_t, const char *, ...);
int fprintf(FILE *, const char *, ...);
int vprintf(const char *, __builtin_va_list);
int vfprintf(FILE *, const char *, __builtin_va_list);
int vsprintf(char *, const char *, __builtin_va_list);
int vsnprintf(char *, size_t, const char *, __builtin_va_list);
int sscanf(const char *, const char *, ...);
int puts(const char *);
int putchar(int);
int getchar(void);
FILE *fopen(const char *, const char *);
int fclose(FILE *);
size_t fread(void *, size_t, size_t, FILE *);
size_t fwrite(const void *, size_t, size_t, FILE *);
"#
        }
        "stdlib.h" => {
            r#"#pragma once
#include <stddef.h>
#define EXIT_SUCCESS 0
#define EXIT_FAILURE 1
void *malloc(size_t);
void *calloc(size_t, size_t);
void *realloc(void *, size_t);
void free(void *);
int atexit(void (*)(void));
void exit(int);
void abort(void);
int atoi(const char *);
long atol(const char *);
long strtol(const char *, char **, int);
unsigned long strtoul(const char *, char **, int);
double strtod(const char *, char **);
int rand(void);
void srand(unsigned);
int abs(int);
void qsort(void *, size_t, size_t, int (*)(const void *,const void *));
"#
        }
        "string.h" => {
            r#"#pragma once
#include <stddef.h>
void *memcpy(void *,const void *,size_t);
void *memmove(void *,const void *,size_t);
void *memset(void *,int,size_t);
int memcmp(const void *,const void *,size_t);
void *memchr(const void *,int,size_t);
size_t strlen(const char *);
size_t strspn(const char *,const char *);
size_t strcspn(const char *,const char *);
int strcmp(const char *,const char *);
int strncmp(const char *,const char *,size_t);
char *strchr(const char *,int);
char *strstr(const char *,const char *);
char *strcpy(char *,const char *);
char *strncpy(char *,const char *,size_t);
"#
        }
        "ctype.h" => {
            r#"#pragma once
int isspace(int); int isdigit(int); int isalpha(int); int isalnum(int);
int isupper(int); int islower(int); int isxdigit(int); int isprint(int);
int tolower(int); int toupper(int);
"#
        }
        "math.h" => {
            r#"#pragma once
double sin(double); double cos(double); double sqrt(double); double fabs(double);
double pow(double,double); double floor(double); double exp(double); double log(double);
float sqrtf(float); float sinf(float); float cosf(float); float fabsf(float);
"#
        }
        "float.h" => {
            r#"#pragma once
#define FLT_RADIX 2
#define FLT_ROUNDS 1
#define FLT_EVAL_METHOD 0
#define FLT_MANT_DIG 24
#define FLT_DIG 6
#define FLT_MIN 1.1754943508222875e-38F
#define FLT_MAX 3.4028234663852886e+38F
#define FLT_EPSILON 1.1920928955078125e-7F
#define FLT_MAX_EXP 128
#define FLT_MIN_EXP (-125)
#define FLT_MAX_10_EXP 38
#define FLT_MIN_10_EXP (-37)
#define DBL_MANT_DIG 53
#define DBL_DIG 15
#define DBL_MIN 2.2250738585072014e-308
#define DBL_MAX 1.7976931348623157e+308
#define DBL_EPSILON 2.2204460492503131e-16
#define DBL_MAX_EXP 1024
#define DBL_MIN_EXP (-1021)
#define DBL_MAX_10_EXP 308
#define DBL_MIN_10_EXP (-307)
#if __SIZEOF_LONG_DOUBLE__ == 8
#define LDBL_MANT_DIG 53
#define LDBL_DIG 15
#define LDBL_MAX DBL_MAX
#define LDBL_MIN DBL_MIN
#define LDBL_EPSILON DBL_EPSILON
#elif defined(__aarch64__)
#define LDBL_MANT_DIG 113
#define LDBL_DIG 33
#else
#define LDBL_MANT_DIG 64
#define LDBL_DIG 18
#endif
"#
        }
        "limits.h" => {
            r#"#pragma once
#define CHAR_BIT 8
#define INT_MAX 2147483647
#define INT_MIN (-INT_MAX-1)
#define UINT_MAX 4294967295U
#define ULONG_MAX 18446744073709551615UL
#define UCHAR_MAX 255
#define LONG_MAX 9223372036854775807L
#define LONG_MIN (-LONG_MAX-1)
#define LLONG_MAX 9223372036854775807LL
#define LLONG_MIN (-LLONG_MAX-1LL)
#define ULLONG_MAX 18446744073709551615ULL
#define SCHAR_MAX 127
#define SCHAR_MIN (-SCHAR_MAX-1)
#define SHRT_MAX 32767
#define SHRT_MIN (-SHRT_MAX-1)
#define USHRT_MAX 65535
#ifdef __CHAR_UNSIGNED__
#define CHAR_MIN 0
#define CHAR_MAX UCHAR_MAX
#else
#define CHAR_MIN SCHAR_MIN
#define CHAR_MAX SCHAR_MAX
#endif
#ifdef __FORGE_SYSTEM_HEADERS__
#define _GCC_LIMITS_H_
#include_next <limits.h>
#endif
"#
        }
        "assert.h" => {
            "#pragma once\n#include <stdlib.h>\n#ifdef NDEBUG\n#define assert(x) ((void)0)\n#else\n#define assert(x) ((x)?(void)0:abort())\n#endif\n"
        }
        _ => return None,
    })
}

pub const EXTENSIONS: &str = r#"
#define __inline__ inline
#define __inline inline
#define __restrict__ restrict
#define __restrict restrict
#define __const__ const
#define __const const
#define __volatile__ volatile
#define __signed__ signed
#define __alignof__ _Alignof
#define __alignof _Alignof
#define __extension__
#define __ATOMIC_RELAXED 0
#define __ATOMIC_CONSUME 1
#define __ATOMIC_ACQUIRE 2
#define __ATOMIC_RELEASE 3
#define __ATOMIC_ACQ_REL 4
#define __ATOMIC_SEQ_CST 5
#define __GCC_ATOMIC_BOOL_LOCK_FREE 2
#define __GCC_ATOMIC_CHAR_LOCK_FREE 2
#define __GCC_ATOMIC_CHAR16_T_LOCK_FREE 2
#define __GCC_ATOMIC_CHAR32_T_LOCK_FREE 2
#define __GCC_ATOMIC_WCHAR_T_LOCK_FREE 2
#define __GCC_ATOMIC_SHORT_LOCK_FREE 2
#define __GCC_ATOMIC_INT_LOCK_FREE 2
#define __GCC_ATOMIC_LONG_LOCK_FREE 2
#define __GCC_ATOMIC_LLONG_LOCK_FREE 2
#define __GCC_ATOMIC_POINTER_LOCK_FREE 2
#define __GCC_ATOMIC_TEST_AND_SET_TRUEVAL 1
#if __STDC_VERSION__ >= 202311L
#define __GCC_ATOMIC_CHAR8_T_LOCK_FREE 2
#endif
#define __has_feature(x) 0
#define __has_extension(x) 0
#define __has_builtin(x) __forge_has_builtin(x)
#define __has_attribute(x) __forge_has_attribute(x)
#define __has_c_attribute(x) __forge_has_c_attribute(x)
#define __has_include(x) 0
#define __has_include_next(x) 0
#define __SIZE_TYPE__ unsigned long
#define __PTRDIFF_TYPE__ long
#define __CHAR_BIT__ 8
#define __INT_MAX__ 2147483647
#define __LONG_MAX__ 9223372036854775807L
#define __LONG_LONG_MAX__ 9223372036854775807LL
#define __SCHAR_MAX__ 127
#define __SHRT_MAX__ 32767
#define __ORDER_BIG_ENDIAN__ 4321
"#;
pub const HOSTED: &str = r#"
#define __FORGE_SYSTEM_HEADERS__ 1
#define __USER_LABEL_PREFIX__
#define __FLT_MIN__ 1.1754943508222875e-38F
#define __DBL_MIN__ 2.2250738585072014e-308
#ifdef __APPLE__
#define __LDBL_MIN__ __DBL_MIN__
#endif
#ifdef __x86_64__
#define __GNUC__ 5
#define __GNUC_MINOR__ 5
#elif defined(__APPLE__)
#define __GNUC__ 4
#define __GNUC_MINOR__ 9
#else
#define __GNUC__ 4
#define __GNUC_MINOR__ 2
#endif
#define __GNUC_PATCHLEVEL__ 0
#define __GNUC_STDC_INLINE__ 1
"#;

pub const VARARGS: &str = r#"
#ifdef __APPLE__
#ifdef __GNUC__
typedef char *__builtin_va_list;
#else
typedef void *__builtin_va_list;
#endif
#define __builtin_va_start(ap,last) ((void)((ap) = __forge_va_start()))
#define __builtin_va_arg(ap,T) __forge_va_arg(&(ap),T)
#define __builtin_va_copy(dst,src) ((void)((dst) = (src)))
#elif defined(__x86_64__)
typedef struct __va_state {
    unsigned gp_offset, fp_offset;
    void *overflow_arg_area, *reg_save_area;
} __builtin_va_list[1];
#define __builtin_va_start(ap,last) ((void)(*(ap) = *(struct __va_state *)__forge_va_start()))
#define __builtin_va_arg(ap,T) __forge_va_arg((ap),T)
#define __builtin_va_copy(dst,src) ((void)(*(dst) = *(src)))
#else
typedef struct __va_state {
    void *__stack, *__gr_top, *__vr_top;
    int __gr_offs, __vr_offs;
} __builtin_va_list;
#define __builtin_va_start(ap,last) ((void)((ap) = *(__builtin_va_list *)__forge_va_start()))
#define __builtin_va_arg(ap,T) __forge_va_arg(&(ap),T)
#define __builtin_va_copy(dst,src) ((void)((dst) = (src)))
#endif
#define __builtin_va_end(ap) ((void)0)
"#;

const ARM_ACLE: &str = r#"#pragma once
#include <stdint.h>
unsigned __forge_a64_crc32b(unsigned, unsigned);
unsigned __forge_a64_crc32h(unsigned, unsigned);
unsigned __forge_a64_crc32w(unsigned, unsigned);
unsigned __forge_a64_crc32x(unsigned, uint64_t);
unsigned __forge_a64_crc32cb(unsigned, unsigned);
unsigned __forge_a64_crc32ch(unsigned, unsigned);
unsigned __forge_a64_crc32cw(unsigned, unsigned);
unsigned __forge_a64_crc32cx(unsigned, uint64_t);
#define __crc32b(a,b) __forge_a64_crc32b((a),(uint8_t)(b))
#define __crc32h(a,b) __forge_a64_crc32h((a),(uint16_t)(b))
#define __crc32w(a,b) __forge_a64_crc32w((a),(b))
#define __crc32d(a,b) __forge_a64_crc32x((a),(b))
#define __crc32cb(a,b) __forge_a64_crc32cb((a),(uint8_t)(b))
#define __crc32ch(a,b) __forge_a64_crc32ch((a),(uint16_t)(b))
#define __crc32cw(a,b) __forge_a64_crc32cw((a),(b))
#define __crc32cd(a,b) __forge_a64_crc32cx((a),(b))
#define __rbit(x) __builtin_bitreverse32(x)
#define __rbitll(x) __builtin_bitreverse64(x)
"#;

// Both supported AArch64 ABIs are little-endian and allow unaligned
// scalar loads from normal memory, including small memcpy operations.
pub const AARCH64: &str = r#"#define __aarch64__ 1
#define __AARCH64EL__ 1
#define __ARM_64BIT_STATE 1
#define __ARM_ARCH 8
#define __ARM_ARCH_ISA_A64 1
#define __ARM_ARCH_PROFILE 'A'
#define __ARM_FEATURE_CLZ 1
#define __ARM_FEATURE_IDIV 1
#define __ARM_FEATURE_LDREX 0xF
#define __ARM_FEATURE_UNALIGNED 1
#define __ARM_SIZEOF_MINIMAL_ENUM 4
#define __ARM_SIZEOF_WCHAR_T 4
#define __ARM_NEON 1
#define __ARM_NEON__ 1
#define __ARM_NEON_FP 0xE
"#;
