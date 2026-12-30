// Shared by abi_callee.c and abi_caller.c, which are compiled by different compilers.
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

typedef struct { char a; } B1;
typedef struct { char a[3]; } B3;
typedef struct { short a; char b; } B4;
typedef struct { char a[5]; } B5;
typedef struct { int a, b; } B8;
typedef struct { char a[9]; } B9;
typedef struct { int a, b, c; } B12;
typedef struct { long a, b; } B16;
typedef struct { long a, b, c; } B24;
typedef struct { __int128 a; } Q16;
typedef struct { float a; } F1;
typedef struct { float a, b; } F2;
typedef struct { float a, b, c; } F3;
typedef struct { float a, b, c, d; } F4;
typedef struct { double a, b; } D2;
typedef struct { double a, b, c; } D3;
typedef struct { double a, b, c, d; } D4;
typedef struct { float a; double b; } FD;
typedef struct { double a; long b; } DL;
typedef struct { long a; double b; } LD;
typedef struct { int a; float b; } IF;
typedef struct { float a[2]; int b; } FI;
typedef struct { B8 a; D2 b; } Nest;
typedef union { double d; long l; char c[8]; } U8;
typedef float V4 __attribute__((vector_size(16)));
typedef int V2 __attribute__((vector_size(8)));

#define AGGS(X) X(B1) X(B3) X(B4) X(B5) X(B8) X(B9) X(B12) X(B16) X(B24) X(Q16) X(F1) X(F2) X(F3) X(F4) X(D2) X(D3) X(D4) X(FD) X(DL) X(LD) X(IF) X(FI) X(Nest) X(U8)
// Alone, after six integers, after seven integers and seven doubles, twice with scalars between.
#define DECL(T) \
    T id_##T(T v); \
    T late_##T(int a, int b, int c, int d, int e, int f, T v, int g); \
    T full_##T(long a, double x1, long b, double x2, long c, double x3, long d, double x4, long e, double x5, long f, double x6, long g, double x7, T v, T w); \
    unsigned mix_##T(char c, T v, float f, T w, short s, T x);
AGGS(DECL)
#undef DECL

unsigned ext(bool a, signed char b, unsigned char c, short d, unsigned short e, int f, bool g, signed char h, unsigned char i, short j, unsigned short k, signed char l);
signed char ret_s8(int x);
unsigned char ret_u8(int x);
short ret_s16(int x);
bool ret_bool(int x);
__int128 ret_i128(long a, __int128 b, int c, __int128 d, long e, __int128 f);
V4 vec4(V4 a, double x, V4 b);
V2 vec2(V2 a, V2 b, int k);
typedef struct { V2 v[2]; } Pair2;
Pair2 pairs(Pair2 a, int k, V2 b, Pair2 c);
#ifdef __AVX__
typedef float V8 __attribute__((vector_size(32)));
typedef int64_t W4 __attribute__((vector_size(32)));
V8 vec8(V8 a, int i, W4 b, V4 c, V8 d, double e, V8 f, V8 g, V8 h);
W4 wide4(const W4 *p, W4 a);
#endif
#ifdef __AVX512F__
typedef float V16 __attribute__((vector_size(64)));
typedef int64_t W8 __attribute__((vector_size(64)));
typedef struct { V16 v; } S16;
V16 vec16(V16 a, int i, W8 b, V4 c, V8 d, double e, V16 f, V16 g, V16 h);
W8 wide8(const W8 *p, W8 a);
S16 boxed16(S16 a, long b, S16 c);
#endif
double dbls(double a, float b, double c, float d, double e, float f, double g, float h, double i, float j, double k);
unsigned va(const char *kinds, ...);
#ifdef __aarch64__
// The narrow ones are on the stack, before the anonymous ones.
_BitInt(7) narrow(long a, long b, long c, long d, long e, long f, long g, long h, _BitInt(7) i, unsigned _BitInt(12) j, signed char k, ...);
#endif

static inline unsigned hash(const void *p, size_t n, unsigned h) {
    const unsigned char *b = p;
    for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 16777619u;
    return h;
}
