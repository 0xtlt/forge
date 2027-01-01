// Structures Clang passes as arrays of floating-point members or vectors.
#include <arm_neon.h>
#include <stdio.h>
typedef struct { _Float16 a, b; } H2;
typedef struct { _Float16 a, b, c; } H3;
typedef struct { float a; } F1;
typedef struct { float a, b; } F2;
typedef struct { F2 a, b; } F4;
typedef struct { double a, b; } D2;
typedef struct { uint8x16_t a, b; } V2;
#ifdef NO_PACKED
typedef V2 P2;
#else
typedef struct __attribute__((packed)) { uint8x16_t a, b; } P2;
#endif

// In registers, then on the stack at a multiple of 4, 2 and 8 bytes.
double regs(F1 a, F2 b, H3 c, D2 d);
#define FULL double d0, double d1, double d2, double d3, double d4, double d5, double d6, double d7
double floats(FULL, float x, F2 a, _Float16 y, F4 b, float z);
double halves(FULL, _Float16 x, H2 a, H3 b, _Float16 y);
double doubles(FULL, float x, D2 a, float y, D2 b);
unsigned vectors(FULL, double x, P2 a, float y, V2 b, float z);
unsigned after(FULL, long a, long b, long c, long d, long e, long f, long g, long h, signed char i, F2 j, signed char k, P2 l);
int mixed(FULL, float x, F2 a, _Float16 y, ...);

#ifdef ONE_MEMBER
// One member: with -mabi=aapcs, clang -O0 has another place for each than
// optimized Clang, which is the one forge cc stands for.
typedef struct { _Float16 a; } H1;
typedef struct __attribute__((packed)) { uint8x16_t a; } P1;
double ones(FULL, float x, F1 a, _Float16 y, H1 b, float z);
unsigned packed_ones(FULL, float x, P1 a, long b, float y, P1 c, float z);
#endif
