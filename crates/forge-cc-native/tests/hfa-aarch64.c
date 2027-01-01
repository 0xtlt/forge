/* Pass and return each record by value. The following integer and FP
   arguments detect shifts in either register bank. */
struct Flex { double a, b; double z[]; };
struct FloatFlex { float a, b; float z[]; };
struct Zero { double a; double z[0]; };
struct FloatZero { float a; float z[0]; };
/* On SysV AMD64, Clang and Forge pass the float in an SSE register.
   GCC 14 uses the integer class for this zero-length integer tail. */
#ifdef CHECK_SYSV_ZERO
struct IntTail { float a; int z[0]; };
#endif
struct Tail { double a; struct { struct {} e; long q[]; } u; };
typedef long Unsized[];
struct DeepTail { double a; union { struct { struct {} e; const Unsized q; } s; } u; };
/* GCC rejects a bare flexible member. Clang accepts both extensions. */
#if defined(__APPLE__) || defined(BARE_FLEX)
struct BareStruct { double a; struct { long q[]; } u; };
struct BareUnion { double a; union { long q[]; } u; };
#endif
struct Empty { double a; struct {} e; };
struct Nested { float a; union { struct {} e; float b; } u; };
struct Nonempty { double a; union { double b; double z[0]; } u; };

/* Apple Clang skips the zero-sized union. On Linux, GCC 14 inspects
   its arrays, whereas Clang 19 uses the Apple convention. */
struct Wrapped { double a; union { long q[0]; } u; };
struct Deep { float a; struct { union { float q[0]; } u; } s; };

#ifdef CALLEE
#define TRANSFORM(T) struct T shift_##T(struct T x, int n, double d) { \
    x.a += n + d; return x; \
}
#else
#define TRANSFORM(T) struct T shift_##T(struct T, int, double);
#endif
TRANSFORM(Flex)
TRANSFORM(FloatFlex)
TRANSFORM(Zero)
TRANSFORM(FloatZero)
#ifdef CHECK_SYSV_ZERO
TRANSFORM(IntTail)
#endif
TRANSFORM(Tail)
TRANSFORM(DeepTail)
#if defined(__APPLE__) || defined(BARE_FLEX)
TRANSFORM(BareStruct)
TRANSFORM(BareUnion)
#endif
TRANSFORM(Empty)
TRANSFORM(Nested)
TRANSFORM(Nonempty)
TRANSFORM(Wrapped)
TRANSFORM(Deep)

#ifndef CALLEE
#define CHECK(T) do { \
    struct T x = { .a = 1.25 }; \
    if (shift_##T(x, 7, 0.25).a != 8.5) return __LINE__; \
} while (0)
int main(void) {
#ifndef OMIT_FLEX
    struct Flex x = { 1.25, 2.5 };
    struct Flex r = shift_Flex(x, 7, 0.25);
    if (r.a != 8.5 || r.b != 2.5) return __LINE__;
    CHECK(FloatFlex);
    CHECK(Tail);
    CHECK(DeepTail);
#if defined(__APPLE__) || defined(BARE_FLEX)
    CHECK(BareStruct);
    CHECK(BareUnion);
#endif
#endif
    CHECK(Zero);
    CHECK(FloatZero);
#ifdef CHECK_SYSV_ZERO
    CHECK(IntTail);
#endif
    CHECK(Empty);
    CHECK(Nested);
    CHECK(Nonempty);
#ifndef OMIT_WRAPPED
    CHECK(Wrapped);
    CHECK(Deep);
#endif
    return 0;
}
#endif
