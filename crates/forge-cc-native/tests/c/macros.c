#include "defs.h"
#include <defs.h>
#include <stdio.h>
#include <string.h>
#define DISABLED 1
#undef DISABLED
#ifdef DISABLED
#error stale macro
#endif
#if !defined(__aarch64__) && !defined(__x86_64__)
#error expected LP64 target
#endif
#if !defined(__linux__) && !defined(__APPLE__)
#error expected target OS
#endif
#define EMIT(fmt, ...) printf(fmt, __VA_ARGS__)
#define STR(x) #x
#define XSTR(x) STR(x)
#define MAJOR 3
#define MINOR 46
#define DOT(x,y) x.y
#define TWO(x,y) x y
#define EMPTY
#define KEEP(x) x
#define GAP(x) MAJOR x+MINOR
#define JOIN(x,y) MAJOR.x ## y
static int last(void) { return 7; }
#define last() 42
#define STEP() last
#define ENTER STEP
#define DROP()
#define PAIR last DROP
#define LATER() last EMPTY
#define SOON() LATER
#define DEFER(x) x DROP()

/* Each pass exposes the next call after its empty separator vanishes. */
#define EVAL(...) KEEP(KEEP(KEEP(__VA_ARGS__)))
#define END(...)
#define STOP() 0, END
#define NEXT_I(test, next, ...) next EMPTY
#define NEXT_(test, next) NEXT_I(test, next, 0)
#define NEXT(peek, next) NEXT_(STOP peek, next)
#define MAP0(f, x, peek, ...) f(x) NEXT(peek, MAP1)(f, peek, __VA_ARGS__)
#define MAP1(f, x, peek, ...) f(x) NEXT(peek, MAP0)(f, peek, __VA_ARGS__)
#define MAP(f, ...) EVAL(MAP1(f, __VA_ARGS__, (), 0))

int main(void) {
    int CAT(var,1) = ALIAS(4, INNER(2));
    EMIT("%s %d %d %d %d %d %d\n", SHOW(words /* comment */ here),
           var1, LAST, MAGIC, FLAG, HERE, strstr(__FILE__, "macros.c") != NULL);
    printf("%s|%s|%s|%s|%s\n", XSTR(MAJOR.MINOR), XSTR(MAJOR . MINOR),
           XSTR(DOT(MAJOR, MINOR)), XSTR(TWO(MAJOR,MINOR)), STR(MAJOR.MINOR));
    printf("%s|%s|%s\n", XSTR(MAJOR EMPTY+MINOR), XSTR(GAP()), XSTR(JOIN(, MINOR)));
    printf("%s|%s|%s\n", XSTR(TWO(a,EMPTY)b), XSTR(TWO(a,EMPTY).b), XSTR(a+KEEP(EMPTY)b));
    printf("%d %d\n", ENTER()(), PAIR()());
    printf("%d %d %d\n", SOON()()(), DEFER(last)(), KEEP(DEFER(last)()));
    puts(MAP(STR, 1, 2, 3, 4));
    return 0;
}
