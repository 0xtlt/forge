#include <stdio.h>
#ifndef __COUNTER__
#error counter must be predefined
#endif
#define PAIR(x) (10*(x)+(x))
#define SKIP(x) 0
#define STR(x) #x
#define ID(x) x
#if __COUNTER__ != 0
#error wrong initial counter
#endif
int main(void) {
    printf("%d %d %d %s %d\n", PAIR(__COUNTER__), SKIP(__COUNTER__), ID(PAIR(__COUNTER__)), STR(__COUNTER__), __COUNTER__);
    return 0;
}
