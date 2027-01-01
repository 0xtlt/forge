#include <stdio.h>
#define BLANK
#define PRINT(x,...) printf(x __VA_OPT__(,) __VA_ARGS__)
#define CHOOSE(...) (3 __VA_OPT__(+ (7 * (__VA_ARGS__))))
#define DUP(x) ((x) * 100 + (x))
#define TWICE(...) __VA_OPT__(DUP(__VA_ARGS__))
#define STRING(x) #x
#define EXPAND(x) STRING(x)
#define SELECT(a,...) a ## __VA_OPT__(suffix)
#define LEFT(...) __VA_OPT__(pre) ## fix
#define RIGHT(x,...) __VA_OPT__(x) ## end
#define SHOW(...) #__VA_OPT__(a __VA_ARGS__ b)
#define RAW(x,...) #x __VA_OPT__(# __VA_ARGS__)
#define WITH(...) __VA_OPT__(1) __VA_OPT__(+ 2)
int main(void) {
    PRINT("hello\n");
    PRINT("%d %d %d %d\n", CHOOSE(), CHOOSE(BLANK), CHOOSE(2), WITH(1));
    PRINT("%s %s %s %s %s %s\n", EXPAND(SELECT(x)), EXPAND(SELECT(y,2)), EXPAND(LEFT()), EXPAND(LEFT(0)), EXPAND(RIGHT(ok)), EXPAND(RIGHT(ok,1)));
    PRINT("%s|%s|%s|%s\n", SHOW(), SHOW(1,2), RAW(a), RAW(b,c));
    PRINT("%d %d %d %d\n", __COUNTER__, TWICE(__COUNTER__), DUP(__COUNTER__), __COUNTER__);
    return 0;
}
