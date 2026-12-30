#include <stdio.h>
#if !__has_c_attribute(nodiscard) || !__has_c_attribute(fallthrough) || !__has_c_attribute(gnu::noinline)
#error missing attribute
#endif
[[nodiscard("read the value"), gnu::noinline]] static int pick(int x) {
    [[maybe_unused]] int k=2;
    int v={};
    switch(x) { case 1: v++; [[fallthrough]]; case 2: v+=7; break; default: v=42; }
    return v;
}
int main(void) {
    int array[4] = {};
    struct Pair {int x,y;} a={};
    printf("%d %d %d %d %d\n",pick(1),pick(2),pick(3),array[1],a.y);
    return 0;
}
