#include <stdio.h>
#pragma GCC visibility push(hidden)
int value=7;
__attribute__((visibility("default"))) int declared(void) { return value; }
_Pragma("GCC visibility push(default)")
int visible(void) { return declared() + 10; }
_Pragma("GCC visibility pop")
int internal(void) { return visible() * 2; }
#pragma GCC visibility pop
int main(void) {
    printf("%d %d %d\n",declared(),visible(),internal());
    return 0;
}
