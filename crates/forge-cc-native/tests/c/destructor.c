#include <stdio.h>
#include <stdlib.h>
static void late(void) { puts("atexit"); }
__attribute__((constructor(107))) static void one(void) { puts("constructor-107"); }
__attribute__((constructor)) static void first(void) { puts("construct"); }
__attribute__((destructor)) static void last(void) { puts("last"); }
static void bye(void) __attribute__((destructor));
static void bye(void) { puts("bye"); }
__attribute__((destructor(107))) static void two(void) { puts("destructor-107"); }
void external(void) __attribute__((destructor));
int main(void) {
    if (atexit(late)) return 1;
    puts("main");
    return 0;
}
