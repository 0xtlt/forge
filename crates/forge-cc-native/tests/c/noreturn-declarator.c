/* Functions that return a pointer to one that does not. They do return. */
int printf(const char *, ...);
int atoi(const char *);
_Noreturn void exit(int);

typedef void function(int);
__attribute__((noreturn, noinline)) static void die(int n) { printf("die %d\n", n); exit(n); }

__attribute__((noinline)) static void (__attribute__((noreturn)) *nested(int k))(int) { return k ? die : 0; }
/* GCC, unlike Clang, takes this one for the function that is declared. */
__attribute__((noinline)) static void (* __attribute__((noreturn)) after_star(int k))(int) { return k ? die : 0; }
extern void (__attribute__((__noreturn__)) *redeclared(int k))(int);
__attribute__((noinline)) function *redeclared(int k) { return k ? die : 0; }
/* The same type, but this one is the function that does not return. */
__attribute__((noinline)) _Noreturn static void (*stop(int k))(int) { die(k + 5); }

int main(int argc, char **argv) {
    int which = argc > 1 ? atoi(argv[1]) : 0;
    function *f = 0;
    if (which == 1) f = nested(argc);
    if (which == 2) f = after_star(argc);
    if (which == 3) f = redeclared(argc);
    if (which == 4) f = stop(argc);
    printf("picked %d\n", which);
    if (f) f(which + 10);
    return 3;
}
