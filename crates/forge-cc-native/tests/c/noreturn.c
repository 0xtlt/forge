/* Calls that do not return, in every place where a value may follow. */
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>

struct pair { long a, b; };
struct large { long v[9]; };

static jmp_buf back;
static int calls;

__attribute__((noreturn, noinline)) static void leave(int n) { calls++; longjmp(back, n); }
_Noreturn static int leave_int(int n) { leave(n); }
_Noreturn static double leave_double(int n) { leave(n); }
_Noreturn static _Bool leave_bool(int n) { leave(n); }
_Noreturn static char *leave_pointer(int n) { leave(n); }
_Noreturn static struct pair leave_pair(int n) { leave(n); }
_Noreturn static struct large leave_large(int n) { leave(n); }
/* A pointer to such a function makes no promise. */
static void (*volatile indirect)(int) = leave;
__attribute__((noreturn)) static void (*volatile promised)(int) = leave;
static int plain(int x) { return x + 1; }

__attribute__((noinline)) static long values(int which, int x) {
    struct pair p = { 1, 2 };
    struct large l = { { 3 } };
    long sum = x;
    if (which == 1) sum += leave_int(11);
    sum += which == 2 ? leave_double(12) : x * 0.5;
    if (which == 3 && leave_bool(13)) sum++;
    sum += which == 4 ? *leave_pointer(14) : 5;
    if (which == 5) p = leave_pair(15);
    if (which == 6) l = leave_large(16);
    if (which == 7) { indirect(17); sum = -1; }
    if (which == 8) { promised(18); sum = -2; }
    return sum + p.a + p.b + l.v[0] + l.v[8];
}

__attribute__((noinline)) static int paths(int which, int n) {
    int total = 0, i;
    for (i = 0; i < n; i++) {
        switch (which) {
        case 0: total += i; break;
        case 1: if (i == 3) leave(21); total += 2; continue;
        case 2: leave(22);
        case 3: total++;                    /* not reached from case 2 */
            if (i > 4) { leave(23); total = 100; goto out; }
            break;
        case 4: do { if (i == 2) leave(24); else total += 3; } while (0); break;
        case 5: if (i == 1) goto fail; total += 4; break;
        default: total += plain(i);
        }
    }
out:
    return total;
fail:
    leave(25);
    total = -5;
    goto out;
}

int main(int argc, char **argv) {
    int which = argc > 1 ? atoi(argv[1]) : 0, n;
    volatile int step = 0;
    if ((n = setjmp(back)) != 0) printf("left %d after %d\n", n, step);
    else printf("values %ld\n", values(which, 7));
    step++;
    if ((n = setjmp(back)) != 0) printf("left %d after %d\n", n, step);
    else printf("paths %d\n", paths(which, 6));
    printf("calls %d plain %d\n", calls, plain(1));
    if (which == 9) { fflush(stdout); exit(which); puts("never"); }
    return calls;
}
