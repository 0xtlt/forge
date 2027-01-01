#define _DEFAULT_SOURCE 1
#define _DARWIN_C_SOURCE 1
#include <setjmp.h>
#include <stdio.h>

static jmp_buf outer, inner;
static sigjmp_buf saved;
static volatile int seed = 3;
static volatile int sink;

__attribute__((noinline)) static int value(int x) { return x + seed; }

__attribute__((noinline)) static int bounce(void) {
    longjmp(outer, 1);
    return 99;
}

static int tail(void) {
    int a = value(0), b = value(1), c = value(2), d = value(3);
    if (!setjmp(outer)) return bounce();
    printf("%d %d %d %d\n", a, b, c, d);
    return a + b + c + d;
}

// Each group creates 17 independent results. The first return creates
// competing spills which are dead by the time the saved frame resumes.
#define GROUP(v, k) \
    int v##0 = value(k), v##1 = value(k+1), v##2 = value(k+2), \
        v##3 = value(k+3), v##4 = value(k+4), v##5 = value(k+5), \
        v##6 = value(k+6), v##7 = value(k+7), v##8 = value(k+8), \
        v##9 = value(k+9), v##10 = value(k+10), v##11 = value(k+11), \
        v##12 = value(k+12), v##13 = value(k+13), v##14 = value(k+14), \
        v##15 = value(k+15), v##16 = value(k+16)
#define SUM(v) (v##0+v##1+v##2+v##3+v##4+v##5+v##6+v##7+v##8+ \
                v##9+v##10+v##11+v##12+v##13+v##14+v##15+v##16)

static int pressure17(void) {
    GROUP(x, 261);
    if (_setjmp(inner) == 0) {
        GROUP(y, 91);
        sink = SUM(y);
        _longjmp(inner, 7);
    }
    return SUM(x);
}

static int pressure34(void) {
    GROUP(x, 116);
    GROUP(y, 134);
    if (!setjmp(outer)) {
        GROUP(u, 81);
        GROUP(v, 21);
        sink = SUM(u) + SUM(v);
        longjmp(outer, 1);
    }
    return SUM(x) + SUM(y);
}

static int nested(void) {
    volatile int count = 0;
    if (setjmp(outer) == 0) {
        for (volatile int i = 0; i < 7; ++i) {
            if (!sigsetjmp(saved, 1)) {
                count += i;
                siglongjmp(saved, 3);
            }
            count += 10;
        }
        longjmp(outer, 0);
    }
    return count;
}

int main(void) {
    int t = tail(), a = pressure17(), b = pressure34(), n = nested();
    printf("%d %d %d\n", a, b, n);
    return t != 18 || a != 4624 || b != 4624 || n != 91;
}
